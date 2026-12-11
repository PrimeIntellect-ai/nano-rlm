"""Persistent pure-CPython REPL backend (no Jupyter, IPython, ZMQ, or nest_asyncio)."""

from __future__ import annotations

import contextlib
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from typing import Any

from rlm.images import (
    IMAGE_MIMES,
    MAX_IMAGE_BYTES_PER_CALL,
    ImageBudgetExceeded,
    decoded_size,
)
from rlm.tools.ipython import (
    _ANSI_RE,
    IPythonREPL,
    _KernelDied,
    build_kernel_env,
)
from rlm.tools.output import OutputCapture
from rlm.tools.skills import discover_skills


class CPythonREPL(IPythonREPL):
    """Persistent CPython subprocess speaking newline-delimited JSON over stdio."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._proc: subprocess.Popen[str] | None = None
        self._events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._write_lock = threading.Lock()
        self._current_rid: str | None = None

    def _is_alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def _read_stdout(self, proc: subprocess.Popen[str], events: queue.Queue) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue
                if isinstance(msg, dict):
                    events.put(msg)
        finally:
            events.put(None)

    def _send(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise _KernelDied()
        raw = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._write_lock:
            try:
                proc.stdin.write(raw)
                proc.stdin.flush()
            except OSError as exc:
                raise _KernelDied() from exc

    def _spawn_worker(self) -> None:
        kernel_env = build_kernel_env(self.kernel_env)
        launcher = shutil.which(sys.argv[0]) or os.path.abspath(sys.argv[0])
        launcher_dir = os.path.dirname(os.path.abspath(launcher))
        path_entries = kernel_env.get("PATH", "").split(os.pathsep)
        if launcher_dir not in path_entries:
            kernel_env["PATH"] = os.pathsep.join([launcher_dir, *path_entries])

        events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        proc = subprocess.Popen(
            [sys.executable, "-P", "-u", "-m", "rlm.tools.cpython_worker"],
            cwd=self.cwd,
            env=kernel_env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            start_new_session=True,
        )
        self._proc = proc
        self._events = events
        self._kernel_session = proc.pid
        self._reader = threading.Thread(
            target=self._read_stdout,
            args=(proc, events),
            name=f"rlm-cpython-{proc.pid}",
            daemon=True,
        )
        self._reader.start()

        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            remaining = max(0.05, deadline - time.monotonic())
            try:
                msg = events.get(timeout=min(remaining, 0.2))
            except queue.Empty:
                if proc.poll() is not None:
                    raise _KernelDied() from None
                continue
            if msg is None:
                raise _KernelDied()
            if msg.get("event") == "ready":
                return
        raise TimeoutError("CPython kernel did not become ready within 30 seconds")

    def start(self) -> None:
        """Start the CPython worker subprocess and initialize the session namespace."""
        self._spawn_worker()
        self._inject_startup()

    def _inject_startup(self) -> None:
        """Set up namespace: cwd, env vars, broker, skills, and rlm/attach_image (no nest_asyncio)."""
        session_dir = str(self.session.dir) if self.session else None
        depth = (
            int(os.environ.get("RLM_DEPTH", "0")) if self.depth is None else self.depth
        )
        skill_names = discover_skills(self.session.dir if self.session else None)

        setup_code = f"""\
import os, sys, asyncio, types, json, time, functools, inspect
from pathlib import Path
os.chdir({self.cwd!r})
if {bool(session_dir)!r}:
    sys.path.append({session_dir!r})
os.environ['RLM_SESSION_DIR'] = {session_dir!r} or ''
os.environ['RLM_DEPTH'] = str({depth!r} + 1)
os.environ['NO_COLOR'] = '1'
if {self.exec_timeout!r} is not None:
    os.environ['RLM_EXEC_TIMEOUT'] = str({self.exec_timeout!r})
if {self.allow_git!r} is not None:
    os.environ['RLM_ALLOW_GIT'] = '1' if {self.allow_git!r} else '0'


def _log_programmatic_call(tool_name, source):
    session_dir = os.environ.get('RLM_SESSION_DIR', '')
    if not session_dir:
        return
    try:
        with open(os.path.join(session_dir, 'programmatic_tool_calls.jsonl'), 'a') as f:
            f.write(json.dumps({{
                'tool': tool_name,
                'source': source,
                'timestamp': time.time(),
            }}) + '\\n')
    except OSError:
        pass


class _CallableModule(types.ModuleType):
    async def __call__(self, *args, **kwargs):
        return await self.run(*args, **kwargs)


def _wrap_callable(mod, log_source, register=True):
    wrapped = _CallableModule(mod.__name__)
    wrapped.__dict__.update(mod.__dict__)
    if log_source is not None:
        _original_run = wrapped.run
        @functools.wraps(_original_run)
        async def _logged_run(*args, **kwargs):
            _log_programmatic_call(mod.__name__, log_source)
            return await _original_run(*args, **kwargs)
        wrapped.run = _logged_run
    wrapped.__signature__ = inspect.signature(wrapped.run)
    wrapped.__doc__ = wrapped.run.__doc__
    if register:
        sys.modules[mod.__name__] = wrapped
    return wrapped


if {bool(self.broker_endpoint)!r}:
    import rlm.broker as _rlm_broker
    _rlm_broker.configure(_rlm_broker.BrokerEndpoint(
        {self.broker_endpoint.socket_path if self.broker_endpoint else None!r},
        {self.broker_endpoint.capability if self.broker_endpoint else None!r},
    ))

for _name in {skill_names!r}:
    _module = __import__(_name)
    _source = None if getattr(_module, '__rlm_brokered__', False) else 'python'
    globals()[_name] = _wrap_callable(_module, _source)

import rlm
from rlm.images import attach, attach_image
"""
        self._execute_silent(setup_code)

    def _wait_for_done(self, rid: str, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                msg = self._events.get(timeout=min(remaining, 0.1))
            except queue.Empty:
                if not self._is_alive():
                    return False
                continue
            if msg is None:
                return False
            if msg.get("id") == rid and msg.get("event") == "done":
                return True

    def _execute_silent(self, code: str, *, interruptible: bool = False) -> None:
        if interruptible and self._interrupt_requested.is_set():
            return
        rid = uuid.uuid4().hex
        self._current_rid = rid
        self._send({"op": "execute", "id": rid, "code": code, "silent": True})
        deadline = time.monotonic() + 30.0
        error_detail: str | None = None
        try:
            while time.monotonic() < deadline:
                if interruptible and self._interrupt_requested.is_set():
                    self._interrupt_and_recover(rid)
                    return
                try:
                    msg = self._events.get(timeout=0.1)
                except queue.Empty:
                    if not self._is_alive():
                        raise _KernelDied() from None
                    continue
                if msg is None:
                    raise _KernelDied()
                if msg.get("id") != rid:
                    continue
                ev = msg.get("event")
                if ev == "error":
                    detail = ": ".join(
                        part for part in (msg.get("ename"), msg.get("evalue")) if part
                    )
                    error_detail = detail or "unknown error"
                elif ev == "done":
                    if msg.get("status") != "ok":
                        raise RuntimeError(
                            f"CPython setup failed: {error_detail or 'unknown error'}"
                        )
                    return
            raise TimeoutError("CPython setup did not respond within 30 seconds")
        finally:
            self._current_rid = None

    def _terminate_worker(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is not None:
            with contextlib.suppress(OSError, _KernelDied):
                if proc.stdin is not None and proc.poll() is None:
                    proc.stdin.write('{"op":"shutdown"}\n')
                    proc.stdin.flush()
                    proc.stdin.close()
        self._kill_kernel_commands()
        if proc is not None:
            with contextlib.suppress(OSError, ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                proc.wait(timeout=1.0)
            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.kill()
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    proc.wait(timeout=1.0)
            if proc.stdout is not None:
                with contextlib.suppress(OSError):
                    proc.stdout.close()
        self._kernel_session = None

    def restart_kernel(self) -> None:
        """Restart the CPython subprocess and restore initial REPL state."""
        self._terminate_worker()
        self._spawn_worker()
        self._inject_startup()

    def interrupt(self) -> None:
        """Request interruption of a running cell."""
        self._interrupt_requested.set()
        if self._is_alive():
            with contextlib.suppress(OSError, _KernelDied):
                self._send({"op": "interrupt", "id": self._current_rid})

    def _interrupt_and_recover(self, rid: str) -> None:
        if not self._is_alive():
            self._recover("crashed")
            return
        with contextlib.suppress(OSError, _KernelDied):
            self._send({"op": "interrupt", "id": rid})
        if not self._wait_for_done(rid, timeout=2.0):
            self._recover("did not respond to interruption")

    def execute(self, code: str, timeout: int | None = None) -> str:
        """Execute once; a lost kernel is recovered without replaying the cell."""
        with self._lock:
            self._cell_submitted = False
            self.omitted = None
            try:
                if self._interrupt_requested.is_set():
                    return ""
                if self._recovery_failed or not self._is_alive():
                    self._recover("was unavailable")
                    return "[cell not executed: IPython was unavailable; see recovery notice]"
                if self.broker_endpoint is not None:
                    try:
                        self._execute_silent(
                            f"_rlm_broker.set_scope({self._scope_id!r}, timeout={timeout!r})",
                            interruptible=True,
                        )
                    except _KernelDied:
                        raise
                    except (TimeoutError, RuntimeError) as exc:
                        self._recover(f"could not install its broker scope ({exc})")
                        return "[cell not executed: broker setup failed; see recovery notice]"
                if self._interrupt_requested.is_set():
                    return ""
                result = self._execute_locked(code, timeout)
                if not self._recovery_notices:
                    self._recovery_attempts = 0
                return result
            except _KernelDied as exc:
                self._recover("crashed")
                if not self._cell_submitted:
                    return "[cell not executed: IPython exited during setup; see recovery notice]"
                return exc.output + "\n[cell interrupted by kernel exit; not replayed]"
            finally:
                self._interrupt_requested.clear()

    def _execute_locked(self, code: str, timeout: int | None) -> str:
        rid = uuid.uuid4().hex
        self._current_rid = rid
        self._send({"op": "execute", "id": rid, "code": code, "silent": False})
        self._cell_submitted = True
        deadline = None if timeout is None else time.monotonic() + timeout

        capture = OutputCapture()
        self._images = []
        images: list[dict[str, str]] = []
        image_pointers: list[str] = []
        image_bytes = 0
        image_error = False
        try:
            while True:
                if self._interrupt_requested.is_set():
                    self._interrupt_and_recover(rid)
                    break
                if deadline is None:
                    wait_timeout = 0.1
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._interrupt_and_recover(rid)
                        capture.add(
                            f"\n[execution timed out after {timeout}s and was interrupted]"
                        )
                        break
                    wait_timeout = min(remaining, 0.1)
                try:
                    msg = self._events.get(timeout=wait_timeout)
                except queue.Empty:
                    if not self._is_alive():
                        text, self.omitted = capture.result()
                        raise _KernelDied(text) from None
                    continue
                if msg is None:
                    text, self.omitted = capture.result()
                    raise _KernelDied(text)
                if msg.get("id") != rid:
                    continue

                ev = msg.get("event")
                text = ""
                if ev == "stream":
                    text = str(msg.get("text") or "")
                elif ev in ("display_data", "execute_result"):
                    bundle = msg.get("data") or {}
                    mime = next((m for m in IMAGE_MIMES if m in bundle), None)
                    if mime is not None:
                        if image_error:
                            continue
                        data = "".join(str(bundle[mime]).split())
                        size = decoded_size(data)
                        image_bytes += size
                        if image_bytes > MAX_IMAGE_BYTES_PER_CALL:
                            image_error = True
                            continue
                        images.append({"mime": mime, "data": data})
                        path = (msg.get("metadata") or {}).get(mime, {}).get("path")
                        source = f"{path}, " if path else ""
                        image_pointers.append(
                            f"[image {len(images)}: {source}{mime}, {max(1, size // 1024)} KB]\n"
                        )
                    elif ev == "execute_result":
                        text = str(bundle.get("text/plain") or "")
                        if text:
                            text += "\n"
                elif ev == "error":
                    if msg.get("evalue") == str(ImageBudgetExceeded()):
                        image_error = True
                        continue
                    tb = "".join(msg.get("traceback") or [])
                    text = _ANSI_RE.sub("", tb)
                elif ev == "done":
                    break
                capture.add(text)
        finally:
            self._current_rid = None

        if image_error:
            capture.add(str(ImageBudgetExceeded()))
        else:
            self._images = images
            for pointer in image_pointers:
                capture.add(pointer)
        text, self.omitted = capture.result()
        return text

    def shutdown(self) -> None:
        """Stop the CPython worker subprocess and clean up."""
        self._terminate_worker()
        self._executor.shutdown(wait=False)
