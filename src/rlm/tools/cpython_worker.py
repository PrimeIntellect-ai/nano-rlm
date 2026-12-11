"""Pure-stdlib CPython REPL subprocess speaking newline-delimited JSON over stdio.

Entry point: ``python -P -u -m rlm.tools.cpython_worker``.
Zero Jupyter, IPython, ZMQ, or nest_asyncio imports. Cells execute in one persistent
``__main__`` namespace on a single asyncio event loop with native top-level ``await``.
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import inspect
import json
import linecache
import os
import queue
import signal
import sys
import threading
import traceback
import types
import uuid
from typing import Any

from rlm import display as _rlm_display

_PROTO_FD: int = -1
_WRITE_LOCK = threading.Lock()
_INTERRUPT_LOCK = threading.Lock()
_LOOP: asyncio.AbstractEventLoop | None = None
_MAIN_TID: int | None = None
_ACTIVE_RID: str | None = None
_ACTIVE_TASK: asyncio.Task[Any] | None = None
_INTERRUPTED: set[str] = set()
_CELL_COUNTER = 0
_STDIN_QUEUE: queue.Queue[dict[str, Any] | None] = queue.Queue()

_FENCE_PREFIX = b"\x00RLM_FENCE:"
_FENCE_SUFFIX = b"\x00\n"
_MAX_RESULT_CHARS = 1_048_576


def _write_frame(payload: dict[str, Any]) -> None:
    """Write one atomic newline-delimited JSON frame on the private protocol fd."""
    raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode(
        "utf-8", errors="replace"
    )
    has_sigmask = hasattr(signal, "pthread_sigmask")
    with _WRITE_LOCK:
        if has_sigmask:
            signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
        try:
            view = memoryview(raw)
            written = 0
            while written < len(raw):
                n = os.write(_PROTO_FD, view[written:])
                if n <= 0:
                    raise OSError("protocol fd closed")
                written += n
        finally:
            if has_sigmask:
                signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})


class _PipePump:
    """Drains a redirected OS fd (stdout or stderr), emitting stream frames with drain fences."""

    def __init__(self, stream_name: str, target_fd: int) -> None:
        self.stream_name = stream_name
        self.target_fd = target_fd
        self._r_fd, self._w_fd = os.pipe()
        os.dup2(self._w_fd, target_fd)
        os.close(self._w_fd)
        self._fence_lock = threading.Lock()
        self._fences: dict[bytes, threading.Event] = {}
        self._thread = threading.Thread(
            target=self._run, name=f"rlm-pump-{stream_name}", daemon=True
        )
        self._thread.start()

    def _emit_bytes(self, data: bytes) -> None:
        if not data:
            return
        text = data.decode("utf-8", errors="replace")
        rid = _ACTIVE_RID
        if rid is not None:
            _write_frame(
                {"event": "stream", "id": rid, "name": self.stream_name, "text": text}
            )

    def _run(self) -> None:
        buf = bytearray()
        while True:
            try:
                chunk = os.read(self._r_fd, 65536)
            except OSError:
                break
            if not chunk:
                break
            buf.extend(chunk)
            while True:
                idx = buf.find(_FENCE_PREFIX)
                if idx < 0:
                    # Keep a small tail in case a fence prefix spans two os.read() calls.
                    keep = len(_FENCE_PREFIX) - 1
                    if len(buf) > keep:
                        self._emit_bytes(bytes(buf[:-keep]))
                        del buf[:-keep]
                    break
                if idx > 0:
                    self._emit_bytes(bytes(buf[:idx]))
                    del buf[:idx]
                end = buf.find(_FENCE_SUFFIX, len(_FENCE_PREFIX))
                if end < 0:
                    break
                token = bytes(buf[len(_FENCE_PREFIX) : end])
                del buf[: end + len(_FENCE_SUFFIX)]
                with self._fence_lock:
                    ev = self._fences.pop(token, None)
                if ev is not None:
                    ev.set()
        if buf:
            self._emit_bytes(bytes(buf))
        with contextlib.suppress(OSError):
            os.close(self._r_fd)

    def drain(self, timeout: float = 2.0) -> None:
        token = uuid.uuid4().hex.encode("ascii")
        ev = threading.Event()
        with self._fence_lock:
            self._fences[token] = ev
        try:
            os.write(self.target_fd, _FENCE_PREFIX + token + _FENCE_SUFFIX)
        except OSError:
            return
        ev.wait(timeout=timeout)


def _sigint_handler(_signum: int, _frame: types.FrameType | None) -> None:
    """Interrupt either synchronous cell bytecode (KeyboardInterrupt) or an awaited task."""
    running = asyncio.current_task(_LOOP) if _LOOP is not None else None
    task = _ACTIVE_TASK
    rid = _ACTIVE_RID
    if rid is None or task is None or task.done():
        return
    _INTERRUPTED.add(rid)
    if running is task:
        raise KeyboardInterrupt
    task.cancel()


def _request_interrupt(target_rid: str | None) -> None:
    with _INTERRUPT_LOCK:
        if _ACTIVE_RID is None or _ACTIVE_TASK is None:
            return
        if target_rid is not None and target_rid != _ACTIVE_RID:
            return
        _INTERRUPTED.add(_ACTIVE_RID)
    if _MAIN_TID is not None and hasattr(signal, "pthread_kill"):
        with contextlib.suppress(OSError, ProcessLookupError):
            signal.pthread_kill(_MAIN_TID, signal.SIGINT)
    if _LOOP is not None:
        with contextlib.suppress(RuntimeError):
            _LOOP.call_soon_threadsafe(lambda: None)


def _stdin_reader(raw_stdin: Any) -> None:
    try:
        for raw_line in raw_stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            op = msg.get("op")
            if op == "interrupt":
                _request_interrupt(msg.get("id"))
                continue
            _STDIN_QUEUE.put(msg)
            if op == "shutdown":
                return
    finally:
        _STDIN_QUEUE.put(None)


def _compile_cell(code: str, filename: str) -> tuple[list[types.CodeType], bool]:
    """Compile a cell with native top-level await; split trailing expression into eval mode."""
    linecache.cache[filename] = (
        len(code),
        None,
        code.splitlines(keepends=True),
        filename,
    )
    try:
        tree = ast.parse(code, filename)
    except SyntaxError as exc:
        bad_line = (exc.text or "").lstrip()
        if bad_line.startswith(("!", "%%", "%")):
            raise SyntaxError(
                f"{exc.msg} (IPython magics like !cmd / %%bash are unavailable in CPython mode; "
                "use `await rlm.shell.run(...)` instead)"
            ) from None
        raise
    trailing: ast.Expression | None = None
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        trailing = ast.Expression(tree.body.pop().value)
    flags = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT
    codes: list[types.CodeType] = []
    if tree.body:
        codes.append(compile(tree, filename, "exec", flags=flags, dont_inherit=True))
    if trailing is not None:
        codes.append(
            compile(trailing, filename, "eval", flags=flags, dont_inherit=True)
        )
    return codes, trailing is not None


async def _run_codes(codes: list[types.CodeType], ns: dict[str, Any]) -> Any:
    value: Any = None
    for code_obj in codes:
        value = eval(code_obj, ns)
        if code_obj.co_flags & inspect.CO_COROUTINE:
            value = await value
    return value


def _format_error(exc: BaseException, filename: str) -> tuple[str, str, list[str]]:
    if isinstance(exc, SyntaxError):
        lines = traceback.format_exception_only(type(exc), exc)
        return type(exc).__name__, str(exc), lines
    te = traceback.TracebackException.from_exception(exc)
    frames = te.stack
    start_idx = next((i for i, f in enumerate(frames) if f.filename == filename), None)
    if start_idx is not None:
        te.stack = traceback.StackSummary.from_list(frames[start_idx:])
    return type(exc).__name__, str(exc), list(te.format())


def _safe_repr(value: Any) -> str:
    text = repr(value)
    if len(text) > _MAX_RESULT_CHARS:
        return text[:_MAX_RESULT_CHARS] + "\n[... result truncated ...]"
    return text


async def _serve(out_pump: _PipePump, err_pump: _PipePump) -> None:
    global _LOOP, _ACTIVE_RID, _ACTIVE_TASK, _CELL_COUNTER
    _LOOP = asyncio.get_running_loop()
    main_mod = types.ModuleType("__main__")
    sys.modules["__main__"] = main_mod
    ns: dict[str, Any] = main_mod.__dict__

    def _emit_display(
        data: dict[str, Any], metadata: dict[str, Any] | None = None
    ) -> None:
        rid = _ACTIVE_RID
        if rid is None:
            return
        _write_frame(
            {
                "event": "display_data",
                "id": rid,
                "data": data,
                "metadata": metadata or {},
            }
        )

    _rlm_display.set_emitter(_emit_display)
    _write_frame({"event": "ready", "pid": os.getpid()})

    while True:
        msg = await _LOOP.run_in_executor(None, _STDIN_QUEUE.get)
        if msg is None or msg.get("op") == "shutdown":
            return
        if msg.get("op") != "execute":
            continue

        rid = str(msg.get("id") or uuid.uuid4().hex)
        code = str(msg.get("code") or "")
        silent = bool(msg.get("silent", False))
        _CELL_COUNTER += 1
        filename = f"<cell-{_CELL_COUNTER}>"

        status = "ok"
        with _INTERRUPT_LOCK:
            _ACTIVE_RID = rid
            _INTERRUPTED.discard(rid)
        try:
            codes, has_expr = _compile_cell(code, filename)
            task: asyncio.Task[Any] = asyncio.create_task(_run_codes(codes, ns))
            with _INTERRUPT_LOCK:
                _ACTIVE_TASK = task
            try:
                value = await task
            except asyncio.CancelledError:
                if rid in _INTERRUPTED:
                    raise KeyboardInterrupt from None
                raise
            finally:
                with _INTERRUPT_LOCK:
                    _ACTIVE_TASK = None
            if not silent and has_expr and value is not None:
                _write_frame(
                    {
                        "event": "execute_result",
                        "id": rid,
                        "data": {"text/plain": _safe_repr(value)},
                    }
                )
        except BaseException as exc:
            status = "error"
            ename, evalue, tb_lines = _format_error(exc, filename)
            _write_frame(
                {
                    "event": "error",
                    "id": rid,
                    "ename": ename,
                    "evalue": evalue,
                    "traceback": tb_lines,
                }
            )
        finally:
            with contextlib.suppress(Exception):
                sys.stdout.flush()
                sys.stderr.flush()
            out_pump.drain()
            err_pump.drain()
            _write_frame({"event": "done", "id": rid, "status": status})
            with _INTERRUPT_LOCK:
                _ACTIVE_RID = None
                _ACTIVE_TASK = None
                _INTERRUPTED.discard(rid)


def main() -> None:
    global _PROTO_FD, _MAIN_TID
    _MAIN_TID = threading.main_thread().ident
    _PROTO_FD = os.dup(1)
    os.set_inheritable(_PROTO_FD, False)

    # Detach raw stdin for the protocol reader thread before user code can read/close sys.stdin.
    stdin_fd = os.dup(0)
    os.set_inheritable(stdin_fd, False)
    raw_stdin = os.fdopen(
        stdin_fd, "r", encoding="utf-8", errors="replace", buffering=1
    )
    devnull_fd = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull_fd, 0)
    os.close(devnull_fd)

    out_pump = _PipePump("stdout", 1)
    err_pump = _PipePump("stderr", 2)
    sys.stdout = os.fdopen(1, "w", encoding="utf-8", errors="replace", buffering=1)
    sys.stderr = os.fdopen(2, "w", encoding="utf-8", errors="replace", buffering=1)

    signal.signal(signal.SIGINT, _sigint_handler)
    reader = threading.Thread(
        target=_stdin_reader, args=(raw_stdin,), name="rlm-stdin", daemon=True
    )
    reader.start()

    try:
        asyncio.run(_serve(out_pump, err_pump))
    finally:
        with contextlib.suppress(OSError):
            os.close(_PROTO_FD)


if __name__ == "__main__":
    main()
