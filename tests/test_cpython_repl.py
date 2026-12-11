"""Comprehensive tests for CPythonREPL, rlm.display, static-prefix prompt, and split execution."""

from __future__ import annotations

import base64
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from rlm.prompt import PROJECT_ENV_PROMPT, build_system_prompt
from rlm.tools.cpython import CPythonREPL

# Valid 1x1 red PNG
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


def test_cpython_repl_basic_state_async_and_zero_jupyter(tmp_path: Path):
    repl = CPythonREPL(cwd=str(tmp_path))
    repl.start()
    try:
        assert "42" in repl.execute("x = 40\nx + 2")
        assert "42" in repl.execute("x + 2")

        # Native top-level await + asyncio.gather without nest_asyncio
        out = repl.execute(
            """
import asyncio
async def double(v):
    await asyncio.sleep(0.01)
    return v * 2
res = await asyncio.gather(double(3), double(4))
print("GATHER:", res)
"""
        )
        assert "GATHER: [6, 8]" in out

        # Verify zero Jupyter/IPython/ZMQ/nest_asyncio loaded in worker sys.modules
        mods = repl.execute(
            """
import sys
bad = [m for m in ('IPython', 'ipykernel', 'jupyter_client', 'zmq', 'nest_asyncio') if m in sys.modules]
print("BAD_MODS:", bad)
"""
        )
        assert "BAD_MODS: []" in mods

        # Raw fd stdout/stderr capture (C-extensions / os.write)
        raw = repl.execute(
            """
import os
os.write(1, b"RAW_OUT\\n")
os.write(2, b"RAW_ERR\\n")
print("PY_OUT")
"""
        )
        assert "RAW_OUT" in raw
        assert "RAW_ERR" in raw
        assert "PY_OUT" in raw

        # IPython magic syntax fails fast with a clear redirect to rlm.shell.run
        magic_err = repl.execute("!echo hi")
        assert "SyntaxError" in magic_err and "rlm.shell.run" in magic_err
    finally:
        repl.shutdown()


def test_cpython_repl_attach_image_and_budget(tmp_path: Path):
    img = tmp_path / "chart.png"
    img.write_bytes(_TINY_PNG)

    repl = CPythonREPL(cwd=str(tmp_path))
    repl.start()
    try:
        out = repl.execute(f"attach_image({str(img)!r})")
        assert "[image 1:" in out
        assert "image/png" in out
        images = repl.take_images()
        assert len(images) == 1
        assert images[0]["mime"] == "image/png"
        assert base64.b64decode(images[0]["data"]) == _TINY_PNG
        assert repl.take_images() == []
    finally:
        repl.shutdown()


def test_cpython_repl_interrupts_sync_and_async_and_recovers_from_crash(tmp_path: Path):
    repl = CPythonREPL(cwd=str(tmp_path))
    repl.start()
    try:
        repl.execute("kept = 123")

        # 1. Timeout interrupts synchronous tight loop without killing kernel state
        sync_out = repl.execute("while True:\n    pass", timeout=1)
        assert "timed out after 1s" in sync_out
        assert "123" in repl.execute("kept")

        # 2. Timeout interrupts await-suspended cell cleanly without losing state
        async_out = repl.execute("import asyncio\nawait asyncio.sleep(30)", timeout=1)
        assert "timed out after 1s" in async_out
        assert "123" in repl.execute("kept")

        # 3. External interrupt() from another thread stops a running cell promptly
        def _trigger():
            time.sleep(0.25)
            repl.interrupt()

        t = threading.Thread(target=_trigger)
        t.start()
        t0 = time.monotonic()
        repl.execute("import asyncio\nawait asyncio.sleep(30)", timeout=15)
        t.join()
        assert time.monotonic() - t0 < 3.0
        repl.finish_interrupt()
        assert "123" in repl.execute("kept")

        # 4. Hard crash (os._exit) triggers automatic recovery and emits recovery notice
        crash_out = repl.execute("import os\nos._exit(7)")
        assert "cell interrupted by kernel exit" in crash_out
        notices = repl.take_recovery_notices()
        assert len(notices) == 1 and "restarted" in notices[0]
        assert "GONE" in repl.execute("'GONE' if 'kept' not in globals() else 'KEPT'")
    finally:
        repl.shutdown()


def test_static_prefix_prompt_ordering_and_isolated_kernel_env():
    @dataclass
    class _Tool:
        name: str

    p1 = build_system_prompt(
        "/workspace",
        [],
        session_dir="/tmp/sess-1",
        allow_recursion=True,
        delegation_prompt=True,
        allow_git=True,
        vision=True,
        network_guidance=False,
        isolated_kernel_env=False,
        active_tools=[_Tool("ipython")],
        agent_info={
            "id": "aaa",
            "parent_id": None,
            "name": "root",
            "persistent": False,
        },
    )
    p2 = build_system_prompt(
        "/workspace",
        [],
        session_dir="/tmp/sess-2",
        allow_recursion=True,
        delegation_prompt=True,
        allow_git=True,
        vision=True,
        network_guidance=False,
        isolated_kernel_env=False,
        active_tools=[_Tool("ipython")],
        agent_info={
            "id": "bbb",
            "parent_id": None,
            "name": "root",
            "persistent": False,
        },
    )
    assert PROJECT_ENV_PROMPT not in p1
    # Dynamic context must come at the tail so the entire static prefix is byte-identical.
    marker = "## Agent context"
    assert p1.index(marker) == p2.index(marker)
    assert p1[: p1.index(marker)] == p2[: p2.index(marker)]
    assert p1.index(marker) > 10_000
