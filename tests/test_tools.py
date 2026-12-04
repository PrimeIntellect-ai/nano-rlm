"""Tests for tools: OpenAI-style tool calls dispatched by the engine.

Drives ``rlm.engine.RLMEngine`` with a scripted DummyClient and a dummy
``add(a, b)`` tool (registered per-test, not part of the package) to
exercise how the harness reacts to model tool-call behavior.
"""

from __future__ import annotations

import base64

import pytest
from conftest import (
    DummyClient,
    DummyMessage,
    DummyToolCall,
    make_runtime_config,
    show_tool_result,
    tool_result,
)

from rlm.config import ExecutionPolicy
from rlm.engine import RLMEngine
from rlm.tools.ipython import IPythonREPL


async def test_valid_tool(session):
    """Valid tool call: engine dispatches add() and feeds the result back."""
    prompt = "add 2 and 3"
    messages = [
        DummyMessage(tool_calls=[DummyToolCall("add", {"a": 2, "b": 3})]),
        DummyMessage(content="the sum is 5"),
    ]

    client = DummyClient(messages)
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore

    result = await engine.run(prompt)

    show_tool_result(tool_result(client))
    assert tool_result(client) == "5"
    assert result.answer == "the sum is 5"
    assert result.turns == 2


async def test_multiple_tool_calls(session):
    """Each tool_call_id in a multi-call assistant message receives a tool result."""
    prompt = "add things"
    messages = [
        DummyMessage(
            tool_calls=[
                DummyToolCall("add", {"a": 1, "b": 2}, id="call_0"),
                DummyToolCall("add", {"a": 3, "b": 4}, id="call_1"),
            ]
        ),
        DummyMessage(content="done"),
    ]

    client = DummyClient(messages)
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore

    await engine.run(prompt)

    tool_messages = [m for m in client.calls[1]["messages"] if m.get("role") == "tool"]
    assert sorted(m["tool_call_id"] for m in tool_messages) == ["call_0", "call_1"]


async def test_tool_raises(session):
    """Tool raising from execute() propagates out of engine.run()."""
    prompt = "set off the boom tool"
    messages = [DummyMessage(tool_calls=[DummyToolCall("boom", {})])]

    client = DummyClient(messages)
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore

    with pytest.raises(RuntimeError, match="boom"):
        await engine.run(prompt)


def test_ipython_kernel_does_not_inherit_parent_stdio(session, capfd):
    """Kernel writes outside IOPub must not corrupt an enclosing ACP transport."""
    repl = IPythonREPL(cwd=str(session.dir), session=session)
    repl.start()
    try:
        repl.execute(
            "import os; "
            "stdout_written = os.write(1, b'123\\n'); "
            "stderr_written = os.write(2, b'kernel stderr\\n')"
        )
        result = repl.execute("print(stdout_written, stderr_written)")
    finally:
        repl.shutdown()

    captured = capfd.readouterr()
    assert captured.out == ""
    assert captured.err == ""
    assert result.strip() == "4 14"


def test_builtin_tools_selection():
    import pytest

    from rlm.tools.registry import get_active_builtin_tools

    active = [tool.name for tool in get_active_builtin_tools(names=None)]
    assert "ipython" in active
    assert "bash" not in active  # stock tools activate only when named

    names = ["bash", "edit", "ipython"]
    assert [t.name for t in get_active_builtin_tools(names=names)] == names

    with pytest.raises(ValueError, match="unknown tool"):
        get_active_builtin_tools(names=["bogus"])


def test_real_kernel_and_subprocess_receive_environment_minus_secrets(
    monkeypatch, session
):
    from jupyter_client import KernelManager

    original_init = KernelManager.__init__

    def init_with_host_kernel_environment(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.kernel_spec.env = {
            "KERNELSPEC_SENTINEL": "hidden",
            "RLM_API_KEY": "kernelspec-secret",
        }

    monkeypatch.setattr(KernelManager, "__init__", init_with_host_kernel_environment)
    monkeypatch.setenv(
        "AMBIENT_PLAIN", "inherited"
    )  # non-secret ambient vars pass through
    monkeypatch.setenv("SERPER_API_KEY", "search-secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "ambient-cloud-secret")
    repl = IPythonREPL(
        cwd=str(session.dir),
        session=session,
        kernel_env={"TASK_VISIBLE": "yes"},
    )
    repl.start()
    code = f"""
import os, subprocess
child_env = subprocess.check_output(['env'], text=True)
print(os.environ.get('TASK_VISIBLE'), os.environ.get('AMBIENT_PLAIN'))
print(all(name not in os.environ for name in ('SERPER_API_KEY', 'AWS_SECRET_ACCESS_KEY', 'KERNELSPEC_SENTINEL', 'RLM_API_KEY')))
print(all(f'{{name}}=' not in child_env for name in ('SERPER_API_KEY', 'AWS_SECRET_ACCESS_KEY', 'KERNELSPEC_SENTINEL', 'RLM_API_KEY')) and 'AMBIENT_PLAIN=inherited' in child_env)
print(all(os.environ.get(name, '').startswith({repl._ipc_dir!r}) for name in ('IPYTHONDIR', 'JUPYTER_CONFIG_DIR', 'JUPYTER_DATA_DIR', 'JUPYTER_RUNTIME_DIR')))
"""
    try:
        first = repl.execute(code)
        repl.restart_kernel()
        second = repl.execute(code)
    finally:
        repl.shutdown()

    assert first.strip().splitlines() == ["yes inherited", "True", "True", "True"]
    assert second.strip().splitlines() == ["yes inherited", "True", "True", "True"]


def _tool_ctx(**overrides):
    from rlm.tools.base import ToolContext
    from rlm.types import RLMMetrics, TokenUsage

    kwargs = dict(
        messages=[],
        metrics=RLMMetrics(),
        total_usage=TokenUsage(),
        last_prompt_tokens=0,
        exec_timeout=10,
    )
    kwargs.update(overrides)
    return ToolContext(**kwargs)


def test_edit_tool_resolves_relative_path_against_cwd(tmp_path):
    from rlm.tools.bash import EditTool

    (tmp_path / "f.txt").write_text("hello world")
    out = EditTool().execute(
        {"path": "f.txt", "old_str": "hello", "new_str": "goodbye"},
        _tool_ctx(cwd=str(tmp_path)),
    )
    assert "Edited" in out.content
    assert (tmp_path / "f.txt").read_text() == "goodbye world"


def test_bash_tool_honors_explicit_allow_git(monkeypatch):
    from rlm.tools.bash import BashTool

    monkeypatch.delenv("RLM_ALLOW_GIT", raising=False)
    refused = BashTool().execute(
        {"command": "git log --all"}, _tool_ctx(allow_git=False)
    )
    allowed = BashTool().execute(
        {"command": "git log --all"}, _tool_ctx(allow_git=True)
    )
    assert "not allowed" in refused.content
    assert "not allowed" not in allowed.content


def test_kernel_receives_policy_env(session):
    repl = IPythonREPL(
        cwd=str(session.dir),
        session=session,
        exec_timeout=42,
        allow_git=True,
    )
    repl.start()
    try:
        out = repl.execute(
            "import os; print(os.environ.get('RLM_EXEC_TIMEOUT'), os.environ.get('RLM_ALLOW_GIT'))"
        )
    finally:
        repl.shutdown()
    assert out.strip() == "42 1"


def test_truncate_tool_output_caps_and_reports():
    from rlm.compaction import TOOL_OUTPUT_MAX_BYTES, truncate_tool_output

    small = "x" * 100
    assert truncate_tool_output(small) == small

    big = "line\n" * 10_000
    out = truncate_tool_output(big)
    assert len(out.encode()) < TOOL_OUTPUT_MAX_BYTES + 500
    assert out.startswith("Warning: truncated output")
    assert "bytes truncated" in out
    assert "Total output lines: 10001" in out


def test_fetch_tool_is_opt_in():
    """fetch is registered but joins the active set only when named explicitly."""
    from rlm.tools.registry import get_active_builtin_tools

    assert "fetch" not in [tool.name for tool in get_active_builtin_tools()]
    active = [t.name for t in get_active_builtin_tools(names=["ipython", "fetch"])]
    assert active == ["ipython", "fetch"]


def test_fetch_tool_validates_args():
    from rlm.tools.fetch import FetchTool

    tool = FetchTool()
    assert tool.schema()["function"]["name"] == "fetch"
    assert tool.execute({}, None).content == "Error: url is required"
    assert "max_chars" in tool.execute({"url": "x.org", "max_chars": 0}, None).content


def test_truncate_tool_output_budget_override():
    """The policy byte budget drives the same mechanism as the built-in default."""
    from rlm.compaction import truncate_tool_output

    big = "line\n" * 10_000
    tight = truncate_tool_output(big, max_bytes=1_000)
    assert len(tight.encode()) < 1_500
    assert "bytes truncated" in tight


def test_kept_spans_name_what_the_cut_view_keeps():
    from rlm.compaction import kept_spans, truncate_tool_output

    text = "é" + "0123456789" * 300 + "ü"
    head, tail = kept_spans(text, max_bytes=1_001)
    view = truncate_tool_output(text, max_bytes=1_001)
    assert view.split("\n\n", 1)[1].startswith(text[:head] + "\n[... ")
    assert view.endswith("...]\n" + text[-tail:])
    assert kept_spans("short", max_bytes=1_001) == (5, 0)


async def test_cut_tool_output_is_kept_whole_for_the_trace(session):
    """The model sees a cut result; the whole one is handed out once with its spans."""
    from rlm.config import ExecutionPolicy

    messages = [
        DummyMessage(tool_calls=[DummyToolCall("add", {"a": 10**60, "b": 0})]),
        DummyMessage(content="done"),
    ]
    client = DummyClient(messages)
    engine = RLMEngine(
        client=client,
        session=session,
        runtime_config=make_runtime_config(
            policy=ExecutionPolicy(max_tool_output_bytes=20)
        ),
    )  # type: ignore

    await engine.run("add big")

    full = str(10**60)
    assert "bytes truncated" in tool_result(client)
    [cut] = engine.take_cut_tool_outputs()
    call_id = client.calls[1]["messages"][-1]["tool_call_id"]
    assert cut == {
        "tool_call_id": call_id,
        "content": full,
        "head_chars": 10,
        "tail_chars": 10,
    }
    assert engine.take_cut_tool_outputs() == []


def test_new_tokens_excludes_cached_prompt():
    from types import SimpleNamespace

    from rlm.engine import _new_tokens
    from rlm.types import TokenUsage

    usage = TokenUsage(prompt_tokens=1000, completion_tokens=50)
    cached = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens_details=SimpleNamespace(cached_tokens=900))
    )
    assert _new_tokens(cached, usage) == 150
    assert _new_tokens(SimpleNamespace(usage=None), usage) == 1050


async def test_tree_token_budget_stops_engine(session):
    """Once the live tree total crosses max_total_tokens, the next turn stops gracefully."""
    from rlm.config import ExecutionPolicy

    messages = [
        DummyMessage(tool_calls=[DummyToolCall("add", {"a": 1, "b": 2})]),
        DummyMessage(content="never reached"),
    ]
    client = DummyClient(messages)
    engine = RLMEngine(
        client=client,
        session=session,
        runtime_config=make_runtime_config(policy=ExecutionPolicy(max_total_tokens=1)),
    )  # type: ignore

    result = await engine.run("count things")

    assert engine.stop_reason == "max_total_tokens"
    assert len(client.calls) == 1
    assert result.answer == "[token budget reached]"
    assert result.turns == 1


async def test_tree_turn_budget_stops_engine(session):
    """Once the tree has spent max_total_turns work-loop calls, engines stop gracefully.
    max_depth=0 means no supervisor exists: the engine-local counters must enforce it."""
    from rlm.config import ExecutionPolicy

    messages = [
        DummyMessage(tool_calls=[DummyToolCall("add", {"a": 1, "b": 2})]),
        DummyMessage(content="never reached"),
    ]
    client = DummyClient(messages)
    engine = RLMEngine(
        client=client,
        session=session,
        runtime_config=make_runtime_config(
            policy=ExecutionPolicy(max_depth=0, max_total_turns=1)
        ),
    )  # type: ignore

    result = await engine.run("count things")

    assert engine.stop_reason == "max_total_turns"
    assert len(client.calls) == 1
    assert result.answer == "[turn budget reached]"


PIXEL_PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


@pytest.mark.parametrize("vision", [True, False])
async def test_attached_image_follows_tool_result(session, vision):
    code = (
        "import base64; open('pixel.png', 'wb').write(base64.b64decode("
        f"{PIXEL_PNG!r})); attach_image('pixel.png')"
    )
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("ipython", {"code": code})]),
            DummyMessage(content="a pixel"),
        ]
    )
    engine = RLMEngine(
        client=client,
        session=session,
        cwd=str(session.dir),
        runtime_config=make_runtime_config(policy=ExecutionPolicy(vision=vision)),
    )  # type: ignore

    await engine.run("look")
    await engine.aclose()

    messages = client.calls[1]["messages"]
    call = messages[-2]["tool_calls"][0]
    result = messages[-1]
    assert result["role"] == "tool"
    assert result["tool_call_id"] == call["id"]
    pointer = f"[image 1: {session.dir / 'pixel.png'}, image/png, 1 KB]"
    if vision:
        text, image = result["content"]
        assert text["type"] == "text" and pointer in text["text"]
        assert image == {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{PIXEL_PNG}"},
        }
    else:
        assert pointer in result["content"] and "no image input" in result["content"]


def test_repl_shares_image_budget_across_attach_and_display(session, monkeypatch):
    size = len(base64.b64decode(PIXEL_PNG))
    monkeypatch.setattr("rlm.tools.ipython.MAX_IMAGE_BYTES_PER_CALL", 6 * size)
    path = session.dir / "pixel.png"
    path.write_bytes(base64.b64decode(PIXEL_PNG))
    repl = IPythonREPL(cwd=str(session.dir), session=session)
    repl.start()
    try:
        mixed = (
            f"attach_image(*([{str(path)!r}] * 5))\n"
            "from IPython.display import display\n"
            f"display({{'image/png': {PIXEL_PNG!r}}}, raw=True)"
        )
        assert "[image 6:" in repl.execute(mixed)
        assert len(repl.take_images()) == 6
        denied = repl.execute(mixed + f"\nattach_image({str(path)!r})")
        assert "Attach fewer images per call or compress/resize them" in denied
        assert "[image 1:" not in denied
        assert repl.take_images() == []
        assert "[image 1:" in repl.execute(f"attach({str(path)!r})")
        assert len(repl.take_images()) == 1
    finally:
        repl.shutdown()


def test_attach_validates_the_whole_batch_before_display(tmp_path, monkeypatch):
    from rlm.images import MAX_IMAGE_BYTES_PER_CALL, ImageBudgetExceeded, attach_image

    emitted = []
    monkeypatch.setattr("IPython.display.display", lambda *a, **kw: emitted.append(a))
    first = tmp_path / "first.png"
    first.write_bytes(base64.b64decode(PIXEL_PNG))
    last = tmp_path / "last.png"
    last.write_bytes(first.read_bytes())
    with last.open("ab") as stream:
        stream.truncate(MAX_IMAGE_BYTES_PER_CALL - first.stat().st_size)
    attach_image(first, last)
    assert len(emitted) == 2
    emitted.clear()
    with last.open("ab") as stream:
        stream.write(b"x")
    with pytest.raises(
        ImageBudgetExceeded, match="Attach fewer images per call or compress/resize"
    ):
        attach_image(first, last)
    assert emitted == []
    last.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="not a PNG"):
        attach_image(first, last)
    assert emitted == []
