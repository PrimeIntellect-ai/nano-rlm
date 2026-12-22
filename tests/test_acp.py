"""Native ACP transport and persistent engine lifecycle."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

from acp import PROTOCOL_VERSION, RequestError, spawn_agent_process, text_block
from acp.schema import EnvVariable, HttpHeader, HttpMcpServer, McpServerStdio
import pytest

from conftest import DummyClient, DummyMessage, DummyToolCall, make_runtime_config
from rlm.acp import (
    ACP_SEMANTIC_EDGES_METADATA_KEY,
    CONTRACT_METADATA_KEY,
    RUNTIME_METADATA_KEY,
    SESSION_METADATA_KEY,
    RLMACPAgent,
)
from rlm.engine import RLMEngine
from rlm.history import History
from rlm.client import call_with_retries
from rlm.config import (
    ExecutionPolicy,
    InvocationContext,
    ProviderConfig,
    RuntimeConfig,
)
from rlm.mcp import MCPHTTPServer, MCPStdioServer
from rlm.session import Session
from rlm.types import RLMResult, TokenUsage


def _runtime_metadata(**overrides: Any) -> dict[str, Any]:
    payload = {
        "session_id": "test-session",
        "model": "test-model",
        "provider": {
            "base_url": "http://interceptor",
            "api_key": "test-secret",
            "headers": {},
            "max_retries": 2,
        },
        "policy": {
            "max_depth": 0,
            "exec_timeout": 300,
            "max_tokens": None,
            "compaction": False,
            "summarize_at_tokens": None,
            "max_compactions": None,
            "max_compaction_attempts": 5,
            "max_concurrent_subagents": 4,
            "max_subagent_calls": None,
            "allow_git": False,
            "network_guidance": False,
        },
        "system_prompt_path": None,
        "append_to_system_prompt": None,
        "skills": [],
        "kernel_env": {},
        "search_api_key": None,
    }
    payload.update(overrides)
    return {RUNTIME_METADATA_KEY: payload}


async def _initialize(agent: RLMACPAgent):
    return await agent.initialize(PROTOCOL_VERSION)


async def _new_session(agent: RLMACPAgent, cwd: str, **kwargs: Any):
    await _initialize(agent)
    return await agent.new_session(cwd, **kwargs, **_runtime_metadata())


class _Client:
    def __init__(self) -> None:
        self.updates: list[tuple[str, Any]] = []

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        self.updates.append((session_id, update))


class _Engine:
    instances: list[_Engine] = []

    def __init__(
        self,
        *,
        cwd: str,
        session,
        mcp_servers: dict[str, Any],
        runtime_config=None,
        invocation_id: str,
    ) -> None:
        self.cwd = cwd
        self.session = session
        self.mcp_servers = mcp_servers
        self.runtime_config = runtime_config
        self.invocation_id = invocation_id
        self.prompts: list[str] = []
        self.prompt_started = asyncio.Event()
        self.closed = False
        self.stop_reason = "done"
        self.instances.append(self)

    async def prompt(self, prompt: str) -> RLMResult:
        self.prompts.append(prompt)
        self.prompt_started.set()
        if prompt == "wait":
            await asyncio.Future()
        if prompt == "fail":
            raise RuntimeError("transient failure")
        return RLMResult(
            answer=f"reply:{prompt}",
            usage=TokenUsage(prompt_tokens=3, completion_tokens=2),
            turns=len(self.prompts),
        )

    def close(self) -> None:
        self.closed = True

    async def aclose(self) -> None:
        self.close()

    def execution_snapshot(self) -> dict[str, Any]:
        return {
            "model": "test-model",
            "turns": len(self.prompts),
            "usage": {
                "prompt_tokens": len(self.prompts) * 3,
                "completion_tokens": len(self.prompts) * 2,
                "total_tokens": len(self.prompts) * 5,
            },
            "metrics": {},
            "programmatic_tool_call_stats": {
                "python_total": 0,
                "bash_total": 0,
                "by_tool_python": {},
                "by_tool_bash": {},
            },
            "supervisor": {"subagent_calls": 0, "active_subagent_calls": 0},
            "limits": {
                "training_mode": False,
                "max_depth": 0,
                "max_concurrent_subagents": 4,
                "max_subagent_calls": None,
                "max_tokens": None,
                "compaction": False,
                "summarize_at_tokens": None,
                "summary_budget_tokens": 24576,
                "max_compactions": None,
                "max_compaction_attempts": 5,
                "allow_git": False,
                "network_guidance": False,
            },
            "semantic_edges": {"edges": []},
        }


async def test_engine_rejects_unknown_tools_before_kernel_start(monkeypatch, session):
    def unexpected_start(self):
        pytest.fail("invalid tool selection must not start a kernel")

    monkeypatch.setattr("rlm.engine.IPythonREPL.start", unexpected_start)
    engine = RLMEngine(
        client=DummyClient([]),
        session=session,
        runtime_config=make_runtime_config(builtin_tools=("unknown-tool",)),
    )
    try:
        with pytest.raises(ValueError, match="unknown tool"):
            await engine.prompt("hello")
        assert engine._repl is None
    finally:
        await engine.aclose()


async def test_engine_prompt_preserves_conversation(session):
    client = DummyClient(
        [DummyMessage(content="first"), DummyMessage(content="second")]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore[arg-type]

    try:
        first = await engine.prompt("one")
        second = await engine.prompt("two")
    finally:
        await engine.aclose()

    assert first.answer == "first"
    assert second.answer == "second"
    assert first.turns == 1
    assert second.turns == 1
    assert first.usage == TokenUsage(prompt_tokens=1, completion_tokens=1)
    assert second.usage == TokenUsage(prompt_tokens=1, completion_tokens=1)
    assert engine._total_usage == TokenUsage(prompt_tokens=2, completion_tokens=2)
    assert session.messages[-4:] == [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "two"},
        {"role": "assistant", "content": "second"},
    ]
    first_headers = client.calls[0]["extra_headers"]
    second_headers = client.calls[1]["extra_headers"]
    assert first_headers["Idempotency-Key"] != second_headers["Idempotency-Key"]
    meta = json.loads((Path(session.dir) / "meta.json").read_text())
    assert meta["turns"] == 2
    assert meta["answer_preview"] == "second"


def test_execution_snapshot_after_finalize_is_numeric_and_credential_free(session):
    config = RuntimeConfig(
        model="test-model",
        provider=ProviderConfig(
            base_url="http://interceptor",
            api_key="provider-secret",
            headers={"X-Task": "header-secret"},
        ),
        invocation=InvocationContext(),
        policy=ExecutionPolicy(max_depth=1),
        kernel_env=(("TASK_TOKEN", "kernel-secret"),),
        search_api_key="search-secret",
    )
    (session.dir / "programmatic_tool_calls.jsonl").write_text(
        '{"tool":"demo","source":"python"}\n'
    )
    (session.dir / "sub-child").mkdir()
    engine = RLMEngine(
        client=DummyClient([]),  # type: ignore[arg-type]
        session=session,
        runtime_config=config,
    )
    engine._has_result = True
    engine._last_answer = "answer-secret"
    engine.close()

    snapshot = engine.execution_snapshot()

    assert snapshot["programmatic_tool_call_stats"]["by_tool_python"] == {"demo": 1}
    assert snapshot["metrics"]["sub_rlm_num_calls"] == 1
    assert snapshot["metrics"]["has_sub_rlm"] == 1
    assert all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for value in snapshot["metrics"].values()
    )
    serialized = json.dumps(snapshot)
    for secret in (
        "provider-secret",
        "header-secret",
        "kernel-secret",
        "search-secret",
        "answer-secret",
    ):
        assert secret not in serialized


async def test_engine_prompt_preserves_ipython_kernel(session):
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("ipython", {"code": "x = 41"})]),
            DummyMessage(content="stored"),
            DummyMessage(
                tool_calls=[DummyToolCall("ipython", {"code": "print(x + 1)"})]
            ),
            DummyMessage(content="done"),
        ]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore[arg-type]

    try:
        await engine.prompt("remember a value")
        result = await engine.prompt("use that value")
    finally:
        await engine.aclose()

    tool_messages = [
        message for message in client.calls[-1]["messages"] if message["role"] == "tool"
    ]
    assert result.answer == "done"
    assert tool_messages[-1]["content"].strip() == "42"


async def test_engine_cancelled_prompt_can_be_retried(session):
    client = DummyClient([DummyMessage(content="continued")])
    create = client.create
    prompt_started = asyncio.Event()

    async def block_first_prompt(**kwargs):
        if not prompt_started.is_set():
            client.calls.append(kwargs)
            prompt_started.set()
            await asyncio.Future()
        return await create(**kwargs)

    client.create = block_first_prompt
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore[arg-type]

    notice = "Supervisor: IPython restarted; Python state was lost."
    engine._pending_kernel_notices.append(notice)
    pending = asyncio.create_task(engine.prompt("cancel me"))
    await prompt_started.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    assert [message["role"] for message in session.messages] == ["system"]
    try:
        result = await engine.prompt("continue")
    finally:
        await engine.aclose()

    assert result.answer == "continued"
    assert result.turns == 1
    wrapped = f'<runtime_event kind="recovery">\n{notice}\n</runtime_event>'
    assert session.messages[-3:] == [
        {"role": "user", "content": "continue"},
        {"role": "user", "content": wrapped},
        {"role": "assistant", "content": "continued"},
    ]

    assert any(
        message.get("content") == wrapped for message in client.calls[-1]["messages"]
    )


async def test_model_call_idempotency_survives_retry_and_compaction(
    monkeypatch, session
):
    monkeypatch.setattr("rlm.client._RETRY_DELAYS", (0,))
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("ipython", {"code": "print(1)"})]),
            DummyMessage(content="summary"),
            DummyMessage(content="done"),
        ]
    )
    create = client.create
    attempts = []

    async def flaky_first_call(**kwargs):
        attempts.append(kwargs)
        if len(attempts) == 1:
            raise ConnectionResetError("retry")
        return await create(**kwargs)

    client.create = flaky_first_call
    config = RuntimeConfig(
        model="test-model",
        provider=ProviderConfig(base_url=None, api_key="test-key"),
        invocation=InvocationContext(),
        policy=ExecutionPolicy(compaction=True, summarize_at_tokens=1, max_depth=0),
    )
    engine = RLMEngine(
        client=client,  # type: ignore[arg-type]
        session=session,
        runtime_config=config,
    )

    try:
        result = await engine.prompt("compact")
    finally:
        await engine.aclose()

    assert result.answer == "done"
    assert (
        attempts[0]["extra_headers"]["Idempotency-Key"]
        == attempts[1]["extra_headers"]["Idempotency-Key"]
    )
    assert attempts[1]["extra_headers"]["x-stainless-retry-count"] == "1"
    turn, compaction, resumed = [call["extra_headers"] for call in client.calls]
    assert (
        len({header["Idempotency-Key"] for header in (turn, compaction, resumed)}) == 3
    )
    assert all(
        header["Idempotency-Key"] == header["X-ACP-Model-Request-ID"]
        for header in (turn, compaction, resumed)
    )
    semantic_edges = engine.execution_snapshot()["semantic_edges"]
    assert semantic_edges["edges"] == [
        {
            "source_request_id": turn["X-ACP-Model-Request-ID"],
            "target_request_id": compaction["X-ACP-Model-Request-ID"],
            "type": "compaction_attempt",
        },
        {
            "source_request_id": compaction["X-ACP-Model-Request-ID"],
            "target_request_id": resumed["X-ACP-Model-Request-ID"],
            "type": "compaction",
        },
    ]


async def test_latest_cancelled_prompt_does_not_finalize_prior_result(session):
    client = DummyClient([DummyMessage(content="first")])
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore[arg-type]
    await engine.prompt("one")

    prompt_started = asyncio.Event()

    async def block_prompt(**kwargs):
        prompt_started.set()
        await asyncio.Future()

    client.create = block_prompt
    pending = asyncio.create_task(engine.prompt("two"))
    await prompt_started.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    await engine.aclose()

    meta = json.loads((Path(session.dir) / "meta.json").read_text())
    assert meta["status"] == "running"
    assert "answer_preview" not in meta


async def test_depth_limit_is_a_completed_result(session):
    client = DummyClient([])
    engine = RLMEngine(
        client=client,
        session=session,
        runtime_config=make_runtime_config(
            invocation=InvocationContext(depth=1),
            policy=ExecutionPolicy(max_depth=0),
        ),
    )  # type: ignore[arg-type]

    result = await engine.run("too deep")

    meta = json.loads((Path(session.dir) / "meta.json").read_text())
    assert result.answer == "[depth limit 0 reached, cannot start]"
    assert meta["status"] == "done"
    assert meta["metrics"]["stop_reason"] == "depth_limit"


async def test_compaction_counts_seed_prompt(session):
    client = DummyClient([DummyMessage(content="summary")])
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore[arg-type]
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "original prompt"},
        {"role": "assistant", "content": "work"},
    ]

    try:
        await engine._compact_branch(messages, turn=0)
    finally:
        await engine.aclose()

    assert engine._metrics.num_compactions == 1
    assert engine._metrics.compaction_chars_dropped_mean == len("original promptwork")


async def test_engine_rollback_write_failure_is_fatal(monkeypatch, session):
    engine = RLMEngine(
        client=DummyClient([]), session=session, runtime_config=make_runtime_config()
    )
    session.log(
        {"type": "system", "message": {"role": "system", "content": "system"}},
        in_context=True,
    )
    engine._started = True
    engine._last_good = 1
    before = session.messages
    indices = session.context_indices
    write = session._msg_file.write

    def fail_rollback(line):
        if b'"reason": "rollback"' in line:
            raise OSError("write failed")
        return write(line)

    def fail_truncate(size):
        raise OSError("disk full during rollback")

    async def fail_prompt():
        engine._turn = 7
        engine._last_good = 3
        engine._compacted = True
        engine._branch_start_turn = 6
        raise RuntimeError("model failed")

    monkeypatch.setattr(session._msg_file, "write", fail_rollback)
    monkeypatch.setattr(session._msg_file, "truncate", fail_truncate)
    monkeypatch.setattr(engine, "_run_loop", fail_prompt)
    try:
        with pytest.raises(OSError, match="disk full during rollback"):
            await engine.prompt("fail")
        assert session.messages == before
        assert session.context_indices == indices
        assert engine._turn == 0
        assert engine._last_good == 1
        assert engine._branch_start_turn == 0
        assert not engine._compacted
        with pytest.raises(OSError, match="unusable"):
            await engine.prompt("retry")
    finally:
        await engine.aclose()


async def test_engine_failed_prompt_can_be_retried(session):
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("boom", {})]),
            DummyMessage(content="continued"),
        ]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore[arg-type]

    with pytest.raises(RuntimeError, match="boom"):
        await engine.prompt("fail")

    assert [message["role"] for message in session.messages] == ["system"]
    try:
        result = await engine.prompt("continue")
    finally:
        await engine.aclose()

    assert result.answer == "continued"
    assert result.turns == 1
    meta = json.loads((Path(session.dir) / "meta.json").read_text())
    assert meta["usage"] == {"prompt_tokens": 2, "completion_tokens": 2}
    log = [
        json.loads(line)
        for line in (Path(session.dir) / "messages.jsonl").read_text().splitlines()
        if json.loads(line)["type"] != "context_window"
    ]
    assert [entry["type"] for entry in log] == [
        "system",
        "user",
        "assistant",
        "prompt_rollback",
        "user",
        "assistant",
        "done",
    ]
    assert log[1]["message"] == {"role": "user", "content": "fail"}
    assert log[3]["prompt_id"] == log[1]["id"]
    assert log[3]["attempted_turns"] == 1
    assert log[3]["reason"] == "error"
    assert log[4]["message"] == {"role": "user", "content": "continue"}
    assert len({entry["id"] for entry in log}) == len(log)
    assert session.messages[-2:] == [
        {"role": "user", "content": "continue"},
        {"role": "assistant", "content": "continued"},
    ]


async def test_failed_prompt_restores_pre_compaction_context(session):
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("add", {"a": 1, "b": 2})]),
            DummyMessage(content="summary"),
            DummyMessage(tool_calls=[DummyToolCall("boom", {})]),
            DummyMessage(content="continued"),
        ]
    )
    config = RuntimeConfig(
        model="test-model",
        provider=ProviderConfig(base_url=None, api_key="test-key"),
        invocation=InvocationContext(),
        policy=ExecutionPolicy(compaction=True, summarize_at_tokens=1),
    )
    engine = RLMEngine(
        client=client,  # type: ignore[arg-type]
        session=session,
        runtime_config=config,
    )

    with pytest.raises(RuntimeError, match="boom"):
        await engine.prompt("fail after compacting")

    try:
        result = await engine.prompt("continue")
    finally:
        await engine.aclose()

    request_ids = [
        call["extra_headers"]["X-ACP-Model-Request-ID"] for call in client.calls
    ]
    semantic_edges = engine.execution_snapshot()["semantic_edges"]
    assert result.answer == "continued"
    initial, summary, compacted, retried = request_ids
    assert len({initial, summary, compacted, retried}) == 4
    assert semantic_edges["edges"] == [
        {
            "source_request_id": initial,
            "target_request_id": summary,
            "type": "compaction_attempt",
        },
        {
            "source_request_id": summary,
            "target_request_id": compacted,
            "type": "compaction",
        },
    ]


async def test_engine_cancel_masks_tool_cleanup_error(monkeypatch, session):
    started = threading.Event()
    interrupted = threading.Event()

    class FailingTool:
        def execute(self, args, context):
            started.set()
            assert interrupted.wait(timeout=5)
            raise RuntimeError("interrupted tool failed")

    class FakeREPL:
        def take_recovery_notices(self):
            return []

        def __init__(self):
            self.finished = False
            self.stopped = False

        async def run_in_thread(self, fn, *args):
            return await asyncio.to_thread(fn, *args)

        def interrupt(self):
            interrupted.set()

        def finish_interrupt(self):
            self.finished = True

        def shutdown(self):
            self.stopped = True

    monkeypatch.setattr(
        "rlm.engine.get_builtin_tool", lambda name, names=None: FailingTool()
    )
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("failing", {})]),
            DummyMessage(content="continued"),
        ]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore[arg-type]
    repl = FakeREPL()
    engine._started = True
    session.log(
        {"type": "system", "message": {"role": "system", "content": "system"}},
        in_context=True,
    )
    engine._repl = repl  # type: ignore[assignment]

    pending = asyncio.create_task(engine.prompt("cancel"))
    for _ in range(100):
        if started.is_set():
            break
        await asyncio.sleep(0.01)
    assert started.is_set()

    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending

    try:
        result = await engine.prompt("continue")
    finally:
        await engine.aclose()

    assert result.answer == "continued"
    assert repl.finished is True
    assert repl.stopped is True
    assert session.messages[-2:] == [
        {"role": "user", "content": "continue"},
        {"role": "assistant", "content": "continued"},
    ]


async def test_engine_cancelled_tool_recovers_kernel(session, tmp_path):
    started = tmp_path / "tool-started"
    client = DummyClient(
        [
            DummyMessage(
                tool_calls=[
                    DummyToolCall(
                        "ipython",
                        {
                            "code": (
                                "from pathlib import Path; import time; "
                                f"kept = 41; Path({str(started)!r}).touch(); "
                                "time.sleep(30)"
                            )
                        },
                    )
                ]
            ),
            DummyMessage(
                tool_calls=[DummyToolCall("ipython", {"code": "print(kept + 1)"})]
            ),
            DummyMessage(content="continued"),
        ]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore[arg-type]

    pending = asyncio.create_task(engine.prompt("cancel the tool"))
    for _ in range(100):
        if started.exists():
            break
        await asyncio.sleep(0.05)
    assert started.exists()

    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(pending, timeout=10)

    try:
        result = await engine.prompt("continue")
    finally:
        await engine.aclose()

    tool_messages = [
        message for message in client.calls[-1]["messages"] if message["role"] == "tool"
    ]
    assert result.answer == "continued"
    assert tool_messages[-1]["content"].strip() == "42"
    assert engine._metrics._ipython_call_count == 2


async def test_engine_failed_start_cleans_kernel_before_retry(
    monkeypatch, session, tmp_path
):
    monkeypatch.setenv("RLM_MAX_DEPTH", "1")
    repls = []

    class FakeREPL:
        def take_recovery_notices(self):
            return []

        def __init__(self, **kwargs):
            self.started = False
            self.stopped = False
            repls.append(self)

        async def run_in_thread(self, fn, *args):
            return await asyncio.to_thread(fn, *args)

        def start(self):
            self.started = True

        def shutdown(self):
            self.stopped = True

    monkeypatch.setattr("rlm.engine.IPythonREPL", FakeREPL)
    system_prompt = tmp_path / "system.txt"
    client = DummyClient([DummyMessage(content="continued")])
    config = RuntimeConfig(
        model="test-model",
        provider=ProviderConfig(base_url=None, api_key="test-key"),
        invocation=InvocationContext(),
        policy=ExecutionPolicy(max_depth=1),
        system_prompt_path=str(system_prompt),
        append_to_system_prompt="task-specific guidance",
    )
    engine = RLMEngine(
        client=client,  # type: ignore[arg-type]
        session=session,
        runtime_config=config,
    )

    with pytest.raises(FileNotFoundError):
        await engine.prompt("first")
    assert repls[0].started is True
    assert repls[0].stopped is True
    assert engine._repl is None

    system_prompt.write_text("system")
    result = await engine.prompt("retry")
    await engine.aclose()

    prompt = client.calls[-1]["messages"][0]["content"]
    assert prompt.startswith("system\n\ntask-specific guidance")
    assert "rlm.shell.run(" in prompt
    assert "Supervisor identity:" in prompt
    assert result.answer == "continued"
    assert len(repls) == 2
    assert repls[1].stopped is True


async def test_engine_failed_start_publishes_no_semantic_edge(monkeypatch, session):
    engine = RLMEngine(
        client=DummyClient([]),  # type: ignore[arg-type]
        session=session,
        runtime_config=make_runtime_config(),
    )

    async def fail_start(prompt: str) -> None:
        raise RuntimeError(f"cannot start: {prompt}")

    monkeypatch.setattr(engine, "_start", fail_start)

    with pytest.raises(RuntimeError, match="cannot start"):
        await engine.run("first")

    assert engine.execution_snapshot()["semantic_edges"] == {"edges": []}


async def test_acp_failed_session_creation_closes_session(monkeypatch, tmp_path):
    session = Session(tmp_path / "session")

    class FailingEngine:
        def __init__(self, **kwargs):
            raise RuntimeError("engine init failed")

    monkeypatch.setattr("rlm.acp.Session", lambda: session)
    monkeypatch.setattr("rlm.acp.RLMEngine", FailingEngine)
    agent = RLMACPAgent()
    await _initialize(agent)

    with pytest.raises(RuntimeError, match="engine init failed"):
        await agent.new_session(str(tmp_path), **_runtime_metadata())

    assert session._msg_file.closed is True
    assert agent._sessions == {}


async def test_acp_requires_runtime_metadata(tmp_path):
    agent = RLMACPAgent()

    await _initialize(agent)
    with pytest.raises(RequestError):
        await agent.new_session(str(tmp_path))

    assert agent._sessions == {}


async def test_acp_session_reuses_engine(monkeypatch, tmp_path):
    _Engine.instances.clear()
    monkeypatch.setenv("RLM_HOME", str(tmp_path / "rlm"))
    monkeypatch.setattr("rlm.acp.RLMEngine", _Engine)
    client = _Client()
    agent = RLMACPAgent()
    agent.on_connect(client)  # type: ignore[arg-type]

    initialized = await _initialize(agent)
    assert initialized.agent_capabilities.mcp_capabilities.http is True
    assert initialized.agent_capabilities.load_session is False
    assert initialized.agent_capabilities.field_meta is None
    assert initialized.field_meta == {
        CONTRACT_METADATA_KEY: True,
        "steering": {"supported": True},
        "notify": {"supported": True},
        "ai.prime.rlm/execution-v1": {
            "transports": ["stdio", "tcp"],
            "tools": ["ipython", "bash", "edit", "fetch"],
        },
    }

    created = await agent.new_session(
        str(tmp_path),
        mcp_servers=[
            HttpMcpServer(
                type="http",
                name="tools",
                url="http://127.0.0.1:8000/mcp",
                headers=[HttpHeader(name="Authorization", value="Bearer task")],
            ),
            McpServerStdio(
                name="local",
                command="/usr/bin/tool-server",
                args=["--stdio"],
                env=[EnvVariable(name="TOKEN", value="task-secret")],
            ),
        ],
        **_runtime_metadata(network_block=["example.org"]),
    )
    first = await agent.prompt(created.session_id, [text_block("one")])
    second = await agent.prompt(created.session_id, [text_block("two")])

    engine = _Engine.instances[0]
    assert engine.runtime_config.network_block == ("example.org",)
    assert engine.prompts == ["one", "two"]
    assert engine.mcp_servers == {
        "tools": MCPHTTPServer(
            url="http://127.0.0.1:8000/mcp",
            headers={"Authorization": "Bearer task"},
        ),
        "local": MCPStdioServer(
            command="/usr/bin/tool-server",
            args=["--stdio"],
            env={"TOKEN": "task-secret"},
        ),
    }
    assert [update.content.text for _, update in client.updates] == [
        "reply:one",
        "reply:two",
    ]
    assert first.usage.total_tokens == 5
    assert second.stop_reason == "end_turn"
    assert created.field_meta is None
    first_snapshot = first.field_meta[SESSION_METADATA_KEY]
    assert first_snapshot["session_id"] == "test-session"
    assert first_snapshot["turns"] == 1
    assert first_snapshot["usage"]["total_tokens"] == 5
    assert first_snapshot["last_stop_reason"] == "done"
    second_snapshot = second.field_meta[SESSION_METADATA_KEY]
    assert second_snapshot["session_id"] == "test-session"
    assert second_snapshot["turns"] == 2
    assert second_snapshot["usage"]["total_tokens"] == 10
    assert second_snapshot["last_stop_reason"] == "done"
    assert first.field_meta[ACP_SEMANTIC_EDGES_METADATA_KEY] == {"edges": []}

    closed = await agent.close_session(created.session_id)
    closed_snapshot = closed.field_meta[SESSION_METADATA_KEY]
    assert closed_snapshot["session_id"] == "test-session"
    assert closed_snapshot["turns"] == 2
    assert closed_snapshot["last_stop_reason"] == "done"
    assert "semantic_edges" not in closed_snapshot
    assert closed.field_meta[ACP_SEMANTIC_EDGES_METADATA_KEY] == {"edges": []}
    assert "test-secret" not in closed.model_dump_json(by_alias=True)
    assert engine.closed is True


@pytest.mark.parametrize(
    "policy,stop_reason,last_stop_reason",
    [
        pytest.param({}, "end_turn", "done", id="answered"),
        pytest.param(
            {"max_total_turns": 1},
            "max_turn_requests",
            "max_total_turns",
            id="max-total-turns",
        ),
        pytest.param(
            {"max_total_tokens": 1},
            "max_tokens",
            "max_total_tokens",
            id="max-total-tokens",
        ),
        pytest.param({"max_tokens": 1}, "max_tokens", "token_budget", id="max-tokens"),
    ],
)
async def test_acp_stop_reason_names_the_spent_limit(
    monkeypatch, tmp_path, policy, stop_reason, last_stop_reason
):
    monkeypatch.setenv("RLM_HOME", str(tmp_path / "rlm"))
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("add", {"a": 1, "b": 2})]),
            DummyMessage(content="done"),
        ]
    )
    monkeypatch.setattr(
        "rlm.acp.RLMEngine", lambda **kwargs: RLMEngine(client=client, **kwargs)
    )
    agent = RLMACPAgent()
    agent.on_connect(_Client())  # type: ignore[arg-type]
    await _initialize(agent)
    metadata = _runtime_metadata()
    metadata[RUNTIME_METADATA_KEY]["policy"].update(policy)
    created = await agent.new_session(str(tmp_path), mcp_servers=[], **metadata)
    try:
        response = await agent.prompt(created.session_id, [text_block("count")])
    finally:
        await agent.close_session(created.session_id)

    assert response.stop_reason == stop_reason
    snapshot = response.field_meta[SESSION_METADATA_KEY]
    assert snapshot["last_stop_reason"] == last_stop_reason


@pytest.mark.parametrize(
    ("attempts", "training_mode", "effective_attempts"),
    [(1, False, 1), (5, False, 5), (5, True, 1)],
)
async def test_acp_prompt_snapshot_records_compaction_edge(
    monkeypatch, tmp_path, attempts, training_mode, effective_attempts
):
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("add", {"a": 1, "b": 2})]),
            DummyMessage(tool_calls=[DummyToolCall("add", {"a": 3, "b": 4})]),
            DummyMessage(content="  "),
            DummyMessage(content="summary"),
            DummyMessage(content="done"),
        ]
    )

    def make_engine(**kwargs):
        return RLMEngine(client=client, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("rlm.acp.RLMEngine", make_engine)
    agent = RLMACPAgent()
    agent.on_connect(_Client())  # type: ignore[arg-type]
    runtime_metadata = _runtime_metadata()
    runtime_metadata[RUNTIME_METADATA_KEY]["builtin_tools"] = ["add"]
    runtime_metadata[RUNTIME_METADATA_KEY]["policy"]["compaction"] = True
    runtime_metadata[RUNTIME_METADATA_KEY]["policy"]["summarize_at_tokens"] = 1
    runtime_metadata[RUNTIME_METADATA_KEY]["policy"]["max_compaction_attempts"] = (
        attempts
    )
    runtime_metadata[RUNTIME_METADATA_KEY]["policy"]["training_mode"] = training_mode
    created = await agent.new_session(str(tmp_path), **runtime_metadata)

    try:
        response = await agent.prompt(created.session_id, [text_block("compact")])
        snapshot = response.field_meta[SESSION_METADATA_KEY]
        assert snapshot["limits"]["training_mode"] is training_mode
        assert snapshot["limits"]["max_compaction_attempts"] == effective_attempts
        assert all(
            [tool["function"]["name"] for tool in call["tools"]] == ["add"]
            for call in client.calls
        )
        outputs = [
            message["content"]
            for message in client.calls[1]["messages"]
            if message["role"] == "tool"
        ]
        assert outputs == ["3"]
        semantic_edges = response.field_meta[ACP_SEMANTIC_EDGES_METADATA_KEY]
        request_ids = [
            call["extra_headers"]["X-ACP-Model-Request-ID"] for call in client.calls
        ]
        if effective_attempts == 1:
            turn, rejected_tool = request_ids
            assert response.stop_reason == "end_turn"
            assert (
                response.field_meta[SESSION_METADATA_KEY]["last_stop_reason"]
                == "format_violation"
            )
            assert semantic_edges["edges"] == [
                {
                    "source_request_id": turn,
                    "target_request_id": rejected_tool,
                    "type": kind,
                }
                for kind in ("compaction_attempt", "format_violation")
            ]
            return
        turn, rejected_tool, rejected_empty, accepted, resumed = request_ids
        assert semantic_edges["edges"] == [
            {
                "source_request_id": turn,
                "target_request_id": rejected_tool,
                "type": "compaction_attempt",
            },
            {
                "source_request_id": turn,
                "target_request_id": rejected_empty,
                "type": "compaction_attempt",
            },
            {
                "source_request_id": turn,
                "target_request_id": accepted,
                "type": "compaction_attempt",
            },
            {
                "source_request_id": accepted,
                "target_request_id": resumed,
                "type": "compaction",
            },
        ]
    finally:
        await agent.close_session(created.session_id)


async def test_acp_cancel_keeps_session_reusable(monkeypatch, tmp_path):
    _Engine.instances.clear()
    monkeypatch.setenv("RLM_HOME", str(tmp_path / "rlm"))
    monkeypatch.setattr("rlm.acp.RLMEngine", _Engine)
    agent = RLMACPAgent()
    agent.on_connect(_Client())  # type: ignore[arg-type]
    created = await _new_session(agent, str(tmp_path))
    engine = _Engine.instances[0]

    pending = asyncio.create_task(
        agent.prompt(created.session_id, [text_block("wait")])
    )
    await engine.prompt_started.wait()
    await agent.cancel(created.session_id)

    cancelled = await pending
    assert cancelled.stop_reason == "cancelled"
    assert SESSION_METADATA_KEY in cancelled.field_meta
    assert ACP_SEMANTIC_EDGES_METADATA_KEY in cancelled.field_meta
    assert engine.closed is False
    resumed = await agent.prompt(created.session_id, [text_block("after")])
    assert resumed.stop_reason == "end_turn"
    assert engine.prompts == ["wait", "after"]

    await agent.close_session(created.session_id)


@pytest.mark.parametrize("model_transport", [False, True])
async def test_acp_failed_prompt_keeps_session_reusable(
    monkeypatch, tmp_path, model_transport
):
    _Engine.instances.clear()
    monkeypatch.setenv("RLM_HOME", str(tmp_path / "rlm"))
    monkeypatch.setattr("rlm.acp.RLMEngine", _Engine)
    agent = RLMACPAgent()
    agent.on_connect(_Client())  # type: ignore[arg-type]
    created = await _new_session(agent, str(tmp_path))
    engine = _Engine.instances[0]

    if model_transport:
        monkeypatch.setattr("rlm.client._RETRY_DELAYS", (0,))
        original_prompt = engine.prompt
        attempts = []

        async def disconnected(**kwargs):
            attempts.append(kwargs)
            raise ConnectionResetError("model connection lost")

        async def prompt_with_model_failure(prompt):
            if prompt == "fail":
                engine.prompts.append(prompt)
                return await call_with_retries(disconnected)
            return await original_prompt(prompt)

        monkeypatch.setattr(engine, "prompt", prompt_with_model_failure)

    with pytest.raises(RequestError if model_transport else RuntimeError) as excinfo:
        await agent.prompt(created.session_id, [text_block("fail")])

    if model_transport:
        assert len(attempts) == 2
        assert excinfo.value.data == {
            "kind": "model_transport",
            "retryable": True,
            "details": "ConnectionResetError: model connection lost",
        }
    else:
        assert str(excinfo.value) == "transient failure"

    resumed = await agent.prompt(created.session_id, [text_block("after")])
    assert resumed.stop_reason == "end_turn"
    assert engine.prompts == ["fail", "after"]
    assert engine.closed is False

    closed = await agent.close_session(created.session_id)
    assert closed.field_meta[SESSION_METADATA_KEY]["last_stop_reason"] == "done"


async def test_acp_close_rejects_queued_prompt(monkeypatch, tmp_path):
    _Engine.instances.clear()
    monkeypatch.setenv("RLM_HOME", str(tmp_path / "rlm"))
    monkeypatch.setattr("rlm.acp.RLMEngine", _Engine)
    agent = RLMACPAgent()
    agent.on_connect(_Client())  # type: ignore[arg-type]
    created = await _new_session(agent, str(tmp_path))
    engine = _Engine.instances[0]

    running = asyncio.create_task(
        agent.prompt(created.session_id, [text_block("wait")])
    )
    await engine.prompt_started.wait()
    queued = asyncio.create_task(
        agent.prompt(created.session_id, [text_block("after")])
    )
    await asyncio.sleep(0)

    await agent.close_session(created.session_id)

    assert (await running).stop_reason == "cancelled"
    with pytest.raises(RequestError):
        await queued
    assert engine.prompts == ["wait"]
    assert engine.closed is True


async def test_acp_stdio_lifecycle(tmp_path):
    executable = str(Path(sys.executable).parent / "rlm")
    env = {**os.environ, "RLM_HOME": str(tmp_path / "rlm")}

    async with spawn_agent_process(_Client(), executable, "--acp", env=env) as (
        connection,
        _process,
    ):
        initialized = await connection.initialize(PROTOCOL_VERSION)
        created = await connection.new_session(
            cwd=str(tmp_path),
            mcp_servers=[],
            **_runtime_metadata(session_id="wire-session"),
        )
        closed = await connection.close_session(created.session_id)

    assert initialized.agent_info.name == "rlm"
    assert initialized.field_meta == {
        CONTRACT_METADATA_KEY: True,
        "steering": {"supported": True},
        "notify": {"supported": True},
        "ai.prime.rlm/execution-v1": {
            "transports": ["stdio", "tcp"],
            "tools": ["ipython", "bash", "edit", "fetch"],
        },
    }
    assert created.field_meta is None
    assert closed.field_meta[SESSION_METADATA_KEY]["session_id"] == "wire-session"


@pytest.mark.parametrize("cancel_after_delivery", [False, True])
async def test_steering_at_model_boundary_and_retry(
    session, monkeypatch, cancel_after_delivery
):
    client = DummyClient(
        [DummyMessage(content="initial"), DummyMessage(content="notified")]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )
    entered = asyncio.Event()
    release = asyncio.Event()
    second_entered = asyncio.Event()
    finish = asyncio.Event()
    create = client.create

    async def blocked_create(**kwargs):
        if not client.calls:
            entered.set()
            await release.wait()
        else:
            second_entered.set()
            await finish.wait()
        return await create(**kwargs)

    monkeypatch.setattr(client, "create", blocked_create)
    assert (await engine.steer("mention", "n1"))["outcome"] == "promptRequired"
    turn = asyncio.create_task(engine.prompt("work"))
    try:
        await asyncio.wait_for(entered.wait(), 20)
        receipt = asyncio.create_task(engine.steer("mention", "n1"))
        duplicate = asyncio.create_task(engine.steer("mention", "n1"))
        await asyncio.sleep(0)
        assert not receipt.done()
        release.set()
        assert await asyncio.wait_for(receipt, 5) == {"outcome": "injected"}
        assert await duplicate == {"outcome": "injected"}
        await second_entered.wait()
        if cancel_after_delivery:
            turn.cancel()
            with pytest.raises(asyncio.CancelledError):
                await turn
        else:
            finish.set()
            assert (await turn).answer == "notified"
        assert (
            sum(
                m.get("content") == "mention"
                for m in History(engine.session.dir).user_messages()
            )
            == 1
        )
        assert sum(m.get("content") == "mention" for m in engine.session.messages) == 1
        assert await engine.steer("mention", "n1") == {"outcome": "injected"}
        with pytest.raises(ValueError, match="different content"):
            await engine.steer("changed", "n1")
        assert (await engine.steer("later", "n2"))["outcome"] == "promptRequired"
    finally:
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        await engine.aclose()


async def test_acp_steering_capability_validation_and_idle(tmp_path):
    agent = RLMACPAgent()
    initialized = await _initialize(agent)
    assert initialized.field_meta["steering"] == {"supported": True}
    session = await _new_session(agent, str(tmp_path))
    try:
        params = {
            "sessionId": session.session_id,
            "prompt": [{"type": "text", "text": "mention"}],
        }
        assert await agent.ext_method("session/steering", params) == {
            "outcome": "promptRequired",
            "reason": "noRunningTurn",
        }
        with pytest.raises(RequestError):
            await agent.ext_method("session/steering", {**params, "prompt": []})
        with pytest.raises(RequestError):
            await agent.ext_method("unknown", params)
    finally:
        await agent.shutdown()


async def test_steering_wakes_native_wait_after_tool_result(session):
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("wait", {"timeout": 300})]),
            DummyMessage(content="notified"),
        ]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )
    turn = asyncio.create_task(engine.prompt("wait for a mention"))

    async def wake_and_finish():
        while (
            engine._supervisor is None
            or engine._supervisor._invocations[engine._invocation_id].status
            != "waiting"
        ):
            await asyncio.sleep(0.01)
        assert await engine.steer("mention", "wait-mention") == {"outcome": "injected"}
        assert (await turn).answer == "notified"

    try:
        await asyncio.wait_for(wake_and_finish(), timeout=10)
        messages = client.calls[-1]["messages"]
        index = next(i for i, m in enumerate(messages) if m.get("content") == "mention")
        assert messages[index - 1]["role"] == "tool"
        assert messages[index - 1]["tool_call_id"] == "call_0"
    finally:
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        await engine.aclose()


async def test_notice_wakes_native_wait_and_follows_the_tool_result(session):
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("wait", {"timeout": 300})]),
            DummyMessage(content="notified"),
        ]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )
    assert (await engine.notify("DM from b1: hi", "d1"))["outcome"] == "promptRequired"
    turn = asyncio.create_task(engine.prompt("wait for a mention"))

    async def wake_and_finish():
        while (
            engine._supervisor is None
            or engine._supervisor._invocations[engine._invocation_id].status
            != "waiting"
        ):
            await asyncio.sleep(0.01)
        receipt = await engine.notify("DM from b1: hi", "d1")
        assert receipt == {"outcome": "delivered"}
        assert await engine.notify("DM from b1: hi", "d1") == receipt
        with pytest.raises(ValueError, match="different content"):
            await engine.notify("changed", "d1")
        assert (await turn).answer == "notified"

    try:
        await asyncio.wait_for(wake_and_finish(), timeout=10)
        messages = client.calls[-1]["messages"]
        index = next(
            i
            for i, m in enumerate(messages)
            if "DM from b1: hi" in str(m.get("content"))
        )
        assert messages[index - 1]["role"] == "tool"
        assert messages[index]["role"] == "user"
        assert 'kind="client"' in messages[index]["content"], "a runtime notice"
        assert not any(
            m.get("content") == "DM from b1: hi"
            for m in History(engine.session.dir).user_messages()
        ), "not a user message"
    finally:
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        await engine.aclose()


async def test_a_delivered_notice_survives_a_failed_turn(session):
    # The model call after the notice fails (the client has nothing more scripted)
    client = DummyClient(
        [DummyMessage(tool_calls=[DummyToolCall("wait", {"timeout": 300})])]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )
    turn = asyncio.create_task(engine.prompt("wait for a mention"))

    async def notify_while_waiting():
        while (
            engine._supervisor is None
            or engine._supervisor._invocations[engine._invocation_id].status
            != "waiting"
        ):
            await asyncio.sleep(0.01)
        return await engine.notify("DM from b1: hi", "d1")

    try:
        receipt = await asyncio.wait_for(notify_while_waiting(), timeout=60)
        assert receipt == {"outcome": "delivered"}
        with pytest.raises(AssertionError, match="exhausted"):
            await turn
        # Rolled back, the context keeps the notice its receipt reported delivered
        assert any(
            "DM from b1: hi" in str(m.get("content")) for m in engine.session.messages
        )
    finally:
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        await engine.aclose()


async def test_a_notice_that_finds_the_final_reply_says_no_turn_runs(
    session, monkeypatch
):
    client = DummyClient([DummyMessage(content="answer")])
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )
    entered, release = asyncio.Event(), asyncio.Event()
    create = client.create

    async def blocked_create(**kwargs):
        entered.set()
        await release.wait()
        return await create(**kwargs)

    monkeypatch.setattr(client, "create", blocked_create)
    turn = asyncio.create_task(engine.prompt("work"))
    try:
        await asyncio.wait_for(entered.wait(), 20)
        receipt = asyncio.create_task(engine.notify("late DM", "d2"))
        await asyncio.sleep(0)
        release.set()
        assert (await turn).answer == "answer", "a notice never extends a turn"
        assert await receipt == {
            "outcome": "promptRequired",
            "reason": "noRunningTurn",
        }
    finally:
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        await engine.aclose()


async def test_acp_notify_route(tmp_path):
    agent = RLMACPAgent()
    initialized = await _initialize(agent)
    assert initialized.field_meta["notify"] == {"supported": True}
    session = await _new_session(agent, str(tmp_path))
    try:
        params = {
            "sessionId": session.session_id,
            "prompt": [{"type": "text", "text": "DM"}],
        }
        assert await agent.ext_method("session/notify", params) == {
            "outcome": "promptRequired",
            "reason": "noRunningTurn",
        }
        with pytest.raises(RequestError):
            await agent.ext_method("session/notify", {**params, "prompt": []})
    finally:
        await agent.shutdown()


async def test_steering_unconsumed_at_budget_boundary(session, monkeypatch):
    client = DummyClient([DummyMessage(content="done")])
    engine = RLMEngine(
        client=client,
        session=session,
        runtime_config=make_runtime_config(
            policy=ExecutionPolicy(max_total_turns=1, compaction=False)
        ),
    )
    entered, release = asyncio.Event(), asyncio.Event()
    create = client.create

    async def blocked_create(**kwargs):
        entered.set()
        await release.wait()
        return await create(**kwargs)

    monkeypatch.setattr(client, "create", blocked_create)
    turn = asyncio.create_task(engine.prompt("work"))
    try:
        await asyncio.wait_for(entered.wait(), 10)
        receipt = asyncio.create_task(engine.steer("mention", "capped"))
        await asyncio.sleep(0)
        release.set()
        await turn
        assert (await receipt)["outcome"] == "promptRequired"
        assert all(m.get("content") != "mention" for m in session.messages)
        assert "capped" not in engine._steering_ids
    finally:
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        await engine.aclose()
