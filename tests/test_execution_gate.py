import json
import sys
from unittest.mock import Mock

import httpx
import pytest

from conftest import (
    DummyClient,
    DummyMessage,
    DummyToolCall,
    make_runtime_config,
    tool_result,
)
from rlm.config import ExecutionGateConfig, ExecutionPolicy
from rlm.engine import RLMEngine
from rlm.execution import RemoteREPL
from rlm.supervisor import SessionTreeSupervisor

GATE = ExecutionGateConfig(url="http://gate.test/tool", token="gate-secret")


@pytest.fixture
def gate(monkeypatch):
    decide = Mock()

    def handle(request):
        assert request.method == "POST" and request.url == GATE.url
        assert request.headers["Authorization"] == f"Bearer {GATE.token}"
        body = json.loads(request.content)
        assert set(body) == {"tool_call_id", "name", "arguments"}
        return decide(body)

    monkeypatch.setattr(
        httpx.HTTPTransport,
        "handle_request",
        httpx.MockTransport(handle).handle_request,
    )
    return decide


async def test_gate_preserves_history_and_checks_nested_calls(session, tmp_path, gate):
    gate.side_effect = [
        httpx.ReadError("lost reply"),
        httpx.Response(200, json={"action": "deny", "message": {"content": "refused"}}),
        httpx.Response(200, json={"action": "allow"}),
        httpx.Response(200, json={"action": "deny", "message": {"content": "no job"}}),
        httpx.Response(200, json={"action": "allow"}),
        httpx.Response(200, json={"action": "stop", "reason": ["halt"]}),
    ]
    config = make_runtime_config(
        execution_command=(sys.executable, "-m", "rlm.execution"),
        execution_gate=GATE,
        builtin_tools=("ipython", "bash"),
        policy=ExecutionPolicy(compaction=False),
    )
    child = DummyClient(
        [
            DummyMessage(
                tool_calls=[DummyToolCall("bash", {"command": "touch child"})]
            ),
            DummyMessage(content="done"),
        ]
    )
    supervisor = SessionTreeSupervisor(
        root_session=session,
        runtime_config=config,
        cwd=str(tmp_path),
        engine_factory=lambda **kwargs: RLMEngine(client=child, **kwargs),
    )
    denied = {"code": "open('cell', 'w').close()"}
    allowed = {
        "code": """
print([m['content'] for m in (await rlm.history()).messages if m['role'] == 'tool'])
try:
    await rlm.shell.run('touch job')
except RuntimeError as error:
    print(error)
print((await rlm.shell.run('echo allowed')).text.strip())
child = await rlm.agent.spawn('run a command')
await child.wait(timeout=30)
print((await child.result()).answer)
"""
    }
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("ipython", denied)]),
            DummyMessage(tool_calls=[DummyToolCall("ipython", allowed)]),
            DummyMessage(content="done"),
        ]
    )
    engine = RLMEngine(
        client=client,
        session=session,
        runtime_config=config,
        cwd=str(tmp_path),
        supervisor=supervisor,
    )
    try:
        await engine.prompt("test the gate")
    finally:
        await engine.aclose()
        await supervisor.aclose()

    assert tool_result(client) == "refused"
    assert tool_result(client, 1).splitlines() == [
        "['refused']",
        "no job",
        "allowed",
        "done",
    ]
    assert tool_result(child) == '["halt"]'
    assert not any((tmp_path / name).exists() for name in ("cell", "job", "child"))
    calls = [call.args[0] for call in gate.call_args_list]
    assert calls[0] == calls[1]
    assert len({call["tool_call_id"] for call in calls}) == 5
    assert [call["name"] for call in calls[1:]] == [
        "ipython",
        "ipython",
        "jobs.start",
        "jobs.start",
        "bash",
    ]
    assert [call["arguments"] for call in calls[1:3]] == [denied, allowed]
    assert calls[3]["arguments"]["command"] == "touch job"
    assert GATE.token not in (session.dir / "messages.jsonl").read_text()


@pytest.fixture
def repl(session):
    repl = RemoteREPL(
        command=("unused",), gate=GATE, session=session, cwd=str(session.dir)
    )
    repl._peer = Mock()
    yield repl
    repl.shutdown()


@pytest.mark.parametrize(
    "failure, attempts",
    [
        (httpx.ReadTimeout(GATE.token), 4),
        (httpx.Response(503, json={"action": "allow"}), 1),
        (httpx.Response(200, content=b"not JSON"), 1),
        (httpx.Response(200, json={"action": "unknown"}), 1),
        (httpx.Response(200, json={"action": "deny"}), 1),
    ],
)
def test_gate_errors_never_dispatch(repl, gate, failure, attempts):
    gate.side_effect = [failure] * attempts
    with pytest.raises(RuntimeError, match="execution gate") as error:
        repl.execute_tool("edit", {"path": "file"})
    assert GATE.token not in str(error.value) and GATE.url not in str(error.value)
    assert gate.call_count == attempts
    repl._peer.call.assert_not_called()


def test_gate_blocks_host_methods_except_event_polls(repl, gate):
    gate.side_effect = [
        httpx.Response(200, json={"action": "deny", "message": {}}),
        httpx.Response(200, json={"action": "stop", "reason": "stopped"}),
        httpx.Response(401),
    ]
    with pytest.raises(RuntimeError, match="execution blocked by policy"):
        repl.host_call("host.command", {})
    with pytest.raises(RuntimeError, match="stopped"):
        repl.host_call("services.start", {"name": "test"})
    with pytest.raises(RuntimeError, match="HTTP 401"):
        repl.host_call("watch.path", {"path": "."})
    repl.host_call("host.events", {"wait": 1})
    repl._peer.call.assert_called_once_with("host.events", {"wait": 1})
