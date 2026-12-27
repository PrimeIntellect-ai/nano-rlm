from conftest import DummyClient, DummyMessage, DummyToolCall, make_runtime_config

from rlm.config import ExecutionPolicy
from rlm.engine import RLMEngine


async def test_token_budget_stop_leaves_no_unanswered_tool_call(session):
    client = DummyClient(
        [
            DummyMessage(tool_calls=[DummyToolCall("add", {"a": 1, "b": 2})]),
            DummyMessage(content="ok"),
        ]
    )
    engine = RLMEngine(
        client=client,
        session=session,
        runtime_config=make_runtime_config(
            builtin_tools=("add",),
            policy=ExecutionPolicy(max_depth=0, max_tokens=1),
        ),
    )
    try:
        await engine.prompt("task")
        assert engine.stop_reason == "token_budget"
        open_calls = []
        for message in session.messages:
            if message.get("role") == "assistant" and message.get("tool_calls"):
                open_calls.extend(tc["id"] for tc in message["tool_calls"])
            elif message.get("role") == "tool":
                open_calls.remove(message["tool_call_id"])
        assert open_calls == []
    finally:
        await engine.aclose()
