import pytest

from conftest import DummyClient, DummyMessage, DummyToolCall, make_runtime_config

from rlm.config import ExecutionPolicy
from rlm.engine import (
    EMPTY_REPLY_NUDGE,
    MAX_EMPTY_REPLY_NUDGES,
    MAX_OUTPUT_CAP_NUDGES,
    OUTPUT_CAP_NUDGE,
    PLAN_REPLY_NUDGE,
    RLMEngine,
    _looks_like_plan,
)


def _records(session):
    import json

    return [
        json.loads(line)
        for line in (session.dir / "messages.jsonl").read_text().splitlines()
    ]


async def test_empty_reply_is_nudged_then_recovers(session):
    client = DummyClient(
        [
            DummyMessage(content=""),
            DummyMessage(tool_calls=[DummyToolCall("add", {"a": 1, "b": 2})]),
            DummyMessage(content="done"),
        ]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore
    result = await engine.run("add")
    assert result.answer == "done"
    nudges = [r for r in _records(session) if r.get("type") == "empty_reply_nudge"]
    assert len(nudges) == 1 and EMPTY_REPLY_NUDGE in nudges[0]["message"]["content"]
    assert nudges[0]["message"]["content"].startswith(
        '<runtime_event kind="nudge" reason="empty_reply">'
    )
    assert nudges[0]["provenance"] == {
        "source": "runtime",
        "kind": "nudge",
        "reason": "empty_reply",
    }
    # the nudge reached the model as a user message on the next call
    assert any(
        EMPTY_REPLY_NUDGE in str(m.get("content")) for m in client.calls[1]["messages"]
    )


async def test_empty_reply_gives_up_after_budget_and_resets_per_prompt(session):
    empties = [DummyMessage(content="") for _ in range(MAX_EMPTY_REPLY_NUDGES + 1)]
    client = DummyClient(
        empties
        + [
            DummyMessage(content=""),
            DummyMessage(content="second"),
        ]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore
    first = await engine.prompt("first")
    assert first.answer == ""
    assert len(client.calls) == MAX_EMPTY_REPLY_NUDGES + 1
    second = await engine.prompt("second")
    assert (
        second.answer == "second"
    )  # budget reset: the new turn's empty reply was nudged again
    nudges = [r for r in _records(session) if r.get("type") == "empty_reply_nudge"]
    assert len(nudges) == MAX_EMPTY_REPLY_NUDGES + 1


def test_looks_like_plan_heuristic():
    assert _looks_like_plan("Now let me apply all the changes:")
    assert _looks_like_plan(
        "Let me look at the unit tests related to the variable manager."
    )
    assert not _looks_like_plan(
        "The fix adds a `job_path` argument; all 12 tests pass."
    )
    assert not _looks_like_plan(
        "Let me summarize: " + "the change touches three files. " * 20
    )
    assert not _looks_like_plan("")


async def test_plan_like_reply_is_nudged_once(session):
    client = DummyClient(
        [
            DummyMessage(content="Now let me apply all the changes:"),
            DummyMessage(tool_calls=[DummyToolCall("add", {"a": 1, "b": 2})]),
            DummyMessage(content="Let me check the exports:"),  # second plan-like stop
            DummyMessage(content="done"),
        ]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore
    result = await engine.run("add")
    assert result.answer == "done"
    nudges = [r for r in _records(session) if r.get("type") == "plan_reply_nudge"]
    assert len(nudges) == 2 and PLAN_REPLY_NUDGE in nudges[0]["message"]["content"]
    assert nudges[0]["provenance"] == {
        "source": "runtime",
        "kind": "nudge",
        "reason": "plan_reply",
    }
    assert any(
        PLAN_REPLY_NUDGE in str(m.get("content")) for m in client.calls[1]["messages"]
    )


async def test_plan_like_reply_budget_is_one_per_stretch(session):
    client = DummyClient(
        [
            DummyMessage(content="Let me look at the tests:"),
            DummyMessage(content="Let me look at the tests:"),  # accepted: budget spent
        ]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore
    result = await engine.run("add")
    assert result.answer == "Let me look at the tests:"
    assert len(client.calls) == 2


@pytest.mark.parametrize(
    ("content", "stop_reason"),
    [("", "format_violation"), ("Let me check the exports:", "done")],
)
async def test_training_mode_ends_without_a_continuation_nudge(
    session, content, stop_reason
):
    client = DummyClient([DummyMessage(content=content)])
    engine = RLMEngine(
        client=client,  # type: ignore[arg-type]
        session=session,
        runtime_config=make_runtime_config(
            policy=ExecutionPolicy(max_depth=0, training_mode=True)
        ),
    )
    try:
        result = await engine.prompt("task")
        assert result.answer == content
        assert engine.stop_reason == stop_reason
        assert len(client.calls) == 1
    finally:
        await engine.aclose()


async def test_output_capped_reply_continues(session):
    client = DummyClient(
        [
            DummyMessage(content="I will first write the long", finish_reason="length"),
            DummyMessage(tool_calls=[DummyToolCall("add", {"a": 1, "b": 2})]),
            DummyMessage(content="done"),
        ]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore
    result = await engine.run("add")
    assert result.answer == "done"
    nudges = [r for r in _records(session) if r.get("type") == "output_cap_nudge"]
    assert len(nudges) == 1 and OUTPUT_CAP_NUDGE in nudges[0]["message"]["content"]
    # the cut-off reply and the nudge both reached the model on the next call
    sent = [str(m.get("content")) for m in client.calls[1]["messages"]]
    assert any("I will first write the long" in c for c in sent)
    assert any(OUTPUT_CAP_NUDGE in c for c in sent)


async def test_output_capped_replies_end_after_budget(session):
    capped = [
        DummyMessage(content=f"part {i}", finish_reason="length")
        for i in range(MAX_OUTPUT_CAP_NUDGES + 1)
    ]
    client = DummyClient(capped)
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore
    result = await engine.run("write")
    assert result.answer == f"part {MAX_OUTPUT_CAP_NUDGES}"
    assert len(client.calls) == MAX_OUTPUT_CAP_NUDGES + 1


async def test_output_capped_tool_call_is_not_run(session):
    client = DummyClient(
        [
            DummyMessage(
                tool_calls=[DummyToolCall("add", {"a": 1, "b": 2})],
                finish_reason="length",
            ),
            DummyMessage(content="done"),
        ]
    )
    engine = RLMEngine(
        client=client, session=session, runtime_config=make_runtime_config()
    )  # type: ignore
    result = await engine.run("add")
    assert result.answer == "done"
    sent = client.calls[1]["messages"]
    assert not any(m.get("role") == "tool" for m in sent)
    assert not any(m.get("tool_calls") for m in sent)
    assert any(OUTPUT_CAP_NUDGE in str(m.get("content")) for m in sent)
