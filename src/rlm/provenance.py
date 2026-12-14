"""Delimiters for harness-generated messages that travel in the user role.

Runtime notices and parent instructions carry origin tags and structured ledger
provenance for conversion to chat templates with distinct roles.

    <runtime_event kind="notice" unread="2" hints="env-prefix">...</runtime_event>
    <agent_input from="parent" agent="a1b2c3" kind="instruction">...</agent_input>
    <agent_input from="peer" agent="agent-2" kind="brief">[System message: ...]\n...</agent_input>

The human task prompt is never wrapped. Tool output keeps its own role.
"""

from __future__ import annotations

RUNTIME_EVENT = "runtime_event"
AGENT_INPUT = "agent_input"


def _attrs(attrs: dict[str, object]) -> str:
    parts = []
    for key, value in attrs.items():
        if value is None or value == "" or value == []:
            continue
        if isinstance(value, (list, tuple)):
            value = ",".join(str(v) for v in value)
        text = str(value).replace("&", "&amp;").replace('"', "&quot;")
        parts.append(f' {key}="{text}"')
    return "".join(parts)


def runtime_event(kind: str, text: str, **attrs: object) -> tuple[dict, dict]:
    """A user-role message for a runtime event, plus its provenance record.

    kind: notice (inbox count and hints), recovery (kernel restart), nudge (empty or
    plan-like reply), compaction (context summary)."""
    provenance = {
        "source": "runtime",
        "kind": kind,
        **{k: v for k, v in attrs.items() if v not in (None, "", [])},
    }
    content = (
        f'<{RUNTIME_EVENT} kind="{kind}"{_attrs(attrs)}>\n{text}\n</{RUNTIME_EVENT}>'
    )
    return {"role": "user", "content": content}, provenance


def agent_input(
    text: str, *, agent: str | None, kind: str, sender: str = "parent"
) -> tuple[dict, dict]:
    """A user-role message carrying another agent's input, plus its provenance record.

    sender: parent (kind: instruction or steer) or peer (kind: brief)."""
    provenance = {"source": "agent", "from": sender, "kind": kind}
    if agent:
        provenance["agent"] = agent
    content = (
        f'<{AGENT_INPUT} from="{sender}"{_attrs({"agent": agent, "kind": kind})}>\n'
        f"{origin_line(agent, kind, sender)}\n{text}\n</{AGENT_INPUT}>"
    )
    return {"role": "user", "content": content}, provenance


_WHAT = {"dm": "a direct message", "broadcast": "a broadcast", "brief": "your brief",
         "instruction": "an instruction", "steer": "a steering message"}


def origin_line(agent: str | None, kind: str, sender: str) -> str:
    """The first line of an agent_input: these messages share the user role with the task, so say plainly that this
    one is a system message relaying another AI agent, not the user."""
    who = agent or "another agent"
    if sender == "peer" and kind != "brief":
        source = f"{who}, another AI agent in this episode"
    else:
        source = f"{who}, the AI agent that spawned you"
    return f"[System message: {_WHAT.get(kind, 'a message')} from {source}. It is not from the user.]"
