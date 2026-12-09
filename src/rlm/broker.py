"""Framed local RPC used by model-controlled IPython kernels."""

from __future__ import annotations

import asyncio
import inspect
import json
import keyword
import struct
import time
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError
from typing_extensions import NotRequired, TypedDict

from rlm.types import AgentResult, RLMResult


MAX_REQUEST_BYTES = 1024 * 1024
MAX_RESPONSE_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class BrokerEndpoint:
    socket_path: str
    capability: str


_endpoint: BrokerEndpoint | None = None
_scope_id: str | None = None
_cell_deadline: float | None = None

_JSON_TO_PY = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def json_annotation(json_type: Any) -> Any:
    """Map one JSON schema type to a Python annotation; unions and unknown types stay unannotated."""
    if isinstance(json_type, list):
        types = [t for t in json_type if t != "null"]
        json_type = types[0] if len(types) == 1 else None
    if not isinstance(json_type, str):
        return inspect.Parameter.empty
    return _JSON_TO_PY.get(json_type, inspect.Parameter.empty)


class BrokerAgentSpawnRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["agent.spawn"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    task: Annotated[str, Field(min_length=1)]
    name: Annotated[str, Field(min_length=1)] | None
    persistent: bool
    independent: bool
    request_id: NotRequired[Annotated[str, Field(min_length=1, max_length=128)] | None]


class BrokerAgentGetRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["agent.get"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    name_or_id: Annotated[str, Field(min_length=1)]


class BrokerAgentListRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["agent.list"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    recursive: bool


class BrokerAgentHandleRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["agent.info", "agent.cancel"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    agent_id: Annotated[str, Field(min_length=1)]


class BrokerAgentHistoryRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["agent.history"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    agent_id: Annotated[str, Field(min_length=1)]
    offset: Annotated[int, Field(ge=0)]


class BrokerAgentResultRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["agent.result"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    agent_id: Annotated[str, Field(min_length=1)]
    yield_after: Annotated[float, Field(ge=0)]


class BrokerAgentWaitRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["agent.wait"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    agent_id: Annotated[str, Field(min_length=1)]
    timeout: Annotated[float, Field(ge=0, le=300, allow_inf_nan=False)]


class BrokerAgentMessageRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["agent.send", "agent.steer"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    agent_id: Annotated[str, Field(min_length=1)]
    message: Annotated[str, Field(min_length=1)]


class BrokerAgentReportRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["agent.report"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    message: Annotated[str, Field(min_length=1)]


class BrokerAgentDmRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["agent.dm"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    agent_id: Annotated[str, Field(min_length=1)]
    message: Annotated[str, Field(min_length=1)]
    message_id: NotRequired[Annotated[str, Field(min_length=1, max_length=128)] | None]


class BrokerAgentBroadcastRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["agent.broadcast"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    message: Annotated[str, Field(min_length=1)]
    message_id: NotRequired[Annotated[str, Field(min_length=1, max_length=128)] | None]


class BrokerAgentDeliveryRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["agent.delivery"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    message_id: Annotated[str, Field(min_length=1)]


class BrokerBoardReadRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["board.read"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    start_line: Annotated[int, Field(ge=1)]
    max_lines: Annotated[int, Field(ge=1, le=1000)]
    revision: NotRequired[Annotated[int, Field(ge=0)] | None]


class BrokerBoardSearchRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["board.search"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    query: Annotated[str, Field(min_length=1, max_length=1024)]
    limit: Annotated[int, Field(ge=1, le=100)]


class BrokerBoardAppendRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["board.append"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    text: Annotated[str, Field(min_length=1)]
    request_id: NotRequired[Annotated[str, Field(min_length=1, max_length=128)] | None]


class BrokerBoardEditRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["board.edit"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    old: Annotated[str, Field(min_length=1)]
    new: str
    expected_revision: Annotated[int, Field(ge=0)]
    request_id: NotRequired[Annotated[str, Field(min_length=1, max_length=128)] | None]


class BrokerBoardPostRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["board.post"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    topic: Annotated[str, Field(min_length=1, max_length=128)]
    message: Annotated[str, Field(min_length=1)]
    key: NotRequired[Annotated[str, Field(min_length=1, max_length=256)] | None]
    metadata: NotRequired[dict[str, Any] | None]


class BrokerBoardReadPostsRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["board.read_posts"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    topic: NotRequired[Annotated[str, Field(min_length=1, max_length=128)] | None]
    since_seq: Annotated[int, Field(ge=0)]
    limit: Annotated[int, Field(ge=1, le=500)]


class BrokerBoardClaimRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["board.claim"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    key: Annotated[str, Field(min_length=1, max_length=256)]
    ttl_s: Annotated[float, Field(gt=0, le=2_592_000.0)]
    note: str


class BrokerBoardReleaseRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["board.release"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    key: Annotated[str, Field(min_length=1, max_length=256)]


class BrokerBoardClaimsRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["board.claims"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    include_expired: bool


class BrokerBoardVoteRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["board.vote"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    proposal_id: Annotated[str, Field(min_length=1, max_length=256)]
    choice: Annotated[str, Field(min_length=1, max_length=256)]
    rationale: str


class BrokerBoardTallyRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["board.tally"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    proposal_id: Annotated[str, Field(min_length=1, max_length=256)]
    quorum: NotRequired[Annotated[int, Field(ge=1, le=1_000_000)] | None]


class BrokerArtifactReadRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["artifact.read"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    path: Annotated[str, Field(min_length=1, max_length=4096)]


class BrokerArtifactPublishRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["artifact.publish"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    path: Annotated[str, Field(min_length=1, max_length=4096)]
    candidate_path: Annotated[str, Field(min_length=1, max_length=4096)]
    expected_revision: Annotated[int, Field(ge=0)]
    request_id: NotRequired[Annotated[str, Field(min_length=1, max_length=128)] | None]


class BrokerPopulationRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["population.status", "population.answer"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]


class BrokerPopulationListRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["population.list"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    include_self: bool
    include_ended: bool


class BrokerPopulationEventsRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["population.events"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    after: Annotated[int, Field(ge=0)]
    limit: Annotated[int, Field(ge=1, le=500)]


class BrokerPopulationSubmitRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["population.submit"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    text: Annotated[str, Field(min_length=1, max_length=262_144)]
    expected_revision: Annotated[int, Field(ge=0)]


class BrokerPopulationHistoryRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["population.history"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    agent: Annotated[str, Field(min_length=1)]
    start: Annotated[int, Field(ge=0)]
    limit: Annotated[int, Field(ge=1, le=100)]
    query: NotRequired[Annotated[str, Field(min_length=1, max_length=1024)] | None]


class BrokerInboxListRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["inbox.list"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    unread_only: bool


class BrokerInboxReadRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["inbox.read"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    event_id: Annotated[str, Field(min_length=1)]


class BrokerShellRunRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["shell.run"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    command: Annotated[str, Field(min_length=1, max_length=65_536)]
    cwd: str | None
    yield_after: Annotated[float, Field(ge=0)] | None
    timeout: Annotated[float, Field(gt=0)] | None
    env: dict[str, str] | None


class BrokerShellResultRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["shell.result"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    job_id: Annotated[str, Field(min_length=1)]
    yield_after: Annotated[float, Field(ge=0)] | None


class BrokerShellEnvRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["shell.setenv", "shell.getenv"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    variables: dict[str, str] | None


class BrokerHintsRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["hints.mute", "hints.unmute", "hints.muted"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    tags: list[Annotated[str, Field(min_length=1, max_length=64)]]


class BrokerShellListRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["shell.list"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]


class BrokerShellHandleRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["shell.info", "shell.cancel"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    job_id: Annotated[str, Field(min_length=1)]


class BrokerShellReadRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["shell.read"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    job_id: Annotated[str, Field(min_length=1)]
    cursor: Annotated[int, Field(ge=0)]
    max_bytes: Annotated[int, Field(ge=1, le=65_536)]


class BrokerServicesStartRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["services.start"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    name: Annotated[str, Field(min_length=1, max_length=64)]
    command: Annotated[str, Field(min_length=1, max_length=65_536)]
    cwd: str | None
    env: dict[str, str] | None


class BrokerServicesListRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["services.list"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]


class BrokerServicesGetRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["services.get"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    name: Annotated[str, Field(min_length=1, max_length=64)]


class BrokerServicesTailRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["services.tail"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    name: Annotated[str, Field(min_length=1, max_length=64)]
    lines: Annotated[int, Field(ge=1)]


class BrokerServicesStopRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["services.stop"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    name: Annotated[str, Field(min_length=1, max_length=64)]
    grace: Annotated[float, Field(ge=0, le=60)]


class BrokerWatchAgentRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["watch.agent"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    agent_id: Annotated[str, Field(min_length=1)]
    every_turns: NotRequired[Annotated[int, Field(gt=0)] | None]
    every_tokens: NotRequired[Annotated[int, Field(gt=0)] | None]


class BrokerWatchJobRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["watch.job"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    job_id: Annotated[str, Field(min_length=1)]


class BrokerWatchPathRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["watch.path"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    path: Annotated[str, Field(min_length=1, max_length=4096)]
    recursive: bool


class BrokerWatchListRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["watch.list"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]


class BrokerWatchHandleRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["watch.get", "watch.cancel"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    subscription_id: Annotated[str, Field(min_length=1)]


class BrokerToolsSearchRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["tools.search"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    query: Annotated[str, Field(min_length=1, max_length=1024)]
    limit: Annotated[int, Field(ge=1, le=20)]
    server: str | None
    cursor: NotRequired[Annotated[str, Field(min_length=1, max_length=128)] | None]


class BrokerToolsGetRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["tools.get"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    name: Annotated[str, Field(min_length=1, max_length=96)]


class BrokerToolsServersRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid", strict=True)
    op: Literal["tools.servers"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]


class BrokerSkillRequest(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid")
    op: Literal["skill.call"]
    capability: Annotated[str, Field(min_length=1)]
    scope_id: Annotated[str, Field(min_length=1)]
    skill_capability: Annotated[str, Field(min_length=1)]
    arguments: dict[str, Any]


BrokerRequest = Annotated[
    BrokerAgentSpawnRequest
    | BrokerAgentGetRequest
    | BrokerAgentListRequest
    | BrokerAgentHandleRequest
    | BrokerAgentHistoryRequest
    | BrokerAgentResultRequest
    | BrokerAgentWaitRequest
    | BrokerSkillRequest
    | BrokerToolsSearchRequest
    | BrokerToolsGetRequest
    | BrokerToolsServersRequest
    | BrokerAgentMessageRequest
    | BrokerAgentReportRequest
    | BrokerAgentDmRequest
    | BrokerAgentBroadcastRequest
    | BrokerAgentDeliveryRequest
    | BrokerBoardReadRequest
    | BrokerBoardSearchRequest
    | BrokerBoardAppendRequest
    | BrokerBoardEditRequest
    | BrokerBoardPostRequest
    | BrokerBoardReadPostsRequest
    | BrokerBoardClaimRequest
    | BrokerBoardReleaseRequest
    | BrokerBoardClaimsRequest
    | BrokerBoardVoteRequest
    | BrokerBoardTallyRequest
    | BrokerArtifactReadRequest
    | BrokerArtifactPublishRequest
    | BrokerPopulationRequest
    | BrokerPopulationListRequest
    | BrokerPopulationEventsRequest
    | BrokerPopulationSubmitRequest
    | BrokerPopulationHistoryRequest
    | BrokerInboxListRequest
    | BrokerInboxReadRequest
    | BrokerShellRunRequest
    | BrokerShellResultRequest
    | BrokerShellListRequest
    | BrokerShellHandleRequest
    | BrokerShellEnvRequest
    | BrokerHintsRequest
    | BrokerShellReadRequest
    | BrokerServicesStartRequest
    | BrokerServicesListRequest
    | BrokerServicesGetRequest
    | BrokerServicesTailRequest
    | BrokerServicesStopRequest
    | BrokerWatchAgentRequest
    | BrokerWatchJobRequest
    | BrokerWatchPathRequest
    | BrokerWatchListRequest
    | BrokerWatchHandleRequest,
    Field(discriminator="op"),
]
_REQUEST_ADAPTER = TypeAdapter(BrokerRequest)


class _BrokerSuccess(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid")
    result: dict[str, Any] | list[dict[str, Any]] | str | None


class _BrokerFailure(TypedDict):
    __pydantic_config__ = ConfigDict(extra="forbid")
    error: str


BrokerResponse = _BrokerSuccess | _BrokerFailure
_RESPONSE_ADAPTER = TypeAdapter(BrokerResponse)


_RESULT_ADAPTER = TypeAdapter(RLMResult)
_AGENT_RESULT_ADAPTER = TypeAdapter(AgentResult)
_RESULT_FIELDS = {"status", "answer", "session_dir", "usage", "turns"}
_USAGE_FIELDS = {"prompt_tokens", "completion_tokens"}


def parse_request(value: dict[str, Any]) -> BrokerRequest:
    try:
        return _REQUEST_ADAPTER.validate_python(value)
    except ValidationError:
        raise ValueError("invalid broker request") from None


def result_to_payload(result: RLMResult) -> dict[str, Any]:
    return _RESULT_ADAPTER.dump_python(result, mode="json")


def agent_result_to_payload(result: AgentResult) -> dict[str, Any]:
    return _AGENT_RESULT_ADAPTER.dump_python(result, mode="json")


def result_from_payload(value: dict[str, Any]) -> AgentResult:
    usage = value.get("usage")
    if set(value) != _RESULT_FIELDS or not isinstance(usage, dict):
        raise RuntimeError("invalid response from RLM supervisor")
    if set(usage) != _USAGE_FIELDS:
        raise RuntimeError("invalid response from RLM supervisor")
    try:
        return _AGENT_RESULT_ADAPTER.validate_python(value)
    except ValidationError:
        raise RuntimeError("invalid response from RLM supervisor") from None


def is_active() -> bool:
    """Whether the current process is inside a brokered execution scope."""
    return _endpoint is not None and _scope_id is not None


def configure(endpoint: BrokerEndpoint | None) -> None:
    global _endpoint
    _endpoint = endpoint


def set_scope(scope_id: str | None, timeout: float | None = None) -> None:
    global _scope_id
    _scope_id = scope_id
    global _cell_deadline
    _cell_deadline = None if timeout is None else time.monotonic() + timeout


def shell_wait(seconds: float) -> float:
    """Leave time for the broker response before the execution kernel interrupts."""
    if _cell_deadline is None:
        return seconds
    return min(seconds, max(0.0, _cell_deadline - time.monotonic() - 1.0))


async def read_frame(
    reader: asyncio.StreamReader, max_bytes: int = MAX_REQUEST_BYTES
) -> dict[str, Any]:
    header = await reader.readexactly(4)
    size = struct.unpack(">I", header)[0]
    if size > max_bytes:
        raise ValueError(f"broker frame exceeds {max_bytes} bytes")
    payload = await reader.readexactly(size)
    value = json.loads(payload)
    if not isinstance(value, dict):
        raise ValueError("broker frame must contain a JSON object")
    return value


async def write_frame(
    writer: asyncio.StreamWriter,
    value: dict[str, Any],
    max_bytes: int = MAX_RESPONSE_BYTES,
) -> None:
    payload = json.dumps(value, separators=(",", ":")).encode()
    if len(payload) > max_bytes:
        raise ValueError(f"broker frame exceeds {max_bytes} bytes")
    writer.write(struct.pack(">I", len(payload)) + payload)
    await writer.drain()


async def agent_request(op: str, **arguments: Any) -> Any:
    """Invoke an agent operation using the current cell's identity."""
    if _endpoint is None or _scope_id is None:
        raise RuntimeError("agent operations are unavailable outside an active cell")
    request = parse_request(
        {
            "op": op,
            "capability": _endpoint.capability,
            "scope_id": _scope_id,
            **arguments,
        }
    )
    response = await _request(request)
    return response["result"]


async def call_skill(capability: str, arguments: dict[str, Any]) -> str:
    """Invoke a supervisor-owned skill through its opaque capability."""
    if _endpoint is None or _scope_id is None:
        raise RuntimeError("brokered calls are unavailable outside an active cell")
    response = await _request(
        {
            "op": "skill.call",
            "capability": _endpoint.capability,
            "scope_id": _scope_id,
            "skill_capability": capability,
            "arguments": arguments,
        }
    )
    result = response.get("result")
    if isinstance(result, dict) and set(result) == {"text", "images"}:
        from IPython.display import display

        for image in result["images"]:
            display({image["mime"]: image["data"]}, raw=True)
        result = result["text"]
    if not isinstance(result, str):
        raise RuntimeError("invalid skill response from RLM supervisor")
    return result


def make_skill(descriptor: dict[str, Any]):
    """Build a callable coroutine from a public brokered-skill descriptor."""
    capability = descriptor["capability"]
    name = descriptor.get("name") or "skill"
    description = descriptor["description"]
    schema = descriptor["input_schema"]

    properties = schema.get("properties", {})
    required = set(schema.get("required", []))
    parameters = [
        inspect.Parameter(
            field,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            default=inspect.Parameter.empty if field in required else None,
            annotation=json_annotation(value.get("type")),
        )
        for field, value in properties.items()
        if field.isidentifier() and not keyword.iskeyword(field)
    ]
    parameters.sort(
        key=lambda parameter: parameter.default is not inspect.Parameter.empty
    )
    signature = inspect.Signature(parameters, return_annotation=str)
    names = [parameter.name for parameter in parameters]

    async def run(*args: Any, **kwargs: Any) -> str:
        if len(args) > len(names):
            raise TypeError(f"{name}{signature} takes {len(names)} arguments")
        for field, value in zip(names, args):
            if field in kwargs:
                raise TypeError(f"{name}{signature} got '{field}' twice")
            kwargs[field] = value
        return await call_skill(capability, kwargs)

    run.__name__ = run.__qualname__ = name
    run.__signature__ = signature
    run.__doc__ = (
        description
        + "\n\nReturns text (str). Decode JSON text with json.loads(result); "
        "prose and CSV remain text."
    )
    run.schema = schema
    return run


async def _request(payload: BrokerRequest) -> BrokerResponse:
    if _endpoint is None:
        raise RuntimeError("brokered calls are unavailable outside an active cell")
    reader, writer = await asyncio.open_unix_connection(_endpoint.socket_path)
    try:
        await write_frame(
            writer,
            payload,
            MAX_REQUEST_BYTES,
        )
        raw_response = await read_frame(reader, MAX_RESPONSE_BYTES)
    finally:
        writer.close()
        await writer.wait_closed()
    try:
        response = _RESPONSE_ADAPTER.validate_python(raw_response)
    except ValidationError:
        raise RuntimeError("invalid response from RLM supervisor") from None
    if "error" in response:
        raise RuntimeError(response["error"])
    return response
