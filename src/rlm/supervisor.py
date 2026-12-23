"""Trusted lifecycle manager for one recursive RLM session tree."""

from __future__ import annotations

import asyncio
import heapq
import itertools
import json
import os
import re
import secrets
import shlex
import shutil
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rlm.broker import (
    BrokerEndpoint,
    parse_request,
    read_frame,
    agent_result_to_payload,
    result_to_payload,
    write_frame,
)
from rlm.config import RuntimeConfig
from rlm.semantic import SemanticEdgeTracker
from rlm.mcp import (
    MCPRegistry,
    MCPServer,
    MCPToolDescriptor,
    write_skill_modules,
)
from rlm.shell_jobs import (
    RUN_BLOCK_MAX_SECONDS,
    RUN_DETACH_SECONDS,
    RUN_TEXT_BYTES,
    JobRecord,
    ShellJobs,
)
from rlm.service_manager import ServiceManager
from rlm.subscriptions import Subscription, Subscriptions
from rlm.tools.ipython import build_kernel_env
from rlm.workspace_host import RemoteHost, RemoteShellJobs
from rlm.tools.git_block import find_blocked_command, refusal
from rlm.session import Session
from rlm.skills.search import run_with_api_key as run_search
from rlm.types import AgentResult, ProgrammaticToolCallStats, RLMResult, TokenUsage

# Per-agent limits for runtime hints.
MAX_LONG_RUN_NOTES = 3
MAX_WAIT_HELD_JOB_HINTS = 2
# shell.completed events carry this much of the end of the output.
COMPLETED_TAIL_BYTES = 4 * 1024
# The next turn's notice of a finished job shows this much of that tail.
COMPLETED_NOTICE_CHARS = 1500
# Hint once per variable after this many command prefixes.
ENV_PREFIX_HINT_AFTER = 3
_ENV_ASSIGNMENT_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$", re.S)


def _leading_env_assignments(command: str) -> list[tuple[str, str]]:
    """Read leading assignments after an optional `cd dir &&` and `env`."""
    first = re.split(r"\s*(?:&&|\|\||;|\|)\s*", command.strip(), maxsplit=1)
    segment = first[0]
    if segment.startswith("cd ") and len(first) > 1:
        segment = re.split(r"\s*(?:&&|\|\||;|\|)\s*", first[1].strip(), maxsplit=1)[0]
    try:
        words = shlex.split(segment)
    except ValueError:
        words = segment.split()
    if words and words[0] == "env":
        words = words[1:]
    out: list[tuple[str, str]] = []
    for word in words:
        match = _ENV_ASSIGNMENT_RE.match(word)
        if not match:
            break
        out.append((match.group(1), match.group(2)))
    return out


if TYPE_CHECKING:
    from rlm.engine import RLMEngine


MAX_BROKER_CONNECTIONS = 128
BROKER_INITIAL_FRAME_TIMEOUT_SECONDS = 5
MAX_INBOX_EVENTS = 10_000
MAX_MESSAGE_BYTES = 65_536


@dataclass
class _Invocation:
    id: str
    parent_id: str | None
    capability: str
    session: Session
    runtime_config: RuntimeConfig
    cwd: str
    mcp_servers: dict[str, MCPServer]
    spawned_by_request_id: str | None = None
    name: str | None = None
    task: str = ""
    persistent: bool = False
    status: str = "starting"
    created_at: float = field(default_factory=time.time)
    started_at: float = field(default_factory=time.monotonic)
    finished_at: float | None = None
    error: str | None = None
    cleanup_error: str | None = None
    released: bool = False
    result: RLMResult | None = None
    shell_env: dict[str, str] = field(default_factory=dict)  # rlm.shell.setenv overlay
    notes: list[tuple[str, str]] = field(
        default_factory=list
    )  # (tag, text) for next turn
    muted_hints: set[str] = field(default_factory=set)  # rlm.hints.mute()
    long_run_notes: int = 0
    env_prefixes: dict[str, int] = field(default_factory=dict)  # VAR -> prefix count
    env_prefix_hinted: set[str] = field(default_factory=set)
    result_request_id: str | None = None
    engine: RLMEngine | None = None
    runner: asyncio.Task[None] | None = None
    stop_task: asyncio.Task[None] | None = None
    done: asyncio.Event = field(default_factory=asyncio.Event)
    inbox: list[dict] = field(default_factory=list)
    instructions: list[dict] = field(default_factory=list)
    inbox_error: str | None = None
    announced: int = 0  # events seen by the last notice/wait (all types; wakes wait)
    announced_loud: int = 0  # events that count toward the unread notice
    announced_quiet: int = 0
    wait_hints: int = 0  # wait-held-job hints spent
    turns: int = 0
    new_tokens: int = 0
    unread_announced: int = 0  # unread count in the last inbox notice
    changed: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class _Scope:
    invocation_id: str
    tasks: set[asyncio.Task[Any]]
    request_id: str | None = None


class _InferencePool:
    """Inference permits ordered by depth then arrival; requests are not preempted."""

    def __init__(self, capacity: int) -> None:
        self.available = capacity
        self._tickets = itertools.count()
        self._waiters: list[tuple[int, int, asyncio.Future[None]]] = []

    async def acquire(self, depth: int) -> None:
        waiter = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiters, (depth, next(self._tickets), waiter))
        self._drain()
        try:
            await waiter
        except asyncio.CancelledError:
            if not waiter.cancelled():
                self.release()  # Admission was granted before cancellation arrived.
            else:
                self._drain()
            raise

    def release(self) -> None:
        self.available += 1
        self._drain()

    def _drain(self) -> None:
        while self._waiters and (self.available or self._waiters[0][2].cancelled()):
            _, _, waiter = heapq.heappop(self._waiters)
            if not waiter.cancelled():
                self.available -= 1
                waiter.set_result(None)


class SessionTreeSupervisor:
    """Own child engines, recursion limits, and the kernel broker endpoint."""

    def __init__(
        self,
        *,
        root_session: Session,
        runtime_config: RuntimeConfig,
        cwd: str,
        mcp_servers: dict[str, MCPServer] | None = None,
        engine_factory: Callable[..., RLMEngine] | None = None,
        root_invocation_id: str | None = None,
        semantic_edges: SemanticEdgeTracker | None = None,
    ) -> None:
        self._engine_factory = engine_factory
        self._server: asyncio.AbstractServer | None = None
        self._broker_dir: Path | None = None
        self._socket_path: str | None = None
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()
        self._total_calls = 0
        # live tree totals, pushed by every engine per model call: work-loop turns,
        # and NEW tokens (completion + uncached prompt)
        self._total_turns = 0
        self._total_tokens = 0
        self._tasks: set[asyncio.Task[Any]] = set()
        self._child_tasks: set[asyncio.Task[None]] = set()
        self._connection_tasks: set[asyncio.Task[None]] = set()
        self._connection_writers: set[asyncio.StreamWriter] = set()
        self._scopes: dict[str, _Scope] = {}
        self._mcp_registry = MCPRegistry(mcp_servers, cwd) if mcp_servers else None
        self._mcp_capabilities: set[str] = set()
        self._brokered_skills: dict[
            str,
            tuple[
                MCPToolDescriptor,
                Callable[[dict[str, Any]], Awaitable[str]],
            ],
        ] = {}
        self._subscriptions = Subscriptions(
            self._publish_subscription, self._record_subscription
        )
        self._shell_jobs = ShellJobs(self._publish_job, self._publish_job_output)
        # Services outlive this supervisor, so their records live outside the session directory.
        self._services = ServiceManager(
            Path(os.environ.get("RLM_SERVICES_DIR", "/tmp/rlm-services"))
        )
        self._host: RemoteHost | None = None
        self._root_config = runtime_config
        if "search" in runtime_config.skills:
            capability = secrets.token_urlsafe(24)
            descriptor = MCPToolDescriptor(
                capability=capability,
                name="search",
                description=(
                    "Run a web search and return formatted title, URL, "
                    "and snippet results."
                ),
                input_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "num_results": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            )
            self._brokered_skills[capability] = (descriptor, self._call_search)

        root_id = root_invocation_id or uuid.uuid4().hex
        root = _Invocation(
            id=root_id,
            parent_id=None,
            capability=secrets.token_urlsafe(32),
            session=root_session,
            runtime_config=runtime_config,
            cwd=cwd,
            mcp_servers=dict(mcp_servers or {}),
            status="running",
            persistent=True,
        )
        self.root_id = root_id
        self.semantic_edges = semantic_edges or SemanticEdgeTracker()
        self.semantic_edges.register_session(
            root_id,
            parent_session_id=None,
        )
        self._invocations = {root_id: root}
        self._parents = {root_id: None}
        self._tool_stats: dict[str, ProgrammaticToolCallStats] = {}
        self._capabilities = {root.capability: root_id}
        self._inference = _InferencePool(runtime_config.policy.max_concurrent_subagents)

    @asynccontextmanager
    async def inference_slot(self, invocation_id: str) -> AsyncIterator[None]:
        agent = self._invocations[invocation_id]
        await self._inference.acquire(agent.runtime_config.invocation.depth)
        try:
            yield
        finally:
            self._inference.release()

    @property
    def total_calls(self) -> int:
        return self._total_calls

    @property
    def total_turns(self) -> int:
        """Live tree-total work-loop turns (every engine's model calls)."""
        return self._total_turns

    @property
    def total_tokens(self) -> int:
        """Live tree-total NEW tokens (completion + uncached prompt, every engine)."""
        return self._total_tokens

    def record_call(self, tokens: int, agent_id: str | None = None) -> None:
        """Count one work-loop model call: a tree turn plus its new tokens, and with the
        calling agent's id its own counters as well."""
        self._total_turns += 1
        self._total_tokens += tokens
        agent = self._invocations.get(agent_id) if agent_id else None
        if agent is None:
            return
        agent.turns += 1
        agent.new_tokens += tokens

    def record_usage(self, tokens: int) -> None:
        """Add new tokens without a turn (compaction/checkpoint calls)."""
        self._total_tokens += tokens

    @property
    def active_calls(self) -> int:
        return len(self._child_tasks)

    async def start(self) -> None:
        if self._server is not None:
            return
        if self._closed:
            raise RuntimeError("session supervisor is closed")
        if self._mcp_registry is not None:
            await self._mcp_registry.discover()
        self._broker_dir = Path(tempfile.mkdtemp(prefix="rlm-brk-"))
        os.chmod(self._broker_dir, 0o700)
        self._socket_path = str(self._broker_dir / "b.sock")
        self._server = await asyncio.start_unix_server(
            self._accept_connection, path=self._socket_path
        )
        os.chmod(self._socket_path, 0o600)

    def write_brokered_skill_modules(
        self, dest_dir: Path, reserved_names: Iterable[str] = ()
    ) -> list[str]:
        descriptors = [
            entry[0]
            for capability, entry in self._brokered_skills.items()
            if capability not in self._mcp_capabilities
        ]
        return write_skill_modules(descriptors, dest_dir, reserved_names)

    def mcp_server_summaries(self) -> list[dict[str, Any]]:
        return self._mcp_registry.servers() if self._mcp_registry else []

    async def _call_search(self, arguments: dict[str, Any]) -> str:
        return await run_search(
            self._root_config.search_api_key,
            network_block=self._root_config.network_block,
            provider=self._root_config.search_provider,
            **arguments,
        )

    def programmatic_tool_call_stats(
        self, invocation_id: str
    ) -> tuple[ProgrammaticToolCallStats, ProgrammaticToolCallStats]:
        direct = ProgrammaticToolCallStats().merge(
            self._tool_stats.get(invocation_id, ProgrammaticToolCallStats())
        )
        descendants = ProgrammaticToolCallStats()
        for candidate_id, stats in self._tool_stats.items():
            parent_id = self._parents.get(candidate_id)
            while parent_id is not None:
                if parent_id == invocation_id:
                    descendants = descendants.merge(stats)
                    break
                parent_id = self._parents.get(parent_id)
        return direct, descendants

    def _accept_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        if self._closed or self._close_task is not None:
            writer.close()
            return
        if len(self._connection_tasks) >= MAX_BROKER_CONNECTIONS:
            writer.close()
            return
        self._connection_writers.add(writer)
        task = asyncio.create_task(self._handle_connection(reader, writer))
        self._connection_tasks.add(task)
        task.add_done_callback(self._connection_tasks.discard)

    def endpoint_for(self, invocation_id: str) -> BrokerEndpoint:
        if self._socket_path is None:
            raise RuntimeError("session supervisor has not started")
        invocation = self._invocations[invocation_id]
        return BrokerEndpoint(self._socket_path, invocation.capability)

    async def open_scope(
        self, invocation_id: str, request_id: str | None = None
    ) -> str:
        async with self._lock:
            if self._closed or invocation_id not in self._capabilities.values():
                raise RuntimeError("recursive invocation is no longer active")
            scope_id = secrets.token_urlsafe(24)
            self._scopes[scope_id] = _Scope(invocation_id, set(), request_id)
            return scope_id

    async def close_scope(self, scope_id: str) -> None:
        async with self._lock:
            scope = self._scopes.pop(scope_id, None)
            tasks = list(scope.tasks) if scope else []
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _caller(self, capability: str, scope_id: str) -> _Invocation:
        parent_id = self._capabilities.get(capability)
        scope = self._scopes.get(scope_id)
        if (
            self._closed
            or parent_id is None
            or scope is None
            or scope.invocation_id != parent_id
        ):
            raise PermissionError("invalid agent capability or inactive cell")
        return self._invocations[parent_id]

    def _child(self, parent: _Invocation, name_or_id: str) -> _Invocation:
        children = [
            agent
            for agent in self._invocations.values()
            if agent.parent_id == parent.id
        ]
        for agent in children:
            if agent.id == name_or_id:
                return agent
        for agent in children:
            if agent.name == name_or_id:
                return agent
        raise PermissionError("agent is not a direct child of the caller")

    def agent_context(self, invocation_id: str) -> dict[str, Any]:
        """Runtime identity for this agent's prompt, without broker credentials."""
        agent = self._invocations[invocation_id]
        return {
            "id": agent.id,
            "parent_id": agent.parent_id,
            "name": agent.name,
            "persistent": agent.persistent,
        }

    def _info(self, agent: _Invocation) -> dict[str, Any]:
        return {
            "id": agent.id,
            "parent_id": agent.parent_id,
            "name": agent.name,
            "task": agent.task,
            "status": agent.status,
            "persistent": agent.persistent,
            "created_at": agent.created_at,
            "elapsed_seconds": (agent.finished_at or time.monotonic())
            - agent.started_at,
            "session_dir": str(agent.session.dir),
            "error": agent.error,
            "turns": agent.turns,
            "cleanup_error": agent.cleanup_error,
        }

    def _spawn(
        self,
        parent: _Invocation,
        scope_id: str,
        task: str,
        name: str | None,
        persistent: bool,
    ) -> _Invocation:
        policy = parent.runtime_config.policy
        context = parent.runtime_config.invocation.child()
        if name is not None and any(
            agent.parent_id == parent.id and (agent.name == name or agent.id == name)
            for agent in self._invocations.values()
        ):
            raise ValueError("agent name is already reserved among these siblings")
        if context.depth > policy.max_depth:
            raise RuntimeError("depth limit reached")
        if (
            policy.max_subagent_calls is not None
            and self._total_calls >= policy.max_subagent_calls
        ):
            raise RuntimeError("subagent call limit reached")
        if (
            policy.max_total_turns is not None
            and self._total_turns >= policy.max_total_turns
        ):
            raise RuntimeError("turn budget reached")
        if (
            policy.max_total_tokens is not None
            and self._total_tokens >= policy.max_total_tokens
        ):
            raise RuntimeError("token budget reached")
        child = _Invocation(
            id=uuid.uuid4().hex,
            parent_id=parent.id,
            capability=secrets.token_urlsafe(32),
            session=Session(Session.child_dir(parent.session.dir)),
            runtime_config=parent.runtime_config.model_copy(
                update={"invocation": context}
            ),
            cwd=parent.cwd,
            mcp_servers=parent.mcp_servers,
            spawned_by_request_id=self._scopes[scope_id].request_id,
            name=name,
            task=task,
            persistent=persistent,
        )
        try:
            child.session.write_meta(**self._info(child))
            parent.session.log_sub_spawn(
                child.session.dir.name, "rlm.agent.spawn", prompt=task
            )
        except BaseException:
            child.session.close()
            raise
        self._total_calls += 1
        self._invocations[child.id] = child
        self._parents[child.id] = parent.id
        self._capabilities[child.capability] = child.id
        self.semantic_edges.register_session(
            child.id,
            parent_session_id=parent.id,
            spawned_by_request_id=child.spawned_by_request_id,
        )
        child.runner = asyncio.create_task(self._run_child(child))
        self._tasks.add(child.runner)
        self._child_tasks.add(child.runner)
        child.runner.add_done_callback(self._tasks.discard)
        child.runner.add_done_callback(self._child_tasks.discard)
        return child

    def _record_event(self, agent: _Invocation, record: dict) -> None:
        try:
            with (agent.session.dir / "inbox.jsonl").open(
                "a", encoding="utf-8"
            ) as stream:
                stream.write(json.dumps(record) + "\n")
        except OSError as exc:
            agent.inbox_error = f"Inbox persistence failed: {exc}. Events remain available in memory only."

    def _event(
        self, sender: _Invocation, kind: str, content: Any, request_id: str | None
    ) -> dict:
        if len(json.dumps(content).encode("utf-8")) > MAX_MESSAGE_BYTES:
            raise ValueError("message exceeds 65536 bytes")
        return {
            "id": uuid.uuid4().hex,
            "type": kind,
            "sender_id": sender.id,
            "created_at": time.time(),
            "content": content,
            "source_request_id": request_id,
            "read": False,
        }

    def _budget_exhausted(self, agent: _Invocation) -> bool:
        policy = agent.runtime_config.policy
        return (
            policy.max_total_turns is not None
            and self._total_turns >= policy.max_total_turns
        ) or (
            policy.max_total_tokens is not None
            and self._total_tokens >= policy.max_total_tokens
        )

    def _wake_agent(self, agent: _Invocation) -> None:
        agent.changed.set()
        if agent.parent_id is None or agent.status != "idle":
            return
        if self._budget_exhausted(agent):
            self._fail_instructions(agent, "tree_budget_exhausted")
            return
        agent.done.clear()
        agent.status = "starting"
        agent.runner = asyncio.create_task(self._run_child(agent))
        self._tasks.add(agent.runner)
        self._child_tasks.add(agent.runner)
        agent.runner.add_done_callback(self._tasks.discard)
        agent.runner.add_done_callback(self._child_tasks.discard)

    def _publish(self, target: _Invocation, event: dict) -> str:
        if event["type"] == "agent.message" and len(target.inbox) >= MAX_INBOX_EVENTS:
            raise RuntimeError("inbox event limit reached")
        self._record_event(target, event)
        target.inbox.append(event)
        self._wake_agent(target)
        return event["id"]

    def _fail_instructions(self, agent: _Invocation, reason: str) -> None:
        pending, agent.instructions = agent.instructions, []
        parent = self._invocations.get(agent.parent_id)
        for instruction in pending:
            self._record_event(
                agent,
                {
                    "type": "instruction_failed",
                    "event_id": instruction["id"],
                    "reason": reason,
                },
            )
            if parent is not None and parent.capability in self._capabilities:
                self._publish(
                    parent,
                    self._event(
                        agent,
                        "agent.delivery_failed",
                        {
                            "agent_id": agent.id,
                            "message_id": instruction["id"],
                            "reason": reason,
                        },
                        None,
                    ),
                )

    def take_instructions(
        self, invocation_id: str, *, include_queue: bool = False
    ) -> list[dict]:
        agent = self._invocations[invocation_id]
        if self._budget_exhausted(agent):
            return []
        selected = [
            event
            for event in agent.instructions
            if include_queue or event["type"] == "steer"
        ]
        if selected:
            self._record_event(
                agent,
                {
                    "type": "instructions_delivered",
                    "event_ids": [e["id"] for e in selected],
                },
            )
            agent.instructions = [
                event for event in agent.instructions if event not in selected
            ]
            for event in selected:
                self.semantic_edges.deliver_message(
                    agent.id,
                    event["source_request_id"],
                    edge_type="agent_message",
                )
        return selected

    def _note_env_prefixes(self, agent: _Invocation, command: str) -> None:
        """Suggest setenv() after repeated assignments to the same variable."""
        for name, value in _leading_env_assignments(command):
            count = agent.env_prefixes.get(name, 0) + 1
            agent.env_prefixes[name] = count
            if count == ENV_PREFIX_HINT_AFTER and name not in agent.env_prefix_hinted:
                agent.env_prefix_hinted.add(name)
                self._hint(
                    agent,
                    "env-prefix",
                    f"`{name}=...` has prefixed {count} commands so far; "
                    f"`await rlm.shell.setenv({name}={value!r})` applies it to every "
                    "later run(), and `env={...}` to one call.",
                )

    def _note_wait_with_held_jobs(self, agent: _Invocation) -> None:
        """Suggest result() when native wait is called with outstanding jobs."""
        if (
            agent.wait_hints >= MAX_WAIT_HELD_JOB_HINTS
            or "wait-held-job" in agent.muted_hints
        ):
            return
        held = [
            job
            for job in self._shell_jobs.jobs.values()
            if job.info.owner_id == agent.id and job.finished is None and job.notify
        ]
        if not held:
            return
        agent.wait_hints += 1
        job = held[0]
        self._hint(
            agent,
            "wait-held-job",
            f"You called wait while holding running job {job.info.id}: "
            f"`res = {self._collect_expr(job)}` waits for it directly (up to 300 s per "
            "call) and returns its output. Native wait is for events from agents or "
            "watches, not for jobs you hold.",
        )

    def hint(self, invocation_id: str, tag: str, text: str) -> None:
        """Queue a tagged hint for an agent from outside the supervisor (engine-side observations)."""
        agent = self._invocations.get(invocation_id)
        if agent is not None:
            self._hint(agent, tag, text)

    def _hint(self, agent: _Invocation, tag: str, text: str) -> None:
        """Queue optional coaching for the agent's next turn."""
        if self._root_config.policy.training_mode or tag in agent.muted_hints:
            return
        agent.notes.append(
            (tag, f'{text} (Mute this hint with await rlm.hints.mute("{tag}").)')
        )

    def inbox_notice(self, invocation_id: str) -> dict | None:
        """Pending runtime notices for the agent's next turn as a structured record:
        {"text", "hints": [tags], "unread": int | None, "error": bool}. Clears them."""
        agent = self._invocations[invocation_id]
        # Quiet completions have a separate wait cursor and no unread-count notice.
        loud = [event for event in agent.inbox if event["type"] != "shell.completed"]
        new_events = len(loud) > agent.announced_loud
        agent.announced_loud = len(loud)
        agent.announced = len(agent.inbox)
        count = sum(not event["read"] for event in loud)
        notices: list[str] = []
        hints: list[str] = []
        # A job handed back while running reports its end here, so no turn is spent
        # collecting it. These come last, each closed by a marker, so no other notice
        # reads as part of a job's output.
        job_notices: list[str] = []
        for event in agent.inbox:
            if event["type"] != "shell.completed" or event["read"]:
                continue
            job = event["content"]
            tail = job["text"][-COMPLETED_NOTICE_CHARS:]
            job_notices.append(
                f"Job {job['job_id']} finished ({job['status']}, exit code "
                f"{job['exit_code']}); `{self._collect_expr_id(job['job_id'])}` "
                f"returns its full output. Output tail:\n{tail}\n"
                f"[end of job {job['job_id']} output]"
            )
            self._record_event(agent, {"type": "read", "event_id": event["id"]})
            event["read"] = True
        if agent.notes:
            for tag, text in agent.notes:
                if tag not in agent.muted_hints:
                    notices.append(text)
                    hints.append(tag)
            agent.notes.clear()
        error = bool(agent.inbox_error)
        if agent.inbox_error:
            notices.append(agent.inbox_error)
        # Announce unread counts only on changes or new arrivals.
        unread = None
        if count and (new_events or count != agent.unread_announced):
            unread = count
            notices.append(
                f"Inbox: {count} unread events. Use rlm.inbox.list() and rlm.inbox.read(event_id) to inspect them."
            )
        agent.unread_announced = count
        if not notices and not job_notices:
            return None
        return {
            "text": "\n".join(filter(None, [" ".join(notices), *job_notices])),
            "hints": hints,
            "unread": unread,
            "error": error,
        }

    def inbox_notification(self, invocation_id: str) -> str | None:
        """The notices as one line (see inbox_notice for the structured form)."""
        notice = self.inbox_notice(invocation_id)
        return "Supervisor: " + notice["text"] if notice else None

    async def wait_for_events(self, invocation_id: str, timeout: float) -> str:
        agent = self._invocations[invocation_id]
        self._note_wait_with_held_jobs(agent)

        def ready():
            return (
                len(agent.inbox) > agent.announced
                or any(
                    not event["read"] and event["type"] == "shell.completed"
                    for event in agent.inbox[agent.announced_quiet :]
                )
                or bool(agent.instructions)
            )

        agent.changed.clear()
        agent.status = "waiting"
        try:
            if not ready() and timeout > 0:
                await asyncio.wait_for(agent.changed.wait(), timeout=timeout)
            available = ready()
            agent.announced_quiet = len(agent.inbox)
            return (
                "New supervisor events or instructions are available."
                if available
                else "Wait timed out."
            )
        except asyncio.TimeoutError:
            return "Wait timed out."
        finally:
            agent.status = "running"

    def _record_subscription(self, sub: Subscription) -> None:
        self._record_event(
            self._invocations[sub.info.owner_id],
            {"type": "subscription", "subscription": asdict(sub.info)},
        )

    def _publish_subscription(
        self, sub: Subscription, kind: str, content: dict
    ) -> None:
        owner = self._invocations[sub.info.owner_id]
        if self._closed or owner.capability not in self._capabilities:
            return
        if kind != "watch.failed" and len(owner.inbox) >= MAX_INBOX_EVENTS:
            raise RuntimeError("inbox event limit reached; subscription stopped")
        event = self._event(owner, kind, {"target": sub.info.target, **content}, None)
        event["subscription_id"] = sub.info.id
        self._publish(owner, event)

    def agent_step(self, agent_id: str, start: int) -> None:
        """A child's assistant/tool step is fully logged: publish watch.agent activity and
        check the progress thresholds a parent subscribed to
        (watch.agent(every_turns=/every_tokens=)), so the event's slice includes the step."""
        agent = self._invocations[agent_id]
        end = agent.session.message_count
        self._subscriptions.activity("agent", agent_id, start, end)
        self._subscriptions.progress(
            agent.id,
            agent.turns,
            agent.new_tokens,
            end,
            {"name": agent.name, "status": agent.status},
        )

    def _publish_job_output(self, job: JobRecord, start: int) -> None:
        self._subscriptions.activity("job", job.info.id, start, job.info.output_bytes)

    async def _watch_operation(self, parent: _Invocation, request: dict) -> Any:
        op = request["op"]
        if op == "watch.agent":
            child = self._child(parent, request["agent_id"])
            thresholds = {
                key: request[key]
                for key in ("every_turns", "every_tokens")
                if request.get(key) is not None
            }
            sub = self._subscriptions.register(
                parent.id,
                "progress" if thresholds else "agent",
                child.id,
                cursor=child.session.message_count,
                completed=child.status in {"completed", "failed", "cancelled"},
                thresholds=thresholds or None,
            )
        elif op == "watch.job":
            job = self._shell_jobs.get(parent.id, request["job_id"])
            sub = self._subscriptions.register(
                parent.id,
                "job",
                job.info.id,
                cursor=job.info.output_bytes,
                completed=job.finished is not None,
            )
        elif op == "watch.path":
            sub = await self._subscriptions.path(
                parent.id, Path(parent.cwd) / request["path"], request["recursive"]
            )
        elif op == "watch.list":
            return [
                asdict(sub.info)
                for sub in self._subscriptions.items.values()
                if sub.info.owner_id == parent.id
            ]
        else:
            sub = self._subscriptions.get(parent.id, request["subscription_id"])
            if op == "watch.cancel":
                return await self._subscriptions.cancel(sub)
        return asdict(sub.info)

    def _publish_job(self, job: JobRecord) -> None:
        self._subscriptions.finish("job", job.info.id)
        owner = self._invocations[job.info.owner_id]
        if self._closed or owner.capability not in self._capabilities or not job.notify:
            return
        self._publish(
            owner,
            self._event(
                owner,
                "shell.completed",
                {
                    "job_id": job.info.id,
                    "status": job.info.status,
                    "exit_code": job.info.exit_code,
                    "output_complete": job.info.output_complete,
                    "output_truncated": job.info.output_truncated,
                    "error": job.info.error,
                    # Include a bounded output tail for inspecting the completion.
                    "text": self._shell_jobs.read(
                        job,
                        max(0, job.info.output_bytes - COMPLETED_TAIL_BYTES),
                        COMPLETED_TAIL_BYTES,
                    )["text"],
                },
                job.source_request_id,
            ),
        )

    @staticmethod
    def _collect_expr(job: JobRecord) -> str:
        """The exact expression that collects a job by id; markers and hints quote it
        verbatim rather than naming a variable the caller may not have."""
        return SessionTreeSupervisor._collect_expr_id(job.info.id)

    @staticmethod
    def _collect_expr_id(job_id: str) -> str:
        return f'await (await rlm.shell.get("{job_id}")).result()'

    def _finished_payload(self, job: JobRecord) -> dict:
        output = self._shell_jobs.run_text(job)
        return {
            "id": job.info.id,
            "text": output["text"],
            "exit_code": job.info.exit_code,
            "truncated": output["truncated"],
            "error": job.info.error,
            "timed_out": job.info.status == "timed_out",
            "running": False,
        }

    def _running_payload(
        self, job: JobRecord, marker: str, *, partial: bool = True
    ) -> dict:
        output = (
            self._shell_jobs.read(job, 0, RUN_TEXT_BYTES)
            if marker and partial
            else {"text": "", "truncated": False}
        )
        return {
            "id": job.info.id,
            "text": marker + output["text"],
            "exit_code": None,
            "truncated": output["truncated"]
            or (bool(marker and partial) and job.info.output_bytes > RUN_TEXT_BYTES),
            "error": None,
            "timed_out": False,
            "running": True,
        }

    async def _shell_operation(self, parent: _Invocation, request: dict) -> Any:
        op = request["op"]
        if op == "shell.setenv":
            variables = request.get("variables") or {}
            if any(
                not k or "=" in k or "\0" in k or "\0" in v
                for k, v in variables.items()
            ):
                raise ValueError(
                    "environment variable names must be non-empty without '='"
                )
            parent.shell_env.update(variables)
            return dict(parent.shell_env)
        if op == "shell.getenv":
            return dict(parent.shell_env)
        if op == "shell.run":
            command = request["command"]
            if not command.strip():
                raise ValueError("empty command")
            blocked = find_blocked_command(
                command, allow_git=parent.runtime_config.policy.allow_git
            )
            if blocked:
                raise PermissionError(refusal(blocked))
            self._note_env_prefixes(parent, command)
            cwd = Path(parent.cwd) / (request["cwd"] or ".")
            yield_after = request.get("yield_after")
            block = (
                RUN_DETACH_SECONDS
                if yield_after is None
                else min(float(yield_after), RUN_BLOCK_MAX_SECONDS)
            )
            job_options = dict(
                owner_id=parent.id,
                command=command,
                directory=parent.session.dir,
                source_request_id=self._scopes[request["scope_id"]].request_id,
                # yield_after= bounds how long run() blocks; timeout= is the kill deadline.
                timeout=request.get("timeout"),
                # A result handed back synchronously needs no inbox event on top; a job
                # handed back while still running posts shell.completed when it ends.
                notify=block == 0,
            )
            if isinstance(self._shell_jobs, RemoteShellJobs):
                # The workspace resolves the directory and environment it runs in.
                info = await self._shell_jobs.start_remote(
                    cwd=str(cwd), env=self._env_layers(parent, request), **job_options
                )
            else:
                info = self._shell_jobs.start(
                    cwd=str(cwd.resolve()),
                    env=self._command_env(parent, request),
                    **job_options,
                )
            job = self._shell_jobs.get(parent.id, info["id"])
            if block == 0:
                return self._running_payload(
                    job,
                    f"[started: job {job.info.id}; `res = {self._collect_expr(job)}` "
                    "(or .result() on this object) returns the output when it finishes]\n",
                    partial=False,
                )
            try:
                await asyncio.wait_for(asyncio.shield(job.task), block)
            except asyncio.TimeoutError:
                job.notify = True
                if (
                    yield_after is None
                    and parent.long_run_notes < MAX_LONG_RUN_NOTES
                    and "run-detach" not in parent.muted_hints
                ):
                    parent.long_run_notes += 1  # muted detaches do not spend the budget
                    self._hint(
                        parent,
                        "run-detach",
                        f"rlm.shell.run() returned after the default {RUN_DETACH_SECONDS:g} s "
                        "wait with the command still running (.running is True on the "
                        f"object it returned). Collect it with `res = {self._collect_expr(job)}` "
                        "(or .result() on that object; it waits up to 300 s per call, so no "
                        "native wait is needed). Pass yield_after=300 to wait longer up front, "
                        "or yield_after=0 to return at once for commands you expect to take long.",
                    )
                return self._running_payload(
                    job,
                    f"[yielded after {block:g} s: job {job.info.id} is still running; "
                    f"`res = {self._collect_expr(job)}` waits for it (up to 300 s per call; "
                    ".result() on this object does the same); .cancel() on it stops it]\n",
                )
            except Exception:
                if job.finished is None:
                    raise
            return self._finished_payload(job)
        if op == "shell.result":
            job = self._shell_jobs.get(parent.id, request["job_id"])
            yield_after = request.get("yield_after")
            block = (
                RUN_BLOCK_MAX_SECONDS
                if yield_after is None
                else min(float(yield_after), RUN_BLOCK_MAX_SECONDS)
            )
            if not job.task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(job.task), block)
                except asyncio.TimeoutError:
                    job.notify = True
                    marker = (
                        f"[yielded after {block:g} s: job {job.info.id} is still running; "
                        f"`{self._collect_expr(job)}` waits again; .cancel() on it stops it]\n"
                        if block
                        else ""
                    )
                    return self._running_payload(job, marker)
                except Exception:
                    if job.finished is None:
                        raise
            # Collected through the handle: its completion event needs no separate read.
            for event in parent.inbox:
                if (
                    event["type"] == "shell.completed"
                    and not event["read"]
                    and event["content"].get("job_id") == job.info.id
                ):
                    self._record_event(
                        parent, {"type": "read", "event_id": event["id"]}
                    )
                    event["read"] = True
            return self._finished_payload(job)
        if op == "shell.list":
            return [
                job.snapshot()
                for job in self._shell_jobs.jobs.values()
                if job.info.owner_id == parent.id
            ]
        job = self._shell_jobs.get(parent.id, request["job_id"])
        if op == "shell.read":
            return self._shell_jobs.read(job, request["cursor"], request["max_bytes"])
        if op == "shell.cancel":
            return await self._shell_jobs.cancel(job)
        return job.snapshot()

    @staticmethod
    def _env_layers(parent: _Invocation, request: dict) -> dict:
        return {
            "kernel_env": dict(parent.runtime_config.kernel_env),
            "shell_env": dict(parent.shell_env),
            "env": dict(request.get("env") or {}),
        }

    def _command_env(self, parent: _Invocation, request: dict) -> dict[str, str]:
        layers = self._env_layers(parent, request)
        return {
            **build_kernel_env(layers["kernel_env"]),
            **layers["shell_env"],
            **layers["env"],
        }

    async def _services_operation(self, parent: _Invocation, request: dict) -> Any:
        op = request["op"]
        if op == "services.start":
            command = request["command"]
            if not command.strip():
                raise ValueError("empty command")
            blocked = find_blocked_command(
                command, allow_git=parent.runtime_config.policy.allow_git
            )
            if blocked:
                raise PermissionError(refusal(blocked))
            cwd = Path(parent.cwd) / (request["cwd"] or ".")
            if self._host is not None:
                return await self._host.call(
                    op,
                    {
                        "name": request["name"],
                        "command": command,
                        "cwd": str(cwd),
                        "env": self._env_layers(parent, request),
                        "owner_id": parent.id,
                    },
                )
            return self._services.start(
                name=request["name"],
                command=command,
                cwd=str(cwd.resolve()),
                env=self._command_env(parent, request),
                owner_id=parent.id,
            )
        if self._host is not None and op in (
            "services.list",
            "services.get",
            "services.tail",
            "services.stop",
        ):
            return await self._host.call(
                op,
                {
                    key: request[key]
                    for key in ("name", "lines", "grace")
                    if key in request
                },
            )
        if op == "services.list":
            return self._services.list()
        if op == "services.get":
            return self._services.get(request["name"])
        if op == "services.tail":
            return self._services.tail(request["name"], request["lines"])
        if op == "services.stop":
            return await self._services.stop(request["name"], request["grace"])
        raise ValueError(f"unknown services operation {op!r}")

    async def _agent_operation(self, request: dict) -> Any:
        parent = self._caller(request["capability"], request["scope_id"])
        op = request["op"]
        if op.startswith("tools."):
            if self._mcp_registry is None:
                if op == "tools.servers":
                    return []
                if op == "tools.search":
                    if request.get("cursor") is not None:
                        raise ValueError("invalid MCP search cursor")
                    return {"matches": [], "next_cursor": None}
                raise ValueError("no MCP tools are configured")
            if op == "tools.servers":
                return self._mcp_registry.servers()
            if op == "tools.get":
                descriptor = self._mcp_registry.get(request["name"])
                if descriptor.capability not in self._mcp_capabilities:
                    self._brokered_skills[descriptor.capability] = (
                        descriptor,
                        partial(self._mcp_registry.call, descriptor.capability),
                    )
                    self._mcp_capabilities.add(descriptor.capability)
                return descriptor.to_dict()
            return self._mcp_registry.search(
                request["query"],
                request["limit"],
                request["server"],
                request.get("cursor"),
            )
        if op.startswith("watch."):
            return await self._watch_operation(parent, request)
        if op.startswith("shell."):
            return await self._shell_operation(parent, request)
        if op.startswith("services."):
            return await self._services_operation(parent, request)
        if op.startswith("hints."):
            tags = set(request.get("tags") or [])
            if op == "hints.mute":
                parent.muted_hints |= tags
            elif op == "hints.unmute":
                parent.muted_hints -= tags
            return {"muted": sorted(parent.muted_hints)}
        if op == "inbox.list":
            return [
                {
                    key: event[key]
                    for key in ("id", "type", "sender_id", "created_at", "read")
                }
                for event in parent.inbox
                if not request["unread_only"] or not event["read"]
            ]
        if op == "inbox.read":
            event = next(
                (e for e in parent.inbox if e["id"] == request["event_id"]), None
            )
            if event is None:
                raise ValueError("unknown inbox event")
            if not event["read"]:
                self._record_event(parent, {"type": "read", "event_id": event["id"]})
                event["read"] = True
                self.semantic_edges.deliver_message(
                    parent.id,
                    event["source_request_id"]
                    if event["type"].startswith("agent.")
                    else None,
                    edge_type="agent_message",
                )
            return dict(event)
        if op == "agent.report":
            if parent.parent_id is None:
                raise PermissionError("root agent has no parent")
            target = self._invocations[parent.parent_id]
            if target.capability not in self._capabilities:
                raise RuntimeError("parent is no longer active")
            return self._publish(
                target,
                self._event(
                    parent,
                    "agent.message",
                    {
                        "agent_id": parent.id,
                        "name": parent.name,
                        "text": request["message"],
                    },
                    self._scopes[request["scope_id"]].request_id,
                ),
            )
        if op == "agent.spawn":
            return self._info(
                self._spawn(
                    parent,
                    request["scope_id"],
                    request["task"],
                    request["name"],
                    request["persistent"],
                )
            )
        if op == "agent.list":
            agents = []
            for agent in self._invocations.values():
                ancestor = agent.parent_id
                while ancestor is not None:
                    if ancestor == parent.id:
                        agents.append(self._info(agent))
                        break
                    if not request["recursive"]:
                        break
                    ancestor = self._parents[ancestor]
            return agents
        child = self._child(parent, request.get("name_or_id", request.get("agent_id")))
        if op == "agent.history":
            from rlm.history import read_page

            records, offset = read_page(
                child.session.dir / "messages.jsonl", request["offset"]
            )
            return {"records": records, "next": offset}
        if op in {"agent.send", "agent.steer"}:
            if child.status in {"completed", "failed", "cancelled"}:
                raise RuntimeError("agent is no longer active")
            if self._budget_exhausted(child):
                raise RuntimeError("cannot send instruction: tree budget exhausted")
            if len(child.instructions) >= MAX_INBOX_EVENTS:
                raise RuntimeError("instruction queue limit reached")
            event = self._event(
                parent,
                "steer" if op == "agent.steer" else "queue",
                request["message"],
                self._scopes[request["scope_id"]].request_id,
            )
            self._record_event(child, event)
            child.instructions.append(event)
            self._wake_agent(child)
            return event["id"]
        if op == "agent.wait":
            if not child.done.is_set() and request["timeout"] > 0:
                try:
                    await asyncio.wait_for(
                        child.done.wait(), timeout=request["timeout"]
                    )
                except asyncio.TimeoutError:
                    pass
        elif op == "agent.cancel":
            await self._terminate(child)
            if child.status == "cancelled":
                self.semantic_edges.record_subagent_cancel(
                    self._scopes[request["scope_id"]].request_id, child.id
                )
        elif op == "agent.result":
            yield_after = min(request["yield_after"], RUN_BLOCK_MAX_SECONDS)
            if not child.done.is_set() and yield_after > 0:
                try:
                    await asyncio.wait_for(child.done.wait(), timeout=yield_after)
                except asyncio.TimeoutError:
                    pass
            if child.status == "failed":
                self.semantic_edges.finish_subagent(
                    child.id, edge_type="subagent_failed"
                )
                raise RuntimeError(child.error or "agent failed")
            if child.status == "cancelled":
                self.semantic_edges.record_subagent_cancel(
                    self._scopes[request["scope_id"]].request_id, child.id
                )
                raise RuntimeError(child.error or "agent cancelled")
            if child.result is not None:
                self.semantic_edges.finish_subagent(
                    child.id, request_id=child.result_request_id
                )
            return agent_result_to_payload(
                AgentResult(
                    status=child.status,
                    answer=None if child.result is None else child.result.answer,
                    session_dir=child.session.dir,
                    usage=TokenUsage() if child.result is None else child.result.usage,
                    turns=child.turns,
                )
            )
        return self._info(child)

    async def _start_skill_call(
        self,
        capability: str,
        scope_id: str,
        skill_capability: str,
        arguments: dict[str, Any],
    ) -> asyncio.Task[str | dict[str, Any]]:
        async with self._lock:
            invocation_id = self._capabilities.get(capability)
            scope = self._scopes.get(scope_id)
            if (
                invocation_id is None
                or scope is None
                or scope.invocation_id != invocation_id
            ):
                raise PermissionError("invalid broker capability")
            try:
                descriptor, handler = self._brokered_skills[skill_capability]
            except KeyError as exc:
                raise PermissionError("unknown brokered skill capability") from exc
            stats = self._tool_stats.setdefault(
                invocation_id, ProgrammaticToolCallStats()
            )
            stats.python_total += 1
            stats.by_tool_python[descriptor.name] = (
                stats.by_tool_python.get(descriptor.name, 0) + 1
            )
            task = asyncio.create_task(handler(arguments))
            self._tasks.add(task)
            scope.tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            task.add_done_callback(scope.tasks.discard)
            return task

    async def _run_child(self, child: _Invocation) -> None:
        try:
            child.status = "running"
            factory = self._engine_factory
            if factory is None:
                from rlm.engine import RLMEngine

                factory = RLMEngine
            if child.engine is None:
                child.engine = factory(
                    cwd=child.cwd,
                    session=child.session,
                    mcp_servers=child.mcp_servers,
                    runtime_config=child.runtime_config,
                    supervisor=self,
                    invocation_id=child.id,
                )
                child.result = await child.engine.prompt(child.task)
            else:
                instructions = self.take_instructions(child.id, include_queue=True)
                prompt = (
                    "\n\n".join(event["content"] for event in instructions)
                    if instructions
                    else "Supervisor: new inbox events are available."
                )
                child.result = await child.engine.prompt(
                    prompt,
                    message_type="parent_message"
                    if instructions
                    else "supervisor_notification",
                    event_ids=[e["id"] for e in instructions],
                )
            child.result_request_id = self.semantic_edges.last_request_id(child.id)
            child.status = "idle" if child.persistent else "completed"
            if child.status == "idle":
                child.session.write_meta(**self._info(child))
        except asyncio.CancelledError:
            child.status = "cancelled"
        except BaseException as exc:
            child.status = "failed"
            child.error = str(exc) or type(exc).__name__
            if not isinstance(exc, Exception):
                raise
        finally:
            try:
                if self._budget_exhausted(child):
                    self._fail_instructions(child, "tree_budget_exhausted")
                if child.status != "idle":
                    await self._release_agent(child)
            except Exception:
                pass  # Cleanup errors remain queryable and can be retried by cancel().
            finally:
                child.done.set()
                parent = self._invocations.get(child.parent_id)
                if parent is not None and parent.capability in self._capabilities:
                    self._publish(
                        parent,
                        self._event(
                            child,
                            "agent.completed",
                            {
                                "agent_id": child.id,
                                "name": child.name,
                                "status": child.status,
                                "answer": (
                                    child.result.answer[-COMPLETED_TAIL_BYTES:]
                                    if child.result is not None and child.result.answer
                                    else None
                                ),
                                "turns": (
                                    child.result.turns
                                    if child.result is not None
                                    else None
                                ),
                                "error": child.error,
                            },
                            self.semantic_edges.last_request_id(child.id),
                        ),
                    )
                if child.status == "idle" and (
                    child.instructions or len(child.inbox) > child.announced
                ):
                    self._wake_agent(child)

    async def _close_agent_subscriptions(self, agent_id: str) -> None:
        try:
            self._subscriptions.finish("agent", agent_id)
            self._subscriptions.finish("progress", agent_id)
        finally:
            await self._subscriptions.close(agent_id)

    async def _release_agent(self, child: _Invocation) -> None:
        self._fail_instructions(child, f"agent_{child.status}")
        self._capabilities.pop(child.capability, None)
        results = await asyncio.gather(
            self._close_agent_subscriptions(child.id),
            self._shell_jobs.close(child.id),
            *(
                self.close_scope(scope_id)
                for scope_id, scope in list(self._scopes.items())
                if scope.invocation_id == child.id
            ),
            *(
                self._terminate(descendant)
                for descendant in list(self._invocations.values())
                if descendant.parent_id == child.id
            ),
            return_exceptions=True,
        )
        errors = [result for result in results if isinstance(result, BaseException)]
        try:
            if child.engine is not None:
                await child.engine.aclose()
                child.engine = None
        except BaseException as exc:
            errors.append(exc)
        child.finished_at = child.finished_at or time.monotonic()
        child.cleanup_error = (
            "; ".join(str(e) or type(e).__name__ for e in errors) or None
        )
        try:
            if child.engine is None:
                child.session.close()
            child.session.write_meta(**self._info(child))
        except BaseException as exc:
            errors.append(exc)
            child.cleanup_error = "; ".join(str(e) or type(e).__name__ for e in errors)
        child.released = not errors
        if errors:
            raise errors[0]

    async def _terminate(self, child: _Invocation) -> None:
        if child.released:
            return
        if child.stop_task is None or child.stop_task.done():
            child.stop_task = asyncio.create_task(self._stop_agent(child))
            self._tasks.add(child.stop_task)
            child.stop_task.add_done_callback(self._tasks.discard)
        await asyncio.shield(child.stop_task)

    async def _stop_agent(self, child: _Invocation) -> None:
        if child.runner is not None and not child.runner.done():
            if child.status in {"starting", "running", "waiting"}:
                child.runner.cancel()
            await asyncio.gather(child.runner, return_exceptions=True)
        if not child.released:
            if child.status in {"starting", "running", "waiting", "idle"}:
                child.status = "cancelled"
            try:
                await self._release_agent(child)
            finally:
                child.done.set()

    async def _handle_connection(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        operation_task: asyncio.Task[Any] | None = None
        disconnect_task: asyncio.Task[bytes] | None = None
        try:
            try:
                request = await asyncio.wait_for(
                    read_frame(reader), timeout=BROKER_INITIAL_FRAME_TIMEOUT_SECONDS
                )
            except asyncio.TimeoutError:
                raise TimeoutError("broker request timed out") from None
            request = parse_request(request)
            if request["op"] == "skill.call":
                operation_task = await self._start_skill_call(
                    request["capability"],
                    request["scope_id"],
                    request["skill_capability"],
                    request["arguments"],
                )
            else:
                self._caller(request["capability"], request["scope_id"])
                operation_task = asyncio.create_task(self._agent_operation(request))
                scope = self._scopes[request["scope_id"]]
                scope.tasks.add(operation_task)
                operation_task.add_done_callback(scope.tasks.discard)
            disconnect_task = asyncio.create_task(reader.read(1))
            done, _ = await asyncio.wait(
                {operation_task, disconnect_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if disconnect_task in done and operation_task not in done:
                operation_task.cancel()
                await asyncio.gather(operation_task, return_exceptions=True)
                return
            result = await operation_task
            if isinstance(result, RLMResult):
                result = result_to_payload(result)
            await write_frame(writer, {"result": result})
        except Exception as exc:
            if not writer.is_closing():
                try:
                    await write_frame(writer, {"error": str(exc)})
                except (ConnectionError, OSError, asyncio.IncompleteReadError):
                    pass
        finally:
            if disconnect_task is not None:
                disconnect_task.cancel()
                await asyncio.gather(disconnect_task, return_exceptions=True)
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass
            self._connection_writers.discard(writer)

    def attach_host(self, call: Callable[[str, dict], Any]) -> None:
        """Run shell jobs, services and path watches in the execution workspace, through
        `call` on the root agent's worker, as split execution needs."""
        self._host = RemoteHost(call)
        self._shell_jobs = RemoteShellJobs(
            self._host, self._publish_job, self._publish_job_output
        )
        self._host.follow(self._shell_jobs)
        self._subscriptions.watch = self._host.watch

    async def aclose(self) -> None:
        if self._closed and self._close_task is None:
            return
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._aclose_impl())
        cancelled = False
        while True:
            try:
                await asyncio.shield(self._close_task)
                break
            except asyncio.CancelledError:
                if self._close_task.done():
                    raise
                cancelled = True
        if cancelled:
            raise asyncio.CancelledError

    async def _aclose_impl(self) -> None:
        self._closed = True
        if self._server is not None:
            self._server.close()
        results = await asyncio.gather(
            *(self.close_scope(scope_id) for scope_id in list(self._scopes)),
            return_exceptions=True,
        )
        results.extend(
            await asyncio.gather(
                *(
                    self._terminate(child)
                    for child in list(self._invocations.values())
                    if child.parent_id == self.root_id
                ),
                self._subscriptions.close(),
                self._shell_jobs.close(),
                return_exceptions=True,
            )
        )
        if self._host is not None:
            await self._host.close()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        connection_writers = list(self._connection_writers)
        for writer in connection_writers:
            writer.close()
        connection_tasks = list(self._connection_tasks)
        for task in connection_tasks:
            task.cancel()
        if connection_tasks:
            await asyncio.gather(*connection_tasks, return_exceptions=True)
        if connection_writers:
            await asyncio.gather(
                *(writer.wait_closed() for writer in connection_writers),
                return_exceptions=True,
            )
        if self._server is not None:
            await self._server.wait_closed()
            self._server = None
        self._capabilities.clear()
        self._invocations.clear()
        if self._broker_dir is not None and self._broker_dir.exists():
            shutil.rmtree(self._broker_dir)
        self._broker_dir = None
        self._socket_path = None
        for result in results:
            if isinstance(result, BaseException):
                raise result
