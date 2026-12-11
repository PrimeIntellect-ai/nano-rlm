"""The agent loop."""

from __future__ import annotations

import asyncio
import itertools
import io
import tokenize
import json
import re
import logging
import os
import time
import uuid
from copy import deepcopy
from pathlib import Path
from typing import Any

from openai import APIStatusError, AsyncOpenAI

from rlm.broker import BrokerEndpoint
from rlm.client import (
    call_with_retries,
    extract_usage,
    make_client,
    model_call_headers,
    stream_completion,
)
from rlm.provenance import agent_input, runtime_event
from rlm.compaction import (
    CHECKPOINT_PROMPT,
    CUT_REPLY_NOTE,
    TOOL_OUTPUT_MAX_BYTES,
    CompactionFailed,
    CompactionFormatViolation,
    REPL_NOTE,
    SUMMARY_FRAMING,
    compactable,
    default_threshold,
    discover_context_window,
    estimated_tokens,
    is_context_overflow,
    trim_summary_input,
    truncate_tool_output,
)
from rlm.config import RuntimeConfig
from rlm.semantic import SemanticEdgeTracker
from rlm.mcp import MCPServer, validate_mcp_servers
from rlm.prompt import build_system_prompt
from rlm.session import Session
from rlm.skills import enable_builtin_skills
from rlm.supervisor import SessionTreeSupervisor
from rlm.tools import (
    SKILLS_DIR,
    BuiltinTool,
    IPythonREPL,
    ToolContext,
    ToolOutcome,
    discover_skill_docs,
    discover_skills,
    get_active_builtin_tools,
    get_builtin_tool,
    get_installed_skills,
)
from rlm.types import (
    CompactionApplied,
    ProgrammaticToolCallStats,
    RLMMetrics,
    RLMResult,
    TokenUsage,
)

logger = logging.getLogger(__name__)


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"invalid JSON constant: {constant}")


def _parse_tool_call_args(raw: str) -> tuple[dict | None, dict | None]:
    """Parse a tool-call arguments blob. Returns (args, error_info).

    Accepts strict JSON objects only. Errors return (None, error_info), where
    error_info contains ``_parse_error`` and ``_raw`` for logging.
    """
    try:
        args = json.loads(raw, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as exc:
        return None, {
            "_parse_error": f"{exc.msg} at line {exc.lineno} column {exc.colno}",
            "_raw": raw,
        }
    except (TypeError, ValueError) as exc:
        return None, {"_parse_error": str(exc), "_raw": raw}
    if not isinstance(args, dict):
        return None, {
            "_parse_error": f"expected JSON object, got {type(args).__name__}",
            "_raw": raw,
        }
    return args, None


def _invalid_tool_call_feedback(name: str, error: dict, max_bytes: int) -> str:
    raw = error["_raw"]
    text = raw if isinstance(raw, str) else json.dumps(raw)
    preview = truncate_tool_output(text, max_bytes)
    source = "Original arguments"
    if preview != text:
        source += " (full text in messages.jsonl under tool_calls[].args._raw)"
    return (
        f"Error: invalid JSON arguments for tool '{name}': {error['_parse_error']}\n"
        "The call was skipped. The {} in the call history is a placeholder. "
        f"Retry with a complete JSON object.\n{source}:\n{preview}"
    )


def _new_tokens(response, usage: TokenUsage) -> int:
    """One call's contribution to the tree budget: completion + uncached prompt tokens.
    The cached context prefix re-billed on every call is not new work; a provider that
    reports no cache detail counts the full prompt (conservative)."""
    details = getattr(getattr(response, "usage", None), "prompt_tokens_details", None)
    cached = getattr(details, "cached_tokens", 0) or 0
    return max(usage.prompt_tokens - cached, 0) + usage.completion_tokens


def _last_assistant_text(messages: list[dict]) -> str:
    """The most recent non-empty assistant content, for a graceful capped stop."""
    for msg in reversed(messages):
        if msg.get("role") == "assistant" and msg.get("content"):
            return msg["content"]
    return ""


WAIT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "wait",
        "description": "Suspend inference until a new inbox event, parent instruction, or timeout. The IPython kernel remains free. This is a yield boundary for queued parent instructions. Unread events already announced do not wake this wait again.",
        "parameters": {
            "type": "object",
            "properties": {
                "timeout": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 300,
                    "description": "Maximum seconds to wait; default 300.",
                }
            },
            "additionalProperties": False,
        },
    },
}


KERNEL_RELEASED_NOTICE = (
    "Supervisor: You were retired while idle to free a slot for a new agent, and a "
    "message revived you. Your conversation is intact, but your IPython kernel is new: "
    "Python variables, imports and in-kernel tasks were lost, and your shell jobs, "
    "subscriptions and services were stopped. Recreate what you need."
)

MAX_EMPTY_REPLY_NUDGES = 2
EMPTY_REPLY_NUDGE = (
    "Your last reply was empty (no text and no tool call). Continue the task: call a "
    "tool, or state your final answer in plain text."
)

# Allow one continuation nudge for a plan-like reply without a tool call.
MAX_PLAN_REPLY_NUDGES = 1

# Per-prompt limit for string-delimiter hints.
MAX_QUOTE_NESTING_HINTS = 2
_QUOTE_NESTING_RE = re.compile(r"Cell In\[\d+\][\s\S]{0,400}?SyntaxError: ")
_TRIPLE_QUOTE_RE = re.compile(r"\"\"\"|'''")
# A plain-quoted string that runs past its line: a heredoc or multi-line command pasted into
# `run("...")`.
_PLAIN_MULTILINE_RE = re.compile(r"[\"'][^\"'\n]*\n")
QUOTE_NESTING_HINT = (
    "That SyntaxError comes from program text nested inside a Python string literal. Pick a "
    'delimiter the text does not contain: r"""...""" for source with \'\'\' or backslashes, '
    "r'''...''' for source with \"\"\", or \"\\n\".join([...]) for both; for existing files use "
    "the edit tool with short old_str/new_str hunks."
)
MULTILINE_COMMAND_HINT = (
    "That SyntaxError comes from a multi-line command inside a plain-quoted Python string. "
    "Write multi-line commands (heredocs, python -c, scripts) as a triple-quoted raw string: "
    "r'''...''' (or r\"\"\"...\"\"\" when the text contains '''), so quotes, backslashes and "
    "newlines inside need no escaping."
)
UNSUBMITTED_ANSWER_NUDGE = (
    "Your reply ends your turn, but the episode answer is still empty and only a "
    "submitted answer is scored, not any reply. If you have the complete answer to the "
    "episode task, submit it with `await rlm.population.submit(text, "
    "expected_revision=0)` in the format the task asks for; otherwise end your turn again."
)
UNPUBLISHED_ARTIFACTS_NUDGE = (
    "Your reply ends your turn, but no final artifact has been published and only "
    "published artifacts are scored, not any reply. If you have a complete draft, publish "
    "it with `await rlm.artifact.publish(path, draft_path, expected_revision=0)`; "
    "otherwise end your turn again."
)
PLAN_REPLY_NUDGE = (
    "Your last reply reads as a plan, not a final answer, and made no tool call. If the "
    "task is complete, state what you changed; otherwise continue with the next action."
)
_PLAN_OPENER_RE = re.compile(
    r"^(Let me|Let's|I'll|I will|Now let me|Now I|Next,? I|First,? I|I need to|I should)\b"
)


def _looks_like_plan(text: str) -> bool:
    """A short reply that opens like a next step, or any reply that ends in a colon."""
    stripped = text.strip()
    if not stripped:
        return False
    return stripped.endswith(":") or (
        len(stripped) < 300 and bool(_PLAN_OPENER_RE.match(stripped))
    )


class RLMEngine:
    def __init__(
        self,
        *,
        cwd: str | None = None,
        session: Session | None = None,
        client: AsyncOpenAI | None = None,
        mcp_servers: dict[str, MCPServer] | None = None,
        runtime_config: RuntimeConfig | None = None,
        supervisor: SessionTreeSupervisor | None = None,
        invocation_id: str | None = None,
        semantic_edges: SemanticEdgeTracker | None = None,
        parent_session_id: str | None = None,
        spawned_by_request_id: str | None = None,
    ):
        if runtime_config is None:
            raise ValueError(
                "RLMEngine requires an explicit runtime_config: standalone "
                "environment configuration was removed (rlm is consumed via "
                "the ACP runtime contract; children inherit in-memory)."
            )
        if runtime_config.policy.population is not None and supervisor is None:
            raise ValueError("a population episode runs through rlm.swarm.Swarm")
        self.runtime_config = runtime_config
        config = self.runtime_config
        self.model = config.model
        self.cwd = config.execution_cwd or cwd or os.getcwd()
        self.exec_timeout = config.policy.exec_timeout
        self.max_total_turns = config.policy.max_total_turns
        self.max_tool_output_bytes = config.policy.max_tool_output_bytes
        self.compaction = config.policy.compaction
        self.summarize_at_tokens = config.policy.summarize_at_tokens
        self.summary_budget_tokens = config.policy.summary_budget_tokens
        self.context_window: int | None = None
        self.max_compactions = config.policy.max_compactions
        self.max_compaction_attempts = config.policy.max_compaction_attempts
        self.system_prompt_path = config.system_prompt_path
        self.append_to_system_prompt = config.resolved_append_to_system_prompt
        self.max_depth = config.policy.max_depth
        self.depth = config.invocation.depth
        self.allow_git = config.policy.allow_git
        self.vision = config.policy.vision
        self.network_guidance = config.policy.network_guidance

        # Task MCP tool servers to expose as IPython skills.
        self.mcp_servers = validate_mcp_servers(mcp_servers or {})

        # Built-in skills and tool set for this run, from the runtime contract.
        self.skills = list(config.skills)
        self.builtin_tools = config.builtin_tools
        self.kernel_env = dict(config.kernel_env)
        self.max_tokens = config.policy.max_tokens

        self._owns_client = client is None
        self.client = client or make_client(config.provider)
        self.session = session
        self._supervisor = supervisor
        self._invocation_id = invocation_id or (
            supervisor.root_id if supervisor is not None else uuid.uuid4().hex
        )
        self._semantic_edges = semantic_edges or (
            supervisor.semantic_edges
            if supervisor is not None
            else SemanticEdgeTracker()
        )
        self._semantic_edges.register_session(
            self._invocation_id,
            parent_session_id=parent_session_id,
            spawned_by_request_id=spawned_by_request_id,
        )
        self._owns_supervisor = False
        self._total_usage = TokenUsage()
        # Engine-local tree-cap accounting. No supervisor exists when nothing needs
        # brokering (max_depth=0, no MCP, no search); that session is a one-engine
        # tree, so its own counters are the tree totals.
        self._own_turns = 0
        self._own_new_tokens = 0
        self._last_handoff_summary: str | None = None
        self._last_prompt_tokens = 0
        self._last_good = 0
        """Message count of the newest state that passed a threshold check - by
        definition a state with a full reserve of room, so a checkpoint over it fits."""
        self._compacted = False
        self._last_call_id: str | None = None

        # Metrics
        self._metrics = RLMMetrics()
        self._metrics._sub_rlm_enabled = self.max_depth > 0

        self._tool_state: dict[str, object] = {}

        # IPython REPL (started lazily in single-agent execution)
        self._repl: IPythonREPL | None = None
        self._repl_released = False  # release_kernel(): restart on the next prompt
        self._steering_active = False
        self._steering_pending: list[tuple[str, str | None, asyncio.Future]] = []
        self._steering_ids: dict[str, tuple[str, asyncio.Future]] = {}
        self._steering_applied: list[tuple[int, dict]] = []
        self._steering_ready = asyncio.Event()
        self._pending_kernel_notices: list[str] = []
        self._prompt_kernel_notices: list[str] = []

        # Turn index (0-based) at the start of the current branch. Used to
        # report "turns since last compaction" when a compaction fires.
        self._branch_start_turn: int = 0

        self._active_tools: list[BuiltinTool] = []
        self._active_tool_schemas: list[dict] = []
        self._turn = 0
        self._empty_reply_nudges = 0
        self._plan_reply_nudges = 0
        # One unsubmitted-answer reminder per population agent.
        self._answer_nudged = False
        self._quote_nesting_hints = 0
        self._last_answer = ""
        self._has_result = False
        self._started = False
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None

    def _ensure_session(self):
        """Create session if not set."""
        if self.session is not None:
            return
        session_dir = os.environ.get("RLM_SESSION_DIR")
        self.session = Session(session_dir)

    @property
    def stop_reason(self) -> str:
        """Reason the most recent prompt stopped."""
        return self._metrics.stop_reason

    async def run(self, prompt: str) -> RLMResult:
        """Run a single agent loop to completion."""
        try:
            return await self.prompt(prompt)
        finally:
            await self.aclose()

    async def steer(self, text: str, message_id: str | None = None) -> dict:
        """Insert a user message at the next model boundary without cancelling tools."""
        if message_id is not None and message_id in self._steering_ids:
            previous, receipt = self._steering_ids[message_id]
            if previous != text:
                raise ValueError("steering message ID reused with different content")
            return await asyncio.shield(receipt)
        if not self._steering_active:
            return {"outcome": "promptRequired", "reason": "noRunningTurn"}
        receipt = asyncio.get_running_loop().create_future()
        if message_id is not None:
            self._steering_ids[message_id] = (text, receipt)
        self._steering_pending.append((text, message_id, receipt))
        self._steering_ready.set()
        return await asyncio.shield(receipt)

    def _apply_steering(self) -> None:
        while self._steering_pending:
            text, message_id, receipt = self._steering_pending[0]
            message = {"role": "user", "content": text}
            index = self.session.log(
                {
                    "type": "user",
                    "turn": self._turn,
                    "content": text,
                    "message": message,
                    "steering_id": message_id,
                },
                in_context=True,
            )
            self._steering_applied.append((index, message))
            self._last_good = len(self.session.messages)
            self._steering_pending.pop(0)
            receipt.set_result({"outcome": "injected"})
        self._steering_ready.clear()

    async def _wait_for_events(self, timeout: float) -> str:
        events = asyncio.create_task(
            self._supervisor.wait_for_events(self._invocation_id, timeout)
        )
        steering = asyncio.create_task(self._steering_ready.wait())
        try:
            done, _ = await asyncio.wait(
                (events, steering), return_when=asyncio.FIRST_COMPLETED
            )
            return (
                events.result()
                if events in done
                else "A new user message is available."
            )
        finally:
            events.cancel()
            steering.cancel()
            await asyncio.gather(events, steering, return_exceptions=True)

    async def prompt(
        self,
        prompt: str,
        *,
        message_type: str = "user",
        event_ids: list[str] | None = None,
        message: tuple[dict, dict] | None = None,
    ) -> RLMResult:
        """Run one user turn while accepting steering at model boundaries.

        message: the turn's rendered user message and its provenance, when the caller
        attributes the input itself; by default it is derived from message_type."""
        if self._steering_active:
            raise RuntimeError("a prompt is already running")
        self._steering_active = True
        self._steering_applied = []
        try:
            return await self._prompt(
                prompt,
                message_type=message_type,
                event_ids=event_ids,
                message=message,
            )
        finally:
            self._steering_active = False
            for _, message_id, receipt in self._steering_pending:
                if message_id is not None:
                    self._steering_ids.pop(message_id, None)
                receipt.set_result(
                    {"outcome": "promptRequired", "reason": "noRunningTurn"}
                )
            self._steering_pending.clear()
            self._steering_ready.clear()

    async def _prompt(
        self,
        prompt: str,
        *,
        message_type: str = "user",
        event_ids: list[str] | None = None,
        message: tuple[dict, dict] | None = None,
    ) -> RLMResult:
        """Run one user turn while preserving conversation and kernel state."""
        if self._closed or self._close_task is not None:
            raise RuntimeError("RLM engine is closed")
        self._empty_reply_nudges = 0  # the nudge budget is per user turn
        self._plan_reply_nudges = 0
        self._quote_nesting_hints = 0

        if self.session is not None:
            self.session.check_writable()

        if self.depth > self.max_depth:
            answer = f"[depth limit {self.max_depth} reached, cannot start]"
            self._metrics.stop_reason = "depth_limit"
            self._last_answer = answer
            self._has_result = True
            return RLMResult(
                answer=answer,
                turns=0,
                session_dir=self.session.dir if self.session is not None else None,
            )

        self._has_result = False
        self._prompt_kernel_notices = []

        if not self._started or self._repl_released:
            try:
                if self._started:
                    await self._start_repl(
                        self._supervisor.endpoint_for(self._invocation_id)
                    )
                    self._pending_kernel_notices.append(KERNEL_RELEASED_NOTICE)
                else:
                    await self._start(prompt)
            except BaseException as exc:
                self._metrics.stop_reason = (
                    "cancelled" if isinstance(exc, asyncio.CancelledError) else "error"
                )
                raise
        messages_before = self.session.messages
        last_good_before = self._last_good
        branch_start_before = self._branch_start_turn
        compacted_before = self._compacted
        semantic_edges_before = self._semantic_edges.checkpoint(self._invocation_id)
        turn_before = self._turn
        usage_before = TokenUsage(
            prompt_tokens=self._total_usage.prompt_tokens,
            completion_tokens=self._total_usage.completion_tokens,
        )
        self._metrics.stop_reason = ""
        prompt_id = uuid.uuid4().hex
        context_before = list(self.session.context_indices)
        rendered = {"role": "user", "content": prompt}
        provenance = None
        if message is not None:
            rendered, provenance = message
        elif message_type == "supervisor_notification":
            rendered, provenance = runtime_event("notice", prompt)
        elif message_type == "parent_message" or self.depth > 0:
            parent_id = self._supervisor.agent_context(self._invocation_id)["parent_id"]
            rendered, provenance = agent_input(
                prompt, agent=parent_id, kind="instruction"
            )
        try:
            self.session.log(
                {
                    "id": prompt_id,
                    "type": message_type,
                    **({"event_ids": event_ids} if event_ids else {}),
                    "turn": self._turn,
                    "content": prompt,
                    "message": rendered,
                    **({"provenance": provenance} if provenance else {}),
                },
                in_context=True,
            )
            self._last_good = len(self.session.messages)
            result = await self._run_loop()
        except BaseException as exc:
            self._pending_kernel_notices.extend(self._prompt_kernel_notices)
            attempted_turns = self._turn - turn_before
            try:
                try:
                    self.session.log(
                        {
                            "type": "prompt_rollback",
                            "prompt_id": prompt_id,
                            "start_turn": turn_before,
                            "attempted_turns": attempted_turns,
                            "reason": "cancelled"
                            if isinstance(exc, asyncio.CancelledError)
                            else "error",
                        }
                    )
                finally:
                    self.session.replace_context(
                        messages_before
                        + [message for _, message in self._steering_applied],
                        reason="rollback",
                        indices=context_before
                        + [index for index, _ in self._steering_applied],
                    )
            finally:
                self._last_good = (
                    len(self.session.messages)
                    if self._steering_applied
                    else last_good_before
                )
                self._compacted = compacted_before
                self._branch_start_turn = branch_start_before
                self._semantic_edges.restore(self._invocation_id, semantic_edges_before)
                self._turn = turn_before
                self._metrics.stop_reason = (
                    "cancelled" if isinstance(exc, asyncio.CancelledError) else "error"
                )
            raise
        result.usage = TokenUsage(
            prompt_tokens=self._total_usage.prompt_tokens - usage_before.prompt_tokens,
            completion_tokens=(
                self._total_usage.completion_tokens - usage_before.completion_tokens
            ),
        )
        result.turns = self._turn - turn_before
        self._last_answer = result.answer
        self._has_result = True
        return result

    async def _start(self, prompt: str) -> None:
        """Initialize the session, tools, conversation, and persistent kernel."""

        self._active_tools = get_active_builtin_tools(
            self.exec_timeout, self.builtin_tools
        )
        if self.runtime_config.split_execution:
            from rlm.execution import validate_tools

            validate_tools(tool.name for tool in self._active_tools)
        self._active_tool_schemas = [tool.schema() for tool in self._active_tools]

        if self.compaction:
            self.context_window = await discover_context_window(self.client, self.model)
            if self.summarize_at_tokens is None and self.context_window is not None:
                self.summarize_at_tokens = default_threshold(
                    self.context_window, self.summary_budget_tokens
                )

        self._ensure_session()

        self.session.write_meta(
            session_id=self.session.dir.name,
            model=self.model,
            depth=self.depth,
            status="running",
            start_time=time.time(),
            prompt_preview=prompt[:200],
            cwd=self.cwd,
        )
        # Credential-free built-ins run locally; privileged skills are brokered.
        local_skills = [name for name in self.skills if name != "search"]
        enable_builtin_skills(local_skills, self.session.dir)
        broker_endpoint = None
        if (
            self._supervisor is not None
            or any(tool.name == "ipython" for tool in self._active_tools)
            or self.depth < self.max_depth
            or self.mcp_servers
            or "search" in self.skills
        ):
            if self._supervisor is None:
                self._supervisor = SessionTreeSupervisor(
                    root_session=self.session,
                    runtime_config=self.runtime_config,
                    cwd=self.cwd,
                    mcp_servers=self.mcp_servers,
                    root_invocation_id=self._invocation_id,
                    semantic_edges=self._semantic_edges,
                )
                self._owns_supervisor = True
            try:
                await self._supervisor.start()
                broker_endpoint = self._supervisor.endpoint_for(self._invocation_id)
                if any(tool.name == "ipython" for tool in self._active_tools):
                    self._active_tool_schemas.append(WAIT_SCHEMA)
                if self.mcp_servers or "search" in self.skills:
                    reserved_names = {"rlm", *local_skills, *discover_skills()}
                    brokered_skills = self._supervisor.write_brokered_skill_modules(
                        self.session.dir, reserved_names
                    )
                    logger.info(
                        "rlm: exposed %d supervisor-owned skill(s) - %s",
                        len(brokered_skills),
                        ", ".join(brokered_skills),
                    )
            except BaseException:
                if self._owns_supervisor:
                    await self._supervisor.aclose()
                    self._supervisor = None
                    self._owns_supervisor = False
                raise

        await self._start_repl(broker_endpoint)
        try:
            system_prompt = self._load_system_prompt(self._active_tools)

            self.session.log(
                {
                    "type": "system",
                    "message": {"role": "system", "content": system_prompt},
                },
                in_context=True,
            )
            self._last_good = len(self.session.messages)
            self._started = True
        except BaseException:
            if self._repl is not None:
                self._repl.shutdown()
                self._repl = None
            if self._owns_supervisor and self._supervisor is not None:
                await self._supervisor.aclose()
                self._supervisor = None
                self._owns_supervisor = False
            raise

    async def _start_repl(self, broker_endpoint: BrokerEndpoint | None) -> None:
        """Start (or restart) the IPython kernel for this engine."""
        repl_type = IPythonREPL
        repl_options = {}
        if self.runtime_config.split_execution:
            from rlm.execution import RemoteREPL

            repl_type = RemoteREPL
            repl_options["command"] = self.runtime_config.execution_command
            repl_options["tcp"] = self.runtime_config.execution_tcp
            repl_options["tools"] = [tool.name for tool in self._active_tools]
        repl = repl_type(
            **repl_options,
            cwd=self.cwd,
            session=self.session,
            kernel_env=self.kernel_env,
            depth=self.depth,
            max_depth=self.max_depth,
            broker_endpoint=broker_endpoint,
            exec_timeout=self.exec_timeout,
            allow_git=self.allow_git,
        )
        try:
            startup = asyncio.create_task(repl.run_in_thread(repl.start))
            cancelled = False
            while True:
                try:
                    await asyncio.shield(startup)
                    break
                except asyncio.CancelledError:
                    if startup.done():
                        raise
                    cancelled = True
            if cancelled:
                raise asyncio.CancelledError
            if (
                self.runtime_config.split_execution
                and self.depth == 0
                and self._supervisor is not None
            ):
                # The root's worker lives for the session, so the session's jobs and
                # services run through it, wherever an agent started them.
                self._supervisor.attach_host(repl.host_call)
        except BaseException:
            repl.shutdown()
            raise
        self._repl = repl
        self._repl_released = False

    async def release_kernel(self) -> None:
        """Stop the IPython kernel and keep the conversation. The next prompt starts a
        fresh kernel and tells the model that its Python state was lost."""
        repl, self._repl = self._repl, None
        self._repl_released = True
        if repl is not None:
            repl.shutdown()

    def _needs_answer_nudge(self) -> bool:
        return (
            self.runtime_config.policy.population is not None
            and not self._answer_nudged
            and self._supervisor.episode_output_empty()
        )

    def _publish_agent_step(self, start: int) -> None:
        if self._supervisor is not None:
            self._supervisor.agent_step(self._invocation_id, start)

    def _note_quote_nesting(self, tool_output: str, code: str) -> None:
        """Hint on malformed string literals in the cell, within a per-prompt budget."""
        if (
            self._supervisor is None
            or self._quote_nesting_hints >= MAX_QUOTE_NESTING_HINTS
            or not _QUOTE_NESTING_RE.search(tool_output or "")
        ):
            return
        broken_string = False
        previous = None
        try:
            for token in tokenize.generate_tokens(io.StringIO(code).readline):
                if token.type == tokenize.ERRORTOKEN and token.string in {"'", '"'}:
                    broken_string = True
                if (
                    previous is not None
                    and previous.type == tokenize.STRING
                    and token.type == tokenize.NAME
                    and previous.end == token.start
                ):
                    broken_string = True
                previous = token
        except tokenize.TokenError as exc:
            broken_string |= "string" in str(exc)
        except (IndentationError, SyntaxError):
            return
        if not broken_string:
            return
        if _TRIPLE_QUOTE_RE.search(code or ""):
            text = QUOTE_NESTING_HINT
        elif "\n" in (code or "") and _PLAIN_MULTILINE_RE.search(code or ""):
            text = MULTILINE_COMMAND_HINT
        else:
            return  # an ordinary Python mistake, not literal nesting
        self._quote_nesting_hints += 1
        self._supervisor.hint(self._invocation_id, "quote-nesting", text)

    def _deliver_kernel_notices(self) -> None:
        if self._repl is None:
            return
        notices = self._pending_kernel_notices + self._repl.take_recovery_notices()
        self._pending_kernel_notices = []
        for notice in notices:
            message, provenance = runtime_event("recovery", notice)
            self.session.log(
                {
                    "type": "kernel_recovery",
                    "message": message,
                    "provenance": provenance,
                },
                in_context=True,
            )
            self._prompt_kernel_notices.append(notice)

    def _deliver_supervisor_input(
        self, *, include_queue: bool = False, notify: bool = True
    ) -> bool:
        if self._supervisor is None:
            return False
        instructions = self._supervisor.take_instructions(
            self._invocation_id, include_queue=include_queue
        )
        for event in instructions:
            if event.get("type") in ("agent.dm", "agent.broadcast"):
                message, provenance = agent_input(
                    event["content"]["text"],
                    agent=event["content"]["name"],
                    kind="dm" if event["type"] == "agent.dm" else "broadcast",
                    sender="peer",
                )
            else:
                message, provenance = agent_input(
                    event["content"],
                    agent=event.get("sender_id"),
                    kind="steer" if event.get("type") == "steer" else "instruction",
                )
            self.session.log(
                {
                    "type": "parent_message",
                    "event_id": event["id"],
                    "message": message,
                    "provenance": provenance,
                },
                in_context=True,
            )
        if notify:
            notice = self._supervisor.inbox_notice(self._invocation_id)
            if notice:
                message, provenance = runtime_event(
                    "notice",
                    notice["text"],
                    unread=notice["unread"],
                    hints=notice["hints"],
                    error="true" if notice["error"] else None,
                )
                self.session.log(
                    {
                        "type": "supervisor_notification",
                        "message": message,
                        "provenance": provenance,
                    },
                    in_context=True,
                )
        if instructions:
            self._last_good = len(self.session.messages)
        return bool(instructions)

    async def _run_loop(self) -> RLMResult:
        if not self._started:
            raise RuntimeError("RLM engine is not started")

        final_text = ""
        # Cap-stop salvage looks only at messages produced by THIS prompt, so a later
        # prompt on an already-capped session can't replay a stale prior answer.
        salvage_from = len(self.session.messages)
        self._last_handoff_summary = None

        for turn in itertools.count(self._turn):
            messages = self.session.messages
            # Cap checks run before the turn is counted, so a capped stop reports the
            # true number of model calls; the final answer falls back to this prompt's
            # last assistant text, then a compaction handoff summary, then a marker —
            # a capped sub-agent still hands its parent something.
            if capped := self._spent_tree_cap():
                self._metrics.stop_reason = capped
                final_text = (
                    _last_assistant_text(messages[salvage_from:])
                    or self._last_handoff_summary
                    or (
                        "[turn budget reached]"
                        if capped in {"max_total_turns", "max_agent_turns"}
                        else "[token budget reached]"
                    )
                )
                break
            self._apply_steering()
            self._deliver_kernel_notices()
            self._deliver_supervisor_input()
            messages = self.session.messages
            self._turn = turn + 1
            try:
                response, usage = await self._complete(messages, turn)
            except CompactionFailed as error:
                # The context is exhausted and could not be summarized: end the run
                # cleanly with what the conversation holds - still a trainable sample.
                self._metrics.stop_reason = (
                    "format_violation"
                    if isinstance(error, CompactionFormatViolation)
                    else "compaction_failed"
                )
                final_text = "[context exhausted: compaction failed]"
                break
            call_id = self._last_call_id

            self._metrics.turns_since_last_compaction = (
                turn + 1 - self._branch_start_turn
            )

            msg = response.choices[0].message
            msg_dict = msg.model_dump(exclude_none=True)
            msg_dict.setdefault("content", "")

            if (
                self._ran_into_window(response.choices[0].finish_reason, usage)
                and self._can_compact()
                and self._spent_tree_cap() is None
                and not (
                    self.max_tokens
                    and self._total_usage.completion_tokens >= self.max_tokens
                )
            ):
                # The reply stays in the conversation, minus any tool call it was cut
                # off in, and the summary carries it into the next window.
                msg_dict.pop("tool_calls", None)
                step_start = self.session.message_count
                self.session.log_assistant(turn, None, msg_dict)
                self._publish_agent_step(step_start)
                try:
                    await self._compact_branch(
                        self.session.messages,
                        turn,
                        context_tokens=usage.total,
                        cut_reply=True,
                    )
                except CompactionFailed as error:
                    self._metrics.stop_reason = (
                        "format_violation"
                        if isinstance(error, CompactionFormatViolation)
                        else "compaction_failed"
                    )
                    final_text = "[context exhausted: compaction failed]"
                    break
                continue

            # Log assistant message; parse tool-call args once, reuse below.
            tool_calls_log: list[dict] | None = None
            parsed_args: list[dict | None] = []
            if msg.tool_calls:
                tool_calls_log = []
                dumped_calls = msg_dict.get("tool_calls") or []
                for idx, tc in enumerate(msg.tool_calls):
                    args, err = _parse_tool_call_args(tc.function.arguments)
                    parsed_args.append(args)
                    tool_calls_log.append(
                        {
                            "name": tc.function.name,
                            "args": err if args is None else args,
                        }
                    )
                    if args is None and idx < len(dumped_calls):
                        # Some endpoints validate historical arguments before inference.
                        fn = dumped_calls[idx].get("function")
                        if isinstance(fn, dict):
                            fn["arguments"] = "{}"
            step_start = self.session.message_count
            self.session.log_assistant(turn, tool_calls_log, msg_dict)
            messages = self.session.messages

            if msg.tool_calls and (len(msg.tool_calls) > 1 or parsed_args[0] is None):
                for idx, tc in enumerate(msg.tool_calls):
                    feedback = []
                    if len(msg.tool_calls) > 1:
                        feedback.append("Error: only one tool call per turn allowed")
                    if parsed_args[idx] is None:
                        feedback.append(
                            _invalid_tool_call_feedback(
                                tc.function.name,
                                tool_calls_log[idx]["args"],
                                self.max_tool_output_bytes or TOOL_OUTPUT_MAX_BYTES,
                            )
                        )
                    self.session.log_tool_result(
                        turn, tc.function.name, "\n".join(feedback), 0.0, call_id=tc.id
                    )
                self._publish_agent_step(step_start)
                continue

            if not msg.tool_calls:
                self._publish_agent_step(step_start)

            # Token budget check
            if (
                self.max_tokens
                and self._total_usage.completion_tokens >= self.max_tokens
            ):
                self._metrics.stop_reason = "token_budget"
                final_text = msg.content or "[token budget exhausted]"
                break

            # No tool calls → done
            if not msg.tool_calls:
                if self._steering_pending:
                    continue
                if self._deliver_supervisor_input(include_queue=True, notify=False):
                    continue
                # Give empty replies a bounded opportunity to continue.
                if (
                    not (msg.content or "").strip()
                    # Length-limited responses are handled by compaction.
                    and response.choices[0].finish_reason
                    in (None, "stop", "tool_calls")
                    and self._empty_reply_nudges < MAX_EMPTY_REPLY_NUDGES
                ):
                    self._empty_reply_nudges += 1
                    message, provenance = runtime_event(
                        "nudge", EMPTY_REPLY_NUDGE, reason="empty_reply"
                    )
                    self.session.log(
                        {
                            "type": "empty_reply_nudge",
                            "message": message,
                            "provenance": provenance,
                        },
                        in_context=True,
                    )
                    continue
                if (
                    _looks_like_plan(msg.content or "")
                    and response.choices[0].finish_reason
                    in (None, "stop", "tool_calls")
                    and self._plan_reply_nudges < MAX_PLAN_REPLY_NUDGES
                ):
                    self._plan_reply_nudges += 1
                    message, provenance = runtime_event(
                        "nudge", PLAN_REPLY_NUDGE, reason="plan_reply"
                    )
                    self.session.log(
                        {
                            "type": "plan_reply_nudge",
                            "message": message,
                            "provenance": provenance,
                        },
                        in_context=True,
                    )
                    continue
                if self._needs_answer_nudge():
                    self._answer_nudged = True
                    message, provenance = runtime_event(
                        "nudge",
                        UNPUBLISHED_ARTIFACTS_NUDGE
                        if self.runtime_config.policy.population.artifacts
                        else UNSUBMITTED_ANSWER_NUDGE,
                        reason="unsubmitted_answer",
                    )
                    self.session.log(
                        {
                            "type": "unsubmitted_answer_nudge",
                            "message": message,
                            "provenance": provenance,
                        },
                        in_context=True,
                    )
                    continue
                self._metrics.stop_reason = "done"
                final_text = msg.content or ""
                break
            self._empty_reply_nudges = 0
            self._plan_reply_nudges = 0

            tc = msg.tool_calls[0]
            tool_name = tc.function.name
            tool_args = parsed_args[0]
            t0 = time.time()
            tool = get_builtin_tool(tool_name, self.builtin_tools)
            if tool_name == "wait" and self._supervisor is not None:
                timeout = tool_args.get("timeout", 300)
                if (
                    set(tool_args) - {"timeout"}
                    or isinstance(timeout, bool)
                    or not isinstance(timeout, (int, float))
                    or timeout < 0
                ):
                    tool_result = ToolOutcome(
                        content="Error: wait accepts timeout between 0 and 300 seconds."
                    )
                else:
                    note = ""
                    if timeout > 300:
                        note = f"Note: wait timeout clamped from {timeout:g} to 300 seconds.\n"
                        timeout = 300
                    tool_result = ToolOutcome(
                        content=note + await self._wait_for_events(timeout)
                    )
            elif tool is None:
                tool_result = ToolOutcome(content=f"Error: unknown tool '{tool_name}'")
            else:
                repl = self._repl
                scope_id = None
                if (
                    tool_name == "ipython"
                    and repl is not None
                    and self._supervisor is not None
                    and self._invocation_id is not None
                ):
                    scope_id = await self._supervisor.open_scope(
                        self._invocation_id, call_id
                    )
                try:
                    if scope_id is not None:
                        repl.set_broker_scope(scope_id)
                    run = repl.run_in_thread if repl is not None else asyncio.to_thread
                    if self.runtime_config.split_execution:
                        tool_task = asyncio.create_task(
                            run(repl.execute_tool, tool.name, tool_args)
                        )
                    else:
                        tool_task = asyncio.create_task(
                            run(tool.execute, tool_args, self._tool_context(messages))
                        )
                    try:
                        tool_result = await asyncio.shield(tool_task)
                    except asyncio.CancelledError:
                        settled_result = None
                        if repl is not None:
                            repl.interrupt()
                        try:
                            while True:
                                try:
                                    settled_result = await asyncio.shield(tool_task)
                                except asyncio.CancelledError:
                                    if repl is not None:
                                        repl.interrupt()
                                    continue
                                except Exception:
                                    logger.warning(
                                        "rlm: tool failed while cancellation was settling",
                                        exc_info=True,
                                    )
                                break
                        finally:
                            if repl is not None:
                                repl.finish_interrupt()
                        if settled_result is not None:
                            for event in settled_result.metric_events:
                                self._metrics.record(event)
                        raise
                finally:
                    if scope_id is not None:
                        try:
                            await self._supervisor.close_scope(scope_id)
                        finally:
                            if repl is not None:
                                try:
                                    repl.set_broker_scope(None)
                                except Exception:
                                    logger.warning(
                                        "rlm: failed to clear broker scope",
                                        exc_info=True,
                                    )
            duration = time.time() - t0
            for event in tool_result.metric_events:
                self._metrics.record(event)

            result = tool_result.content
            if tool_result.images and not self.vision:
                result += "\n[images are not shown: this model has no image input]"

            content = truncate_tool_output(
                result,
                self.max_tool_output_bytes or TOOL_OUTPUT_MAX_BYTES,
                tool_result.omitted,
            )
            self.session.log_tool_result(
                turn,
                tool_name,
                result,
                duration,
                call_id=tc.id,
                context_content=content,
                images=tool_result.images if self.vision else None,
            )
            if tool_name == "ipython":
                self._note_quote_nesting(result, str(tool_args.get("code") or ""))
            self._publish_agent_step(step_start)
            self._deliver_kernel_notices()
            messages = self.session.messages

            if tool_name == "wait":
                self._deliver_supervisor_input(include_queue=True, notify=False)
                messages = self.session.messages
            if self._should_compact(messages, usage, content):
                try:
                    await self._compact_branch(
                        messages,
                        turn,
                        context_tokens=usage.total + estimated_tokens(content),
                    )
                except CompactionFailed as error:
                    self._metrics.stop_reason = (
                        "format_violation"
                        if isinstance(error, CompactionFormatViolation)
                        else "compaction_failed"
                    )
                    final_text = "[context exhausted: compaction failed]"
                    break

        result = RLMResult(
            answer=final_text,
            session_dir=self.session.dir,
            usage=self._total_usage,
            turns=self._turn,
        )
        return result

    async def aclose(self) -> None:
        """Finalize artifacts and stop the complete recursive session tree."""
        if self._close_task is not None and self._close_task.done():
            if self._close_task.cancelled() or self._close_task.exception() is not None:
                self._close_task = None
                self._closed = False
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
        try:
            if self._owns_supervisor and self._supervisor is not None:
                await self._supervisor.aclose()
        finally:
            try:
                if self._owns_client:
                    await self.client.close()
            finally:
                self._close_local()

    def close(self) -> None:
        """Close synchronous resources, or run async cleanup outside an event loop."""
        if self._closed:
            return
        if self._owns_supervisor or self._owns_client:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                asyncio.run(self.aclose())
            else:
                raise RuntimeError("use 'await engine.aclose()' inside an event loop")
            return
        self._closed = True
        self._close_local()

    def _close_local(self) -> None:
        try:
            if self._repl is not None:
                self._repl.shutdown()
                self._repl = None
        finally:
            if self.session is not None:
                if self._has_result:
                    direct_tool_stats = None
                    child_tool_stats = None
                    if self._supervisor is not None and self._invocation_id is not None:
                        direct_tool_stats, child_tool_stats = (
                            self._supervisor.programmatic_tool_call_stats(
                                self._invocation_id
                            )
                        )
                    self.session.finalize(
                        self._last_answer,
                        usage={
                            "prompt_tokens": self._total_usage.prompt_tokens,
                            "completion_tokens": self._total_usage.completion_tokens,
                        },
                        turns=self._turn,
                        metrics=self._metrics,
                        trusted_direct_tool_stats=direct_tool_stats,
                        trusted_child_tool_stats=child_tool_stats,
                    )
                    self._has_result = False
                else:
                    self.session.close()

    def _programmatic_tool_call_stats(
        self,
    ) -> tuple[ProgrammaticToolCallStats, ProgrammaticToolCallStats, int]:
        if self.session is None:
            return ProgrammaticToolCallStats(), ProgrammaticToolCallStats(), 0
        direct = ProgrammaticToolCallStats.from_log(
            self.session.dir / "programmatic_tool_calls.jsonl"
        )
        child_aggregate = self.session.aggregate_child_metrics(
            "local_programmatic_tool_call_stats"
        )
        child = child_aggregate.tool_call_stats
        if self._supervisor is not None:
            trusted_direct, trusted_child = (
                self._supervisor.programmatic_tool_call_stats(self._invocation_id)
            )
            direct = direct.merge(trusted_direct)
            child = child.merge(trusted_child)
        return direct, child, child_aggregate.num_sessions

    def _can_compact(self) -> bool:
        return self.compaction and (
            self.max_compactions is None
            or self._metrics.num_compactions < self.max_compactions
        )

    def _spent_tree_cap(self) -> str | None:
        """The stop_reason of a spent tree budget, or None. Live supervisor totals
        cover the whole tree; without a supervisor this engine is the whole tree."""
        if self._supervisor is not None and (
            capped := self._supervisor.agent_budget_stop(self._invocation_id)
        ):
            return capped
        if self._supervisor is not None:
            turns = self._supervisor.total_turns
            tokens = self._supervisor.total_tokens
        else:
            turns = self._own_turns
            tokens = self._own_new_tokens
        if self.max_total_turns is not None and turns >= self.max_total_turns:
            return "max_total_turns"
        budget = self.runtime_config.policy.max_total_tokens
        if budget is not None and tokens >= budget:
            return "max_total_tokens"
        return None

    def _should_compact(
        self, messages: list[dict], usage: TokenUsage, extra_text: str = ""
    ) -> bool:
        if self.summarize_at_tokens is None or not self._can_compact():
            return False
        # A spent tree cap stops the session next iteration: don't burn a model
        # call summarizing a conversation that is about to end. (The reactive
        # overflow path stays available - that call was already permitted.)
        if self._spent_tree_cap() is not None:
            return False
        if not compactable(messages):
            return False
        tokens = usage.total + estimated_tokens(extra_text)
        return tokens >= self.summarize_at_tokens

    def _ran_into_window(self, finish_reason: str | None, usage: TokenUsage) -> bool:
        """A reply cut off by the advertised context window, not by a completion cap."""
        return (
            finish_reason == "length"
            and self.context_window is not None
            and usage.total >= self.context_window
        )

    async def _model_attempt(self, **request: Any) -> Any:
        if self._supervisor is None:
            return await stream_completion(self.client, **request)
        async with self._supervisor.inference_slot(self._invocation_id):
            return await stream_completion(self.client, **request)

    async def _call_model(
        self,
        messages: list[dict],
        *,
        checkpoint: bool = False,
        compaction_id: str | None = None,
    ) -> tuple[Any, TokenUsage]:
        request_id = self._semantic_edges.start_request(
            self._invocation_id, compaction_id=compaction_id
        )
        request: dict = {
            "model": self.model,
            "messages": messages,
            "extra_headers": model_call_headers(request_id, self._invocation_id),
        }
        if self._active_tool_schemas:
            request["tools"] = self._active_tool_schemas
            if checkpoint:
                request["tool_choice"] = "none"
            else:
                request["parallel_tool_calls"] = False

        try:
            response = await call_with_retries(self._model_attempt, **request)
        except BaseException:
            self._semantic_edges.fail_request(request_id)
            raise
        self._semantic_edges.finish_request(request_id)
        usage = extract_usage(response)
        self._total_usage.prompt_tokens += usage.prompt_tokens
        self._total_usage.completion_tokens += usage.completion_tokens
        new_tokens = _new_tokens(response, usage)
        self._own_new_tokens += new_tokens
        if not checkpoint:
            self._own_turns += 1
        if self._supervisor is not None:
            if checkpoint:
                self._supervisor.record_usage(new_tokens, self._invocation_id, usage)
            else:
                self._supervisor.record_call(new_tokens, self._invocation_id, usage)
        if not checkpoint:
            self._last_prompt_tokens = usage.prompt_tokens
            self._last_call_id = request_id
        return response, usage

    async def _complete(
        self, messages: list[dict], turn: int
    ) -> tuple[Any, TokenUsage]:
        """Complete one turn; a prompt the provider rejects as too long is compacted
        and retried once."""
        try:
            response, usage = await self._call_model(messages)
        except APIStatusError as error:
            # Reactive compaction needs no discovered threshold: the overflow
            # itself is the signal.
            if not self._can_compact() or not is_context_overflow(error):
                raise
            if not compactable(messages):
                if self._compacted:
                    # The conversation is already a compaction floor and still
                    # overflows - out of moves, end cleanly.
                    raise CompactionFailed(
                        "the compacted conversation still overflows"
                    ) from error
                raise
        else:
            if (
                self.summarize_at_tokens is not None
                and usage.total < self.summarize_at_tokens
            ):
                # Usage-verified: this exact prompt was accepted below the threshold,
                # so a checkpoint over it fits.
                self._last_good = len(messages)
            return response, usage

        # The rejected prompt is longer than the window, however the estimate reads.
        context_tokens = estimated_tokens(len(json.dumps(messages, ensure_ascii=False)))
        if self.context_window is not None:
            context_tokens = max(context_tokens, self.context_window + 1)
        await self._compact_branch(messages, turn, context_tokens=context_tokens)
        try:
            return await self._call_model(self.session.messages)
        except APIStatusError as error:
            # The rebuilt conversation is sized to fit, so this is out of moves.
            if is_context_overflow(error):
                raise CompactionFailed(
                    "the rebuilt conversation still overflows"
                ) from error
            raise

    @staticmethod
    def _shorter_summary_input(
        base: list[dict],
        snapshot: list[dict] | None,
        *,
        prompt_tokens: int | None,
        remove_tokens: int,
    ) -> tuple[list[dict], list[dict] | None]:
        """Trim the summary input further. When trimming cannot shrink it, try the last
        good snapshot once (it fit the window when it was live, whatever its message count);
        fail rather than resend an input unchanged."""
        shorter = trim_summary_input(
            base,
            context_tokens=prompt_tokens
            or estimated_tokens(len(json.dumps(base, ensure_ascii=False))),
            remove_tokens=remove_tokens,
        )
        if shorter != base:
            return shorter, snapshot
        if snapshot is not None and snapshot != base:
            return snapshot, None
        raise CompactionFailed(
            "summary input cannot be shortened further: the retained context alone "
            "exceeds the model's window"
        )

    @property
    def _summary_budget(self) -> int:
        """Leave at least half a known window for the summary's input."""
        if self.context_window is None:
            return self.summary_budget_tokens
        return min(self.summary_budget_tokens, max(1, self.context_window // 2))

    def _fit_summary_input(
        self, messages: list[dict], checkpoint_prompt: str, context_tokens: int | None
    ) -> list[dict]:
        """Trim a summary request until the summary has its budget of the advertised
        context window. `context_tokens` measures `messages` as a prompt."""
        if self.context_window is None:
            return messages
        if context_tokens is None:
            context_tokens = estimated_tokens(
                len(json.dumps(messages, ensure_ascii=False))
            )
        excess = (
            context_tokens
            + estimated_tokens(checkpoint_prompt)
            + self._summary_budget
            - self.context_window
        )
        if excess <= 0:
            return messages
        return trim_summary_input(
            messages, context_tokens=context_tokens, remove_tokens=excess
        )

    async def _compact_branch(
        self,
        messages: list[dict],
        turn: int,
        *,
        context_tokens: int | None = None,
        cut_reply: bool = False,
    ) -> None:
        """Ask the model for a handoff summary and replace the session context.

        Installs the session context as ``[system, user(framing +
        summary)]`` while preserving the IPython kernel. A summary attempt is
        housekeeping, not a work turn: it does not count toward ``max_total_turns``.
        Its tokens still land in ``_total_usage`` for cost accounting and count
        toward token budgets. Every committed attempt remains represented in the
        semantic graph.

        The summary request is trimmed up front so the summary keeps
        ``summary_budget_tokens`` of the context window; ``context_tokens`` measures
        ``messages`` as a prompt. ``cut_reply`` marks a conversation whose last reply ran
        into the window, which the summary is asked to pick up from.

        Forwarding active tool schemas preserves vLLM's system-message tool block
        and prime-rl's trajectory extension property across compaction.
        ``tool_choice="none"`` forbids tool calls in the summary response.
        """
        dropped_chars = _count_messages_chars(messages[1:])
        turns_since_last = turn + 1 - self._branch_start_turn

        checkpoint_prompt = CHECKPOINT_PROMPT
        if cut_reply:
            checkpoint_prompt += CUT_REPLY_NOTE
        if self._repl is not None:
            checkpoint_prompt += REPL_NOTE
        if self._prompt_kernel_notices:
            checkpoint_prompt += (
                "\n\nPreserve this latest kernel recovery warning in the continuation summary:\n"
                + self._prompt_kernel_notices[-1]
            )
        compaction = self._semantic_edges.begin_compaction(self._invocation_id)
        try:
            # Only the summary request is shortened; the live context and ledger
            # remain intact until a complete summary succeeds.
            base = self._fit_summary_input(messages, checkpoint_prompt, context_tokens)
            # A cut reply must survive every attempt, including overflow recovery.
            snapshot: list[dict] | None = (
                None if cut_reply else messages[: self._last_good]
            )
            summary_text = ""
            for attempt in range(self.max_compaction_attempts):
                last_attempt = attempt + 1 == self.max_compaction_attempts
                checkpoint = [
                    *base,
                    {"role": "user", "content": checkpoint_prompt},
                ]
                try:
                    response, usage = await self._call_model(
                        checkpoint,
                        checkpoint=True,
                        compaction_id=compaction.compaction_id,
                    )
                except APIStatusError as e:
                    if not is_context_overflow(e):
                        raise
                    if not last_attempt:
                        base, snapshot = self._shorter_summary_input(
                            base,
                            snapshot,
                            prompt_tokens=None,
                            remove_tokens=self._summary_budget,
                        )
                    continue
                choice = response.choices[0]
                message = choice.message
                # Reasoning never enters the summary: only the reply's final text
                # counts, so a reply that lives entirely in the reasoning channel
                # is resampled like an empty one.
                text = (message.content or "").strip()
                if choice.finish_reason == "stop" and not message.tool_calls and text:
                    summary_text = text
                    break
                if last_attempt:
                    raise CompactionFormatViolation(
                        f"no usable summary after {self.max_compaction_attempts} attempts"
                    )
                self._semantic_edges.release_summary_request(compaction.compaction_id)
                if self._ran_into_window(choice.finish_reason, usage):
                    # The summary needed more room than it had: give it another budget.
                    base, snapshot = self._shorter_summary_input(
                        base,
                        snapshot,
                        prompt_tokens=usage.prompt_tokens,
                        remove_tokens=max(
                            usage.prompt_tokens
                            + 2 * self._summary_budget
                            - self.context_window,
                            1024,
                        ),
                    )
                elif (
                    self.context_window is None
                    and choice.finish_reason == "length"
                    and (
                        self.summarize_at_tokens is None
                        or usage.prompt_tokens >= self.summarize_at_tokens
                    )
                ):
                    base, snapshot = self._shorter_summary_input(
                        base,
                        snapshot,
                        prompt_tokens=usage.prompt_tokens,
                        remove_tokens=self._summary_budget,
                    )
            if not summary_text:
                raise CompactionFailed(
                    f"no usable summary after {self.max_compaction_attempts} attempts"
                )
        except BaseException as exc:
            self._semantic_edges.finish_compaction(
                compaction.compaction_id,
                "cancelled"
                if isinstance(exc, asyncio.CancelledError)
                else "format_violation"
                if isinstance(exc, CompactionFormatViolation)
                else "failed",
            )
            raise

        system_msg = messages[0]
        self._last_handoff_summary = summary_text
        compacted_user_content = (
            SUMMARY_FRAMING
            + "\n\n"
            + summary_text
            + "\n\nFull conversation history is available in "
            + str(Path(self._kernel_session_dir()) / "messages.jsonl")
            + ". Use `from rlm import history; h = await history()` to inspect "
            "`h.windows[w].messages[i]`, `h.messages[i]`, or `h.user_messages()`. "
            "Search or read relevant records with Python when the summary lacks context. The log includes failed attempts: prompt_rollback.prompt_id "
            "identifies the user record whose attempt was rolled back."
        )
        compaction_message, provenance = runtime_event(
            "compaction", compacted_user_content
        )
        window = self.session.replace_context(
            [system_msg, compaction_message],
            reason="compaction",
        )
        self._last_good = len(self.session.messages)
        self._compacted = True
        self._semantic_edges.finish_compaction(compaction.compaction_id, "completed")

        # Log the compaction for traceability.
        self.session.log(
            {
                "type": "compaction",
                "turn": turn,
                "summary": summary_text,
                "provenance": provenance,
                "window": window,
                "summary_message_index": self.session.context_indices[-1],
                "summary_chars": len(summary_text),
                "dropped_chars": dropped_chars,
                "turns_since_last_compaction": turns_since_last,
                "usage": {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                },
            }
        )

        # Metrics: close the old branch.
        if self._supervisor is not None:
            self._supervisor.record_compaction(self._invocation_id)
        self._metrics.record(
            CompactionApplied(
                dropped_chars=dropped_chars,
                summary_chars=len(summary_text),
                turns_since_last_compaction=turns_since_last,
            )
        )
        self._branch_start_turn = turn + 1
        self._metrics.turns_since_last_compaction = 0

    def execution_snapshot(self) -> dict:
        """Return a credential-free snapshot of cumulative execution state."""
        if self.session is None:
            raise RuntimeError("RLM session is not initialized")
        direct_tool_stats, child_tool_stats, num_child_sessions = (
            self._programmatic_tool_call_stats()
        )
        metrics = deepcopy(self._metrics)
        metrics.apply_programmatic_tool_call_stats(
            direct_tool_stats, child_tool_stats, num_child_sessions
        )
        metric_values = {
            key: value
            for key, value in metrics.to_dict().items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        snapshot = {
            "model": self.model,
            "turns": self._turn,
            "usage": {
                "prompt_tokens": self._total_usage.prompt_tokens,
                "completion_tokens": self._total_usage.completion_tokens,
                "total_tokens": self._total_usage.total,
            },
            "metrics": metric_values,
            "programmatic_tool_call_stats": direct_tool_stats.merge(
                child_tool_stats
            ).to_dict(),
            "supervisor": {
                "subagent_calls": self._supervisor.total_calls
                if self._supervisor is not None
                else 0,
                "active_subagent_calls": self._supervisor.active_calls
                if self._supervisor is not None
                else 0,
            },
            "limits": {
                "max_depth": self.runtime_config.policy.max_depth,
                "max_concurrent_subagents": self.runtime_config.policy.max_concurrent_subagents,
                "max_subagent_calls": self.runtime_config.policy.max_subagent_calls,
                "max_tokens": self.runtime_config.policy.max_tokens,
                "compaction": self.compaction,
                "summarize_at_tokens": self.summarize_at_tokens,
                "summary_budget_tokens": self.summary_budget_tokens,
                "max_compactions": self.runtime_config.policy.max_compactions,
                "max_compaction_attempts": self.max_compaction_attempts,
                "allow_git": self.runtime_config.policy.allow_git,
                "network_guidance": self.runtime_config.policy.network_guidance,
            },
            "semantic_edges": self._semantic_edges.snapshot(),
        }
        return snapshot

    def _kernel_session_dir(self) -> str:
        """The session directory as the kernel sees it: in split execution, the
        worker's, since the harness's own is on another machine."""
        return getattr(self._repl, "session_dir", None) or str(self.session.dir)

    def _load_system_prompt(self, active_tools: list[BuiltinTool]) -> str:
        return build_system_prompt(
            self.cwd,
            discover_skills(self.session.dir),
            depth=self.depth,
            session_dir=self._kernel_session_dir(),
            allow_recursion=self.depth < self.max_depth,
            delegation_prompt=self.runtime_config.policy.delegation_prompt,
            allow_git=self.allow_git,
            vision=self.vision,
            network_guidance=self.network_guidance,
            active_tools=active_tools,
            shell_skills=get_installed_skills(),
            skill_docs=discover_skill_docs(SKILLS_DIR) if SKILLS_DIR else [],
            mcp_servers=self._supervisor.mcp_server_summaries()
            if self._supervisor
            else None,
            task_instructions=Path(self.system_prompt_path).read_text()
            if self.system_prompt_path
            else None,
            extra_instructions=self.append_to_system_prompt,
            agent_info=self._supervisor.agent_context(self._invocation_id)
            if self._supervisor
            else None,
        )

    def _tool_context(self, messages: list[dict]) -> ToolContext:
        repl = self._repl if isinstance(self._repl, IPythonREPL) else None
        return ToolContext(
            messages=messages,
            metrics=self._metrics,
            total_usage=self._total_usage,
            last_prompt_tokens=self._last_prompt_tokens,
            exec_timeout=self.exec_timeout,
            allow_git=self.allow_git,
            repl=self._repl,
            state=self._tool_state,
            cwd=self.cwd,
            # A shell command stops with a cancelled turn.
            interrupt_event=repl._interrupt_requested if repl else None,
        )


def _count_messages_chars(messages: list[dict]) -> int:
    """Sum the content-char length across ``messages`` (text + tool-call args).

    Used as a rough "how much was dropped" metric on compaction. Tool-call
    argument strings are counted since they consume context just like
    message content does.
    """
    total = 0
    for message in messages:
        total += _content_chars(message.get("content"))
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                total += _tool_call_chars(tc)
    return total


def _content_chars(content) -> int:
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(_content_chars(item) for item in content)
    if isinstance(content, dict):
        total = 0
        for field_name in ("text", "input_text", "output_text"):
            value = content.get(field_name)
            if isinstance(value, str):
                total += len(value)
        nested = content.get("content")
        if nested is not None:
            total += _content_chars(nested)
        return total
    return 0


def _tool_call_chars(tool_call) -> int:
    if isinstance(tool_call, dict):
        function = tool_call.get("function")
    else:
        function = getattr(tool_call, "function", None)
    if function is None:
        return 0
    if isinstance(function, dict):
        name = function.get("name")
        arguments = function.get("arguments")
    else:
        name = getattr(function, "name", None)
        arguments = getattr(function, "arguments", None)
    total = 0
    if isinstance(name, str):
        total += len(name)
    if isinstance(arguments, str):
        total += len(arguments)
    return total
