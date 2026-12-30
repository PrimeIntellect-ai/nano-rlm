"""Validated runtime configuration for RLM engines.

Configuration enters an rlm process exactly once, through the versioned ACP
runtime contract (``ai.prime.rlm/runtime-v1``); recursive children inherit it
in-memory via ``model_copy``. There is no environment-variable resolution.
"""

from __future__ import annotations

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from rlm.network import NetworkBlocklist
from rlm.semantic import ACP_EXTENSION_HEADER_NAMES
from rlm.skills.search import SearchProvider


class _ConfigModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid", frozen=True, strict=True, hide_input_in_errors=True
    )


class ProviderConfig(_ConfigModel):
    """Credentials and transport options for one inference provider."""

    base_url: str | None
    api_key: str = Field(min_length=1, repr=False)
    headers: dict[str, str] = Field(default_factory=dict, repr=False)
    max_retries: int = Field(default=5, ge=0)

    @field_validator("headers")
    @classmethod
    def _reserve_transport_headers(cls, headers: dict[str, str]) -> dict[str, str]:
        reserved_names = {
            "idempotency-key",
            "x-stainless-retry-count",
            *(header.lower() for header in ACP_EXTENSION_HEADER_NAMES),
        }
        reserved = sorted(name for name in headers if name.lower() in reserved_names)
        if reserved:
            raise ValueError(f"provider headers contain reserved names: {reserved}")
        return headers


class InvocationContext(_ConfigModel):
    """Trusted identity of one engine within a recursive session tree."""

    depth: int = Field(default=0, ge=0)

    def child(self) -> InvocationContext:
        return InvocationContext(depth=self.depth + 1)


class ExecutionPolicy(_ConfigModel):
    """Resource and context-management policy for one RLM engine."""

    training_mode: bool = False
    """Use one compaction attempt and disable automatic continuation nudges and hints."""

    max_depth: int = Field(default=1, ge=0)
    delegation_prompt: bool = False
    """Append the delegation guidance (when to spawn, how to brief, watch, collect and
    reconcile children) to the system prompt of every agent that can still delegate."""
    max_total_turns: int | None = Field(default=None, gt=0)
    """Tree-total turn budget (one turn = one work-loop model call, any engine; compaction
    calls don't count). Once reached, every engine stops before its next model call
    (stop_reason=max_total_turns). None = uncapped."""
    max_total_tokens: int | None = Field(default=1_000_000, gt=0)
    """Tree-total budget of NEW tokens across the whole recursive session tree, live: each
    model call contributes its completion plus uncached prompt tokens (the cached context
    prefix re-billed every call is not new work). Once reached, every engine stops before
    its next model call (stop_reason=max_total_tokens) and no further sub-agents are
    spawned. This budget is the default terminator (compaction never runs out of context,
    so without it a stuck session would run forever). None = unbounded."""
    max_tool_output_bytes: int | None = Field(default=None, gt=0)
    """Byte budget for a single tool result entering the conversation (middle truncation,
    head + tail, with a warning naming the original size). None = the built-in 20KB
    default; an explicit value overrides it in either direction."""
    exec_timeout: int = Field(default=300, gt=0)
    max_tokens: int | None = Field(default=None, gt=0)
    compaction: bool = True
    """Compact the context once it outgrows ``summarize_at_tokens`` (and recover from
    provider context-overflow errors by checkpointing). On by default; set False to
    let an overflowing session fail instead."""
    summarize_at_tokens: int | None = Field(default=None, gt=0)
    """Compaction threshold. None = derive it from the provider's advertised context
    window (the summary budget plus 8k tokens of headroom); when the provider
    advertises no window, compaction stays overflow-reactive only."""
    summary_budget_tokens: int = Field(default=24_576, gt=0)
    """Longest accepted summary reply, reasoning included; a longer one is an unusable
    attempt. A summary request that would leave less of the advertised context window
    is trimmed first. Capped at half a known context window to leave room for the
    retained input."""
    max_compactions: int | None = Field(default=None, gt=0)
    """Compactions per session before the engine stops compacting. None (default) =
    unlimited: every compaction cycle itself spends new tokens, so ``max_total_tokens``
    still bounds the session."""
    max_compaction_attempts: int = Field(default=5, gt=0)
    """Summary-generation attempts within one compaction cycle. Training mode uses one."""
    max_concurrent_subagents: int = Field(default=4, gt=0)
    """Concurrent inference calls across the tree, including root and compaction calls.
    Queued calls prioritize shallower agents, FIFO within each depth. Tools run freely.
    """
    max_subagent_calls: int | None = Field(default=None, gt=0)
    """Tree-total cap on sub-agent spawns. None (default) = uncapped; ``max_total_tokens``
    still bounds the tree."""
    allow_git: bool = False
    vision: bool = False
    """The model reads images: images shown by a tool call (``attach_image(path, ...)``, image
    display output, MCP image blocks) appear in its tool result as image content parts. Off: the result keeps only a text pointer per image."""

    network_guidance: bool = True
    """Include prompt guidance that assumes outbound network access (installing extra
    kernel packages, the online-solutions clause of the Git guard). Disable it for
    boxes with no network."""


class TcpExecutionConfig(_ConfigModel):
    """Authenticated worker endpoint on a trusted private network."""

    host: str = Field(min_length=1)
    port: int = Field(gt=0, le=65535)
    token: str = Field(min_length=32, repr=False)


class ExecutionGateConfig(_ConfigModel):
    """Trusted authorization endpoint, kept outside the workspace."""

    url: str = Field(repr=False)
    token: str = Field(pattern=r"^[!-~]+$", repr=False)

    @field_validator("url")
    @classmethod
    def _validate_endpoint(cls, url: str) -> str:
        endpoint = AnyHttpUrl(url)
        if endpoint.username or endpoint.password:
            raise ValueError("execution_gate.url must not contain credentials")
        return str(endpoint)


class RuntimeConfig(_ConfigModel):
    """Configuration resolved once at an RLM process boundary."""

    model: str = Field(min_length=1)
    provider: ProviderConfig
    invocation: InvocationContext
    policy: ExecutionPolicy
    system_prompt_path: str | None = None
    append_to_system_prompt: str | None = None
    subagent_append_to_system_prompt: str | None = None
    leaf_append_to_system_prompt: str | None = None
    skills: tuple[str, ...] = ()
    builtin_tools: tuple[str, ...] | None = None
    """Builtin tool set for every engine in the tree; None = the registry default
    (`ipython` alone). Validated against the registry when the engine starts."""
    kernel_env: tuple[tuple[str, str], ...] = Field(default=(), repr=False)
    execution_cwd: str | None = None
    execution_command: tuple[str, ...] | None = None
    """Trusted argv launching an rlm.execution worker in the task environment."""
    execution_tcp: TcpExecutionConfig | None = None
    execution_gate: ExecutionGateConfig | None = None
    search_api_key: str | None = Field(default=None, repr=False)
    search_provider: SearchProvider = "serper"
    """Backend of the ``search`` skill; ``search_api_key`` is this provider's key."""
    network_block: NetworkBlocklist = ()
    """Search-result destination rules shared by every agent in the session tree."""

    @model_validator(mode="after")
    def _validate_execution(self):
        if self.execution_command is not None:
            if not self.execution_command or any(
                not arg for arg in self.execution_command
            ):
                raise ValueError("execution_command must contain nonempty arguments")
            if self.execution_tcp is not None:
                raise ValueError("choose execution_command or execution_tcp")
        if self.execution_gate is not None and not self.split_execution:
            raise ValueError("execution_gate requires split execution")
        return self

    @property
    def split_execution(self) -> bool:
        return self.execution_command is not None or self.execution_tcp is not None

    @property
    def resolved_append_to_system_prompt(self) -> str | None:
        """The append for this engine's role in the session tree.

        root (depth 0)                            -> append_to_system_prompt
        node (depth >= 1, can still recurse)      -> subagent_append_to_system_prompt
        leaf (depth == max_depth, cannot recurse) -> leaf_append_to_system_prompt

        Unset tiers fall back in order: leaf -> subagent -> root.
        """
        if self.invocation.depth == 0:
            return self.append_to_system_prompt
        if (
            self.invocation.depth >= self.policy.max_depth
            and self.leaf_append_to_system_prompt is not None
        ):
            return self.leaf_append_to_system_prompt
        if self.subagent_append_to_system_prompt is not None:
            return self.subagent_append_to_system_prompt
        return self.append_to_system_prompt
