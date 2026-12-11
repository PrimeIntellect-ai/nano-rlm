"""rlm — A minimalistic CLI agent for true recursion."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlm import agent, hints, inbox, services, shell, watch
from rlm.history import History, history

if TYPE_CHECKING:
    from rlm.config import (
        ExecutionPolicy,
        InvocationContext,
        ProviderConfig,
        RuntimeConfig,
    )
    from rlm.engine import RLMEngine
    from rlm.types import RLMMetrics, RLMResult

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ExecutionPolicy": ("rlm.config", "ExecutionPolicy"),
    "InvocationContext": ("rlm.config", "InvocationContext"),
    "ProviderConfig": ("rlm.config", "ProviderConfig"),
    "RuntimeConfig": ("rlm.config", "RuntimeConfig"),
    "RLMEngine": ("rlm.engine", "RLMEngine"),
    "RLMMetrics": ("rlm.types", "RLMMetrics"),
    "RLMResult": ("rlm.types", "RLMResult"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'rlm' has no attribute {name!r}")
    mod_name, attr_name = target
    mod = __import__(mod_name, fromlist=[attr_name])
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


__all__ = [
    "agent",
    "hints",
    "inbox",
    "services",
    "shell",
    "watch",
    "history",
    "History",
    "ExecutionPolicy",
    "InvocationContext",
    "ProviderConfig",
    "RLMEngine",
    "RLMMetrics",
    "RLMResult",
    "RuntimeConfig",
]
