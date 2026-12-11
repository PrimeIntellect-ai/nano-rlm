"""Kernel-agnostic rich display bridge (works in both CPythonREPL and IPythonREPL)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_Emitter = Callable[[dict[str, Any], dict[str, Any] | None], None]
_emitter: _Emitter | None = None


def set_emitter(fn: _Emitter | None) -> None:
    """Register the active kernel display sink (used by CPythonREPL worker)."""
    global _emitter
    _emitter = fn


def emit(data: dict[str, Any], *, metadata: dict[str, Any] | None = None) -> None:
    """Emit a MIME display bundle to the active REPL without importing IPython in CPython mode."""
    if _emitter is not None:
        _emitter(data, metadata)
        return
    from IPython.display import display

    display(data, metadata=metadata, raw=True)
