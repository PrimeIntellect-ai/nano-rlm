"""Builtin tools, uploaded-skill discovery, and REPL helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rlm.tools.discovery import get, search, servers

if TYPE_CHECKING:
    from rlm.tools.base import BuiltinTool, ToolContext, ToolOutcome
    from rlm.tools.cpython import CPythonREPL
    from rlm.tools.ipython import IPythonREPL
    from rlm.tools.registry import (
        get_active_builtin_tools,
        get_active_tools,
        get_builtin_tool,
    )
    from rlm.tools.skills import (
        SKILLS_DIR,
        SKILLS_ROOT,
        SkillDoc,
        discover_skill_docs,
        discover_skills,
        get_installed_skills,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BuiltinTool": ("rlm.tools.base", "BuiltinTool"),
    "ToolContext": ("rlm.tools.base", "ToolContext"),
    "ToolOutcome": ("rlm.tools.base", "ToolOutcome"),
    "CPythonREPL": ("rlm.tools.cpython", "CPythonREPL"),
    "IPythonREPL": ("rlm.tools.ipython", "IPythonREPL"),
    "get_active_builtin_tools": ("rlm.tools.registry", "get_active_builtin_tools"),
    "get_active_tools": ("rlm.tools.registry", "get_active_tools"),
    "get_builtin_tool": ("rlm.tools.registry", "get_builtin_tool"),
    "SKILLS_DIR": ("rlm.tools.skills", "SKILLS_DIR"),
    "SKILLS_ROOT": ("rlm.tools.skills", "SKILLS_ROOT"),
    "SkillDoc": ("rlm.tools.skills", "SkillDoc"),
    "discover_skill_docs": ("rlm.tools.skills", "discover_skill_docs"),
    "discover_skills": ("rlm.tools.skills", "discover_skills"),
    "get_installed_skills": ("rlm.tools.skills", "get_installed_skills"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module 'rlm.tools' has no attribute {name!r}")
    mod_name, attr_name = target
    mod = __import__(mod_name, fromlist=[attr_name])
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


__all__ = [
    "BuiltinTool",
    "CPythonREPL",
    "IPythonREPL",
    "SKILLS_DIR",
    "SkillDoc",
    "SKILLS_ROOT",
    "ToolContext",
    "ToolOutcome",
    "discover_skill_docs",
    "discover_skills",
    "get_active_builtin_tools",
    "get_active_tools",
    "get_builtin_tool",
    "get",
    "search",
    "servers",
    "get_installed_skills",
]
