"""Built-in ``edit`` skill — safe single-occurrence string replacement.

Enabled via ``RLM_SKILLS``; pre-imported into the IPython kernel so the agent calls
``await edit(path=..., old_str=..., new_str=...)``. Ported from the ``edit`` skill in
research-environments/rlm_swe.
"""

from __future__ import annotations

from pathlib import Path


def replace_once(text: str, old: str, new: str) -> tuple[int, str]:
    """The occurrences of ``old`` in ``text``, and ``text`` with the first replaced.

    ``text`` is read without newline translation. In a CRLF file, line breaks in ``old``
    and ``new`` are written as CRLF so the replacement matches and keeps the file's endings.
    """
    if "\r\n" in text and "\r\n" not in old:
        old, new = (v.replace("\r\n", "\n").replace("\n", "\r\n") for v in (old, new))
    return text.count(old), text.replace(old, new, 1)


async def run(path: str, old_str: str, new_str: str) -> str:
    """Replace a unique string in a file.

    Args:
        path: File path, relative to the working directory or absolute.
        old_str: Exact string to find; it must appear exactly once in the file.
        new_str: Replacement string.

    Returns:
        A confirmation message.
    """
    filepath = Path(path)
    if not filepath.is_absolute():
        filepath = Path.cwd() / filepath
    if not filepath.exists():
        raise FileNotFoundError(f"{path} not found")
    with filepath.open(newline="") as stream:
        content = stream.read()
    count, edited = replace_once(content, old_str, new_str)
    if count != 1:
        raise ValueError(f"old_str must appear exactly once in {path} (found {count})")
    with filepath.open("w", newline="") as stream:
        stream.write(edited)
    return f"Edited {path}"
