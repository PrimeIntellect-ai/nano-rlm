"""The population's shared Markdown board, through the supervisor."""

from rlm import broker


async def read(
    start_line: int = 1, max_lines: int = 200, revision: int | None = None
) -> dict:
    """Read up to max_lines lines from start_line (1-based).

    Returns "text", "start_line", "end_line", "total_lines", "truncated", "revision" and
    "sha256". Pass the revision of an earlier page to page through one consistent
    snapshot; a changed board then raises board_conflict."""
    return await broker.agent_request(
        "board.read", start_line=start_line, max_lines=max_lines, revision=revision
    )


async def search(query: str, limit: int = 20) -> dict:
    """Find board lines containing query: "matches" (line numbers and text),
    "total_matches" and the "revision" searched."""
    return await broker.agent_request("board.search", query=query, limit=limit)


async def append(text: str, *, request_id: str | None = None) -> dict:
    """Append a chunk to the latest board; returns the new "revision".

    Retrying with the same request_id does not append twice."""
    return await broker.agent_request("board.append", text=text, request_id=request_id)


async def edit(
    old: str, new: str, *, expected_revision: int, request_id: str | None = None
) -> dict:
    """Replace the single occurrence of old with new ("" deletes it), only if the board
    is still at expected_revision. Raises board_conflict when it changed since: read it
    again and reconcile."""
    return await broker.agent_request(
        "board.edit",
        old=old,
        new=new,
        expected_revision=expected_revision,
        request_id=request_id,
    )


async def post(
    topic: str,
    message: str,
    *,
    key: str | None = None,
    metadata: dict | None = None,
) -> dict:
    """Post a structured message to the shared board under ``topic``.

    A matching ``key`` in the same ``topic`` updates the entry in place with a fresh
    ``seq``. Use ``topic="evidence"`` for raw verified facts, ``topic="proposal"`` for
    proposals, and ``topic="rule"`` for shared team rules."""
    return await broker.agent_request(
        "board.post", topic=topic, message=message, key=key, metadata=metadata
    )


async def read_posts(
    topic: str | None = None, *, since_seq: int = 0, limit: int = 100
) -> dict:
    """Read structured board posts in ``seq`` order (``since_seq`` is exclusive)."""
    return await broker.agent_request(
        "board.read_posts", topic=topic, since_seq=since_seq, limit=limit
    )


async def claim(key: str, *, ttl_s: float = 300.0, note: str = "") -> dict:
    """Atomically claim ``key`` with an expiring lease (seconds).

    Acquires when free or expired, renews your own lease, or returns
    ``{"acquired": False, "claim": ...}`` when another agent holds it."""
    return await broker.agent_request(
        "board.claim", key=key, ttl_s=float(ttl_s), note=note
    )


async def release(key: str) -> dict:
    """Release your own claim on ``key``; another agent's claim is never released."""
    return await broker.agent_request("board.release", key=key)


async def claims(*, include_expired: bool = False) -> dict:
    """List current claims on the shared board."""
    return await broker.agent_request("board.claims", include_expired=include_expired)


async def vote(proposal_id: str, choice: str, *, rationale: str = "") -> dict:
    """Cast or update your vote on ``proposal_id`` (one vote per agent per proposal)."""
    return await broker.agent_request(
        "board.vote", proposal_id=proposal_id, choice=choice, rationale=rationale
    )


async def tally(proposal_id: str, *, quorum: int | None = None) -> dict:
    """Read live vote counts, ``quorum_met``, ``leader``, and ``tied`` for a proposal."""
    return await broker.agent_request(
        "board.tally", proposal_id=proposal_id, quorum=quorum
    )
