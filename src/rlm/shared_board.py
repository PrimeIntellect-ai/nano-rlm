"""The population's shared Markdown board, owned by the supervisor.

Every method runs synchronously on the supervisor's event loop, so each operation
observes and replaces one consistent revision. Writes are atomic file replacements,
journaled with their author, and deduplicated by the caller's request ID.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

INITIAL_BOARD = """# Shared board

Shared by every agent in this episode. Record plans, claims, findings and open
questions here; read the latest revision before editing.
"""
MAX_CHUNK_BYTES = 65_536
MAX_BOARD_BYTES = 16 * 1024 * 1024
MAX_READ_LINES = 1000
MAX_SEARCH_MATCHES = 100
MAX_POSTS_READ_LIMIT = 500
MAX_POSTS_RETAINED = 2000
MAX_PROPOSALS_RETAINED = 256
MAX_VOTERS_PER_PROPOSAL = 256
EVIDENCE_ONLY_TOPICS = frozenset({"evidence", "proposal", "rule"})


class BoardConflict(RuntimeError):
    pass


class SharedBoard:
    def __init__(
        self,
        path: Path,
        *,
        max_rules: int | None = None,
        evidence_only_posts: bool = False,
        default_quorum: int | None = None,
    ) -> None:
        self.path = path
        self.journal = path.with_suffix(".jsonl")
        self.governance_journal = path.with_name(f"{path.stem}_governance.jsonl")
        self.revision = 0
        self.text = INITIAL_BOARD
        self.writes = 0
        self._receipts: dict[tuple[str, str], tuple[str, dict]] = {}
        # Structured governance state (consistent with prime-agent rlm.board)
        self._max_rules = max_rules
        self._evidence_only_posts = evidence_only_posts
        self._default_quorum = default_quorum
        self._post_seq = 0
        self._posts: list[dict] = []
        self._claims: dict[str, dict] = {}
        self._votes: dict[str, dict[str, dict]] = {}
        self._proposal_order: list[str] = []
        self._gov_counters = {
            "posts_total": 0,
            "claims_acquired": 0,
            "claim_conflicts": 0,
            "claims_released": 0,
            "votes_total": 0,
            "rule_cap_rejections": 0,
        }
        self._write(INITIAL_BOARD)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()

    def _write(self, text: str) -> None:
        tmp = self.path.with_name(f".{self.path.name}.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, self.path)

    def _check_revision(self, revision: int | None) -> None:
        if revision is not None and revision != self.revision:
            raise BoardConflict(
                f"board_conflict: you read revision {revision}, the board is at "
                f"revision {self.revision}; read it again"
            )

    def read(
        self, start_line: int = 1, max_lines: int = 200, revision: int | None = None
    ) -> dict:
        self._check_revision(revision)
        lines = self.text.splitlines()
        max_lines = min(max_lines, MAX_READ_LINES)
        start = max(start_line, 1) - 1
        page = lines[start : start + max_lines]
        return {
            "text": "\n".join(page),
            "start_line": start + 1,
            "end_line": start + len(page),
            "total_lines": len(lines),
            "truncated": start + len(page) < len(lines),
            "revision": self.revision,
            "sha256": self.sha256,
        }

    def search(self, query: str, limit: int = 20) -> dict:
        matches = [
            {"line": number, "text": line}
            for number, line in enumerate(self.text.splitlines(), start=1)
            if query in line
        ]
        limit = min(limit, MAX_SEARCH_MATCHES)
        return {
            "matches": matches[:limit],
            "total_matches": len(matches),
            "revision": self.revision,
        }

    def append(self, author: str, text: str, request_id: str | None = None) -> dict:
        def apply() -> str:
            chunk = text if text.endswith("\n") else text + "\n"
            if len(chunk.encode()) > MAX_CHUNK_BYTES:
                raise ValueError(
                    f"board appends are limited to {MAX_CHUNK_BYTES} bytes"
                )
            separator = "" if self.text.endswith("\n") else "\n"
            return self.text + separator + chunk

        return self._commit(author, "append", {"text": text}, request_id, None, apply)

    def edit(
        self,
        author: str,
        old: str,
        new: str,
        expected_revision: int,
        request_id: str | None = None,
    ) -> dict:
        def apply() -> str:
            if not old:
                raise ValueError("old must be non-empty")
            count = self.text.count(old)
            if count != 1:
                raise ValueError(
                    f"old must occur exactly once on the board; it occurs {count} times"
                )
            return self.text.replace(old, new, 1)

        return self._commit(
            author,
            "edit",
            {"old": old, "new": new, "expected_revision": expected_revision},
            request_id,
            expected_revision,
            apply,
        )

    def _commit(
        self, author, op, arguments, request_id, expected_revision, apply
    ) -> dict:
        fingerprint = hashlib.sha256(
            json.dumps([op, arguments], sort_keys=True).encode()
        ).hexdigest()
        key = (author, request_id) if request_id else None
        if key in self._receipts:
            previous, receipt = self._receipts[key]
            if previous != fingerprint:
                raise ValueError(
                    "request_id was already used for a different board write"
                )
            return receipt
        self._check_revision(expected_revision)
        before = self.sha256
        text = apply()
        if len(text.encode()) > MAX_BOARD_BYTES:
            raise ValueError(f"the board is limited to {MAX_BOARD_BYTES} bytes")
        self._write(text)
        self.text = text
        self.revision += 1
        self.writes += 1
        receipt = {"revision": self.revision, "sha256": self.sha256, "bytes": len(text)}
        with self.journal.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "revision": self.revision,
                        "author": author,
                        "op": op,
                        "request_id": request_id,
                        "before_sha256": before,
                        "after_sha256": receipt["sha256"],
                        "timestamp": time.time(),
                        **arguments,
                    }
                )
                + "\n"
            )
        if key is not None:
            self._receipts[key] = (fingerprint, receipt)
        return receipt

    def _record_gov(self, op: str, author: str, payload: dict) -> None:
        with self.governance_journal.open("a", encoding="utf-8") as stream:
            stream.write(
                json.dumps(
                    {
                        "op": op,
                        "author": author,
                        "timestamp": time.time(),
                        **payload,
                    }
                )
                + "\n"
            )

    def post(
        self,
        author: str,
        topic: str,
        message: str,
        *,
        key: str | None = None,
        metadata: dict | None = None,
    ) -> dict:
        topic = topic.strip()
        if not topic:
            raise ValueError("topic must not be empty")
        if not message.strip():
            raise ValueError("message must not be empty")
        if len(message.encode()) > MAX_CHUNK_BYTES:
            raise ValueError(f"board posts are limited to {MAX_CHUNK_BYTES} bytes")
        if self._evidence_only_posts and topic not in EVIDENCE_ONLY_TOPICS:
            raise ValueError(
                f"evidence_only_posts is active: topic must be one of "
                f"{sorted(EVIDENCE_ONLY_TOPICS)}, got {topic!r}"
            )
        existing_idx = None
        if key is not None:
            key = key.strip()
            if not key:
                raise ValueError("key must not be empty")
            for idx, entry in enumerate(self._posts):
                if entry["topic"] == topic and entry.get("key") == key:
                    existing_idx = idx
                    break
        if (
            topic == "rule"
            and existing_idx is None
            and self._max_rules is not None
            and sum(1 for p in self._posts if p["topic"] == "rule") >= self._max_rules
        ):
            self._gov_counters["rule_cap_rejections"] += 1
            raise ValueError(
                f"rule_cap_reached: at most {self._max_rules} active rules are allowed; "
                "update an existing rule by key instead of adding a new one"
            )
        self._post_seq += 1
        now_ms = int(time.time() * 1000)
        updated = existing_idx is not None
        prev_meta = self._posts[existing_idx].get("metadata") if updated else None
        stored_meta = metadata if metadata is not None else prev_meta
        entry = {
            "seq": self._post_seq,
            "topic": topic,
            "key": key,
            "message": message,
            "author": author,
            "created_at_ms": now_ms,
        }
        if stored_meta is not None:
            entry["metadata"] = stored_meta
        if updated:
            self._posts.pop(existing_idx)
        self._posts.append(entry)
        if len(self._posts) > MAX_POSTS_RETAINED:
            self._posts = self._posts[-MAX_POSTS_RETAINED:]
        self._gov_counters["posts_total"] += 1
        self._record_gov("post", author, {"post": entry, "updated": updated})
        return {"post": dict(entry), "updated": updated, "latest_seq": self._post_seq}

    def read_posts(
        self,
        topic: str | None = None,
        *,
        since_seq: int = 0,
        limit: int = 100,
    ) -> dict:
        limit = min(max(limit, 1), MAX_POSTS_READ_LIMIT)
        matched = [
            dict(p)
            for p in self._posts
            if p["seq"] > since_seq and (topic is None or p["topic"] == topic)
        ]
        return {"posts": matched[:limit], "latest_seq": self._post_seq}

    def claim(
        self,
        author: str,
        key: str,
        *,
        ttl_s: float = 300.0,
        note: str = "",
        now: float | None = None,
    ) -> dict:
        key = key.strip()
        if not key:
            raise ValueError("claim key must not be empty")
        if ttl_s <= 0:
            raise ValueError("ttl_s must be positive")
        ts = time.time() if now is None else now
        existing = self._claims.get(key)
        if existing is not None and existing["expires_at"] > ts and existing["owner"] != author:
            self._gov_counters["claim_conflicts"] += 1
            self._record_gov("claim_conflict", author, {"key": key, "owner": existing["owner"]})
            return {"acquired": False, "claim": dict(existing)}
        renewed = existing is not None and existing["owner"] == author and existing["expires_at"] > ts
        record = {
            "key": key,
            "owner": author,
            "note": note,
            "acquired_at": existing["acquired_at"] if renewed else ts,
            "expires_at": ts + ttl_s,
            "ttl_s": ttl_s,
        }
        self._claims[key] = record
        if not renewed:
            self._gov_counters["claims_acquired"] += 1
        self._record_gov("claim", author, {"claim": record, "renewed": renewed})
        return {"acquired": True, "renewed": renewed, "claim": dict(record)}

    def release(self, author: str, key: str, *, now: float | None = None) -> dict:
        key = key.strip()
        ts = time.time() if now is None else now
        existing = self._claims.get(key)
        if existing is None or existing["expires_at"] <= ts:
            self._claims.pop(key, None)
            return {"released": False}
        if existing["owner"] != author:
            return {"released": False, "owner": existing["owner"]}
        del self._claims[key]
        self._gov_counters["claims_released"] += 1
        self._record_gov("release", author, {"key": key})
        return {"released": True}

    def list_claims(self, *, include_expired: bool = False, now: float | None = None) -> dict:
        ts = time.time() if now is None else now
        rows = [
            dict(c)
            for c in self._claims.values()
            if include_expired or c["expires_at"] > ts
        ]
        return {"claims": rows}

    def vote(
        self,
        author: str,
        proposal_id: str,
        choice: str,
        *,
        rationale: str = "",
        quorum: int | None = None,
    ) -> dict:
        proposal_id = proposal_id.strip()
        choice = choice.strip()
        if not proposal_id or not choice:
            raise ValueError("proposal_id and choice must not be empty")
        voters = self._votes.get(proposal_id)
        if voters is None:
            if len(self._proposal_order) >= MAX_PROPOSALS_RETAINED:
                evicted = self._proposal_order.pop(0)
                self._votes.pop(evicted, None)
            voters = {}
            self._votes[proposal_id] = voters
            self._proposal_order.append(proposal_id)
        else:
            if proposal_id in self._proposal_order:
                self._proposal_order.remove(proposal_id)
            self._proposal_order.append(proposal_id)
        if author not in voters and len(voters) >= MAX_VOTERS_PER_PROPOSAL:
            raise ValueError(f"proposal {proposal_id!r} reached max voters ({MAX_VOTERS_PER_PROPOSAL})")
        record = {
            "voter": author,
            "choice": choice,
            "rationale": rationale,
            "voted_at": time.time(),
        }
        voters[author] = record
        self._gov_counters["votes_total"] += 1
        self._record_gov("vote", author, {"proposal_id": proposal_id, "vote": record})
        result = self.tally(proposal_id, quorum=quorum)
        result["vote"] = dict(record)
        return result

    def tally(self, proposal_id: str, *, quorum: int | None = None) -> dict:
        proposal_id = proposal_id.strip()
        if not proposal_id:
            raise ValueError("proposal_id must not be empty")
        voters = self._votes.get(proposal_id, {})
        counts: dict[str, int] = {}
        for v in voters.values():
            counts[v["choice"]] = counts.get(v["choice"], 0) + 1
        total = len(voters)
        eff_quorum = quorum if quorum is not None else self._default_quorum
        quorum_met = (total >= eff_quorum) if eff_quorum is not None else (total > 0)
        leader = None
        tied = False
        if counts:
            top = max(counts.values())
            winners = [c for c, n in counts.items() if n == top]
            if len(winners) == 1:
                leader = winners[0]
            else:
                tied = True
        return {
            "proposal_id": proposal_id,
            "counts": counts,
            "total_voters": total,
            "quorum": eff_quorum,
            "quorum_met": quorum_met,
            "leader": leader,
            "tied": tied,
            "votes": [dict(v) for v in voters.values()],
        }

    def governance_summary(self, *, now: float | None = None) -> dict:
        ts = time.time() if now is None else now
        by_topic: dict[str, int] = {}
        for p in self._posts:
            by_topic[p["topic"]] = by_topic.get(p["topic"], 0) + 1
        active_claims = sum(1 for c in self._claims.values() if c["expires_at"] > ts)
        quorum_passed = sum(
            1
            for pid in self._votes
            if self.tally(pid)["quorum_met"] and self.tally(pid)["leader"] is not None
        )
        return {
            **self._gov_counters,
            "posts_by_topic": by_topic,
            "rules_active": by_topic.get("rule", 0),
            "active_claims": active_claims,
            "proposals_total": len(self._votes),
            "quorum_passed_proposals": quorum_passed,
        }
