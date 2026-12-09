"""Tests for democratic multi-agent governance primitives on SharedBoard and PopulationPolicy."""

from __future__ import annotations

from pathlib import Path

import pytest

from rlm.broker import parse_request
from rlm.config import GovernancePolicy, PopulationPolicy
from rlm.prompt import _population_prompt
from rlm.shared_board import SharedBoard


def test_claims_atomic_expiry_and_conflict_tracking(tmp_path: Path) -> None:
    board = SharedBoard(tmp_path / "board.md")
    t0 = 1000.0

    r1 = board.claim("agent-1", "src/auth.py", ttl_s=60.0, note="fix token check", now=t0)
    assert r1["acquired"] is True
    assert r1["renewed"] is False

    # Contending peer fails and increments conflict counter
    r2 = board.claim("agent-2", "src/auth.py", ttl_s=60.0, note="also editing", now=t0 + 10.0)
    assert r2["acquired"] is False
    assert r2["claim"]["owner"] == "agent-1"

    # Non-owner cannot release
    rel_bad = board.release("agent-2", "src/auth.py", now=t0 + 15.0)
    assert rel_bad["released"] is False

    # Owner renews without incrementing claims_acquired
    ren = board.claim("agent-1", "src/auth.py", ttl_s=120.0, note="still working", now=t0 + 20.0)
    assert ren["acquired"] is True
    assert ren["renewed"] is True

    # After expiry, agent-2 acquires cleanly
    r3 = board.claim("agent-2", "src/auth.py", ttl_s=60.0, note="takeover after ttl", now=t0 + 200.0)
    assert r3["acquired"] is True
    assert r3["claim"]["owner"] == "agent-2"

    # Owner releases cleanly
    rel_ok = board.release("agent-2", "src/auth.py", now=t0 + 210.0)
    assert rel_ok["released"] is True

    summary = board.governance_summary(now=t0 + 215.0)
    assert summary["claims_acquired"] == 2
    assert summary["claim_conflicts"] == 1
    assert summary["claims_released"] == 1
    assert summary["active_claims"] == 0


def test_voting_quorum_revote_and_ties(tmp_path: Path) -> None:
    board = SharedBoard(tmp_path / "board.md", default_quorum=2)

    v1 = board.vote("agent-1", "done", "approve", rationale="all unit tests pass")
    assert v1["total_voters"] == 1
    assert v1["quorum_met"] is False
    assert v1["leader"] == "approve"
    assert v1["tied"] is False

    # Tie at quorum
    v2 = board.vote("agent-2", "done", "reject", rationale="edge case fails")
    assert v2["total_voters"] == 2
    assert v2["quorum_met"] is True
    assert v2["tied"] is True
    assert v2["leader"] is None

    # Re-vote breaks tie cleanly (one vote per agent)
    v3 = board.vote("agent-2", "done", "approve", rationale="verified fix")
    assert v3["total_voters"] == 2
    assert v3["counts"] == {"approve": 2}
    assert v3["leader"] == "approve"
    assert v3["tied"] is False
    assert v3["quorum_met"] is True

    summary = board.governance_summary()
    assert summary["proposals_total"] == 1
    assert summary["votes_total"] == 3
    assert summary["quorum_passed_proposals"] == 1


def test_posts_keyed_upsert_rule_cap_and_evidence_only(tmp_path: Path) -> None:
    board = SharedBoard(tmp_path / "board.md", max_rules=2, evidence_only_posts=True)

    # Disallowed opinion topic rejected in evidence_only_posts mode
    with pytest.raises(ValueError, match="evidence_only_posts"):
        board.post("agent-1", "chat", "I guess it works")

    p1 = board.post("agent-1", "evidence", "pytest tests/auth: 14 passed", key="auth-tests")
    assert p1["updated"] is False
    assert p1["post"]["seq"] == 1

    # Keyed upsert advances seq
    p2 = board.post("agent-2", "evidence", "pytest tests/auth: 15 passed", key="auth-tests")
    assert p2["updated"] is True
    assert p2["post"]["seq"] == 2

    page = board.read_posts(topic="evidence", since_seq=1)
    assert len(page["posts"]) == 1
    assert page["posts"][0]["message"] == "pytest tests/auth: 15 passed"

    # Rule proliferation cap enforced, while keyed updates succeed
    board.post("agent-1", "rule", "Always run pytest before voting done", key="r1")
    board.post("agent-2", "rule", "Claim files before editing", key="r2")
    with pytest.raises(ValueError, match="rule_cap_reached"):
        board.post("agent-3", "rule", "Third redundant rule", key="r3")
    # Updating existing rule key r2 works under the cap
    r2_upd = board.post("agent-2", "rule", "Claim files with 300s TTL before editing", key="r2")
    assert r2_upd["updated"] is True

    summary = board.governance_summary()
    assert summary["rules_active"] == 2
    assert summary["rule_cap_rejections"] == 1


def test_broker_schemas_and_democratic_prompt() -> None:
    req = parse_request(
        {
            "op": "board.claim",
            "capability": "tok",
            "scope_id": "s1",
            "key": "mod_a",
            "ttl_s": 120.0,
            "note": "refactor",
        }
    )
    assert req["op"] == "board.claim"

    req_vote = parse_request(
        {
            "op": "board.vote",
            "capability": "tok",
            "scope_id": "s1",
            "proposal_id": "done",
            "choice": "approve",
            "rationale": "green",
        }
    )
    assert req_vote["op"] == "board.vote"

    pol = PopulationPolicy(
        founders=3,
        governance=GovernancePolicy(
            mode="democratic",
            quorum=2,
            max_rules=5,
            evidence_only_posts=True,
            require_quorum_for_submit=True,
        ),
    )
    pop_ctx = {
        "founder": True,
        "spawned_by": None,
        "task": "Fix bug",
        "drafts": "/tmp/drafts",
        "job_hold_seconds": 60,
        "max_total_tokens": 100_000,
        **pol.model_dump(),
    }
    prompt_txt = _population_prompt("agent-1", pop_ctx, beholden=False)
    assert "Democratic governance on the shared board" in prompt_txt
    assert "rlm.board.claim" in prompt_txt
    assert "rlm.board.vote" in prompt_txt
    assert "quorum (2 votes" in prompt_txt
