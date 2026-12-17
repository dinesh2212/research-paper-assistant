"""How a deep comparison that ran out of budget is reported."""

from typing import Any, cast
from uuid import uuid4

from research_paper_assistant.agent.graph import build_result
from research_paper_assistant.agent.schemas import Plan


def _stopped_state(stop_reason: str | None, claims: list[dict[str, Any]]) -> dict[str, Any]:
    plan = Plan(task="comparison", aspects=["method", "result"])
    return {
        "papers": [
            {"key": "P1", "id": str(uuid4()), "title": "Paper One"},
            {"key": "P2", "id": str(uuid4()), "title": "Paper Two"},
        ],
        "plan": plan.model_dump(),
        "evidence": [],
        "findings": {
            "P1": [{"aspect": "method", "text": "Uses retrieval.", "evidence": [1]}],
            "P2": [{"aspect": "result", "text": "Sharpe of 1.2.", "evidence": [2]}],
        },
        "claims": claims,
        "stop_reason": stop_reason,
    }


def test_run_stopped_before_checks_is_reported_as_stopped_not_as_a_verdict() -> None:
    result = build_result(cast(Any, _stopped_state("time budget reached", [])))
    assert result["status"] == "partial" and result["insufficient_evidence"]
    assert result["answer"].startswith("The run stopped early (time budget reached)")
    assert "do not provide enough evidence" not in result["answer"]
    assert result["unverified"] == [
        "Paper One — method: Uses retrieval. (not checked: time budget reached)",
        "Paper Two — result: Sharpe of 1.2. (not checked: time budget reached)",
    ]


def test_fully_checked_run_stays_insufficient_even_if_a_budget_ran_out() -> None:
    claims = [
        {
            "kind": "cell",
            "paper": "P1",
            "aspect": "method",
            "text": "Uses retrieval.",
            "evidence": [1],
            "label": "unsupported",
            "reason": "",
        },
        {
            "kind": "cell",
            "paper": "P2",
            "aspect": "result",
            "text": "Sharpe of 1.2.",
            "evidence": [2],
            "label": "unsupported",
            "reason": "",
        },
    ]
    result = build_result(cast(Any, _stopped_state("token budget reached", claims)))
    assert result["status"] == "insufficient_evidence"
    assert result["stop_reason"] == "token budget reached"
    assert not any("not checked" in item for item in result["unverified"])


def test_run_stopped_before_any_finding_is_also_reported_as_stopped() -> None:
    state = _stopped_state("token budget reached", [])
    state["findings"] = {}
    result = build_result(cast(Any, state))
    assert result["status"] == "partial" and result["insufficient_evidence"]
    assert result["answer"].startswith("The run stopped early (token budget reached)")
    assert result["unverified"] == []


def test_run_without_a_budget_stop_and_without_claims_stays_insufficient() -> None:
    state = _stopped_state(None, [])
    state["findings"] = {}
    result = build_result(cast(Any, state))
    assert result["status"] == "insufficient_evidence"
