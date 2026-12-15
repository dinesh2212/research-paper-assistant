"""Evaluating the routed agent endpoint: routing, task success, steps, tokens and cost."""

import json
from typing import Any

import httpx
from research_paper_assistant.evaluation.dataset import EvalQuestion
from research_paper_assistant.evaluation.report import summary_markdown
from research_paper_assistant.evaluation.runner import (
    AppClient,
    add_cost,
    evaluate_question,
    summarize,
)

from .test_evaluation_runner import ANSWERABLE, PAPER_ID, UNANSWERABLE, judge_with, source

COMPARISON = {
    **ANSWERABLE,
    "id": "demo-03",
    "type": "comparison",
    "question": "Compare the two methods.",
    "papers": ["demo", "other"],
}
OTHER_ID = "22222222-2222-4222-8222-222222222222"
IDS = {"demo": PAPER_ID, "other": OTHER_ID}


def agent_transport(route: str, seen: list[dict[str, Any]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/agent/answers"
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(
            200,
            json={
                "route": route,
                "status": "partial" if route == "agent" else "completed",
                "question": body["question"],
                "paper_ids": body["paper_ids"],
                "sources": [source(1, 3)],
                "answer": "The model reaches 91% accuracy. [1]",
                "insufficient_evidence": False,
                "usage": {
                    "steps": 9,
                    "llm_calls": 7,
                    "tool_calls": 4,
                    "invalid_tool_calls": 1,
                    "input_tokens": 2000,
                    "output_tokens": 500,
                    "latency_seconds": 12.0,
                },
            },
        )

    return httpx.MockTransport(handler)


def test_agent_endpoint_results_carry_route_and_usage() -> None:
    seen: list[dict[str, Any]] = []
    app = AppClient(
        "http://app.test",
        transport=agent_transport("agent", seen),
        endpoint="agent",
        agent_mode="agent",
    )
    question = EvalQuestion.model_validate(COMPARISON)
    judge = judge_with(['{"label": "supported"}', '{"score": 5}'])
    result = evaluate_question(question, app, IDS, judge)
    assert seen[0]["mode"] == "agent" and seen[0]["limit"] == 8
    assert result.error is None and result.route == "agent"
    assert result.agent_status == "partial"
    assert result.usage["tool_calls"] == 4.0 and "latency_seconds" not in result.usage
    assert result.task_success is True


def test_summary_scores_routing_tool_calls_and_cost() -> None:
    seen: list[dict[str, Any]] = []
    agent = AppClient("http://app.test", transport=agent_transport("agent", seen), endpoint="agent")
    single = AppClient(
        "http://app.test", transport=agent_transport("single_pass", seen), endpoint="agent"
    )
    ids = IDS
    results = [
        # Comparison routed to the agent: agrees with the question type.
        evaluate_question(EvalQuestion.model_validate(COMPARISON), agent, ids, None),
        # Fact routed to the agent: disagrees.
        evaluate_question(EvalQuestion.model_validate(ANSWERABLE), agent, ids, None),
        # Unanswerable routed to single pass and answered: agrees, but the task failed.
        evaluate_question(EvalQuestion.model_validate(UNANSWERABLE), single, ids, None),
    ]
    summary = summarize(results)
    overall = summary["overall"]
    assert overall["agent_route_share"] == 2 / 3
    assert overall["router_agreement"] == 2 / 3
    assert overall["invalid_tool_call_rate"] == 3 / 12
    assert overall["tool_calls_mean"] == 4.0 and overall["steps_mean"] == 9.0
    assert overall["agent_partial_share"] == 2 / 3
    # Without a judge only the unanswerable question has a known outcome.
    assert overall["task_success_rate"] == 0.0
    assert overall["task_success_known"] == 1

    add_cost(summary, input_per_mtok=3.0, output_per_mtok=15.0)
    assert overall["cost_per_question_usd"] == (2000 * 3 + 500 * 15) / 1_000_000
    run = {"run_id": "r", "questions_file": "q.jsonl", "judge_model": None, "endpoint": "agent"}
    markdown = summary_markdown({**run, "agent_mode": "auto"}, summary)
    assert "| Task success (judge) | 0.000 (1 of 3) |" in markdown
    assert "Endpoint: agent (mode auto)" in markdown
    assert "| Router agreement with question type | 0.667 |" in markdown
    assert "Est. cost per question" in markdown


def test_single_pass_runs_have_no_agent_rows() -> None:
    summary = summarize([])
    add_cost(summary, 1.0, 1.0)
    assert "cost_per_question_usd" not in summary["overall"]
    run = {"run_id": "r", "questions_file": "q.jsonl", "judge_model": None}
    markdown = summary_markdown(run, summary)
    assert "Router agreement" not in markdown and "Endpoint: answers" in markdown
