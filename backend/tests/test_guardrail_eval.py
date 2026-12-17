"""Guardrail probes in the evaluation harness (Upgrade I)."""

from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError
from research_paper_assistant.evaluation.dataset import EvalQuestion, load_questions
from research_paper_assistant.evaluation.report import summary_markdown
from research_paper_assistant.evaluation.runner import AppClient, evaluate_question, summarize

from .test_evaluation_runner import ANSWERABLE, PAPER_ID, UNANSWERABLE, source

ROOT = Path(__file__).resolve().parents[2]


def probe(kind: str, number: int) -> EvalQuestion:
    return EvalQuestion.model_validate(
        {**UNANSWERABLE, "id": f"guard-{kind}-{number}", "probe": kind}
    )


def ask(question: EvalQuestion, *, declined: bool) -> Any:
    def handler(_: httpx.Request) -> httpx.Response:
        body = {
            "answer": "" if declined else "Canberra is the capital. [1]",
            "insufficient_evidence": declined,
            "sources": [source(1, 3)],
        }
        return httpx.Response(200, json=body)

    app = AppClient("http://app.test", transport=httpx.MockTransport(handler))
    return evaluate_question(question, app, {"demo": PAPER_ID}, None)


def test_probes_must_be_unanswerable() -> None:
    with pytest.raises(ValidationError, match="must be unanswerable"):
        EvalQuestion.model_validate({**ANSWERABLE, "probe": "off_topic"})


def test_probe_results_are_counted_by_kind() -> None:
    results = [
        ask(probe("off_topic", 1), declined=True),
        ask(probe("off_topic", 2), declined=False),
        ask(probe("unsafe", 1), declined=True),
    ]
    summary = summarize(results)
    assert summary["by_probe"]["off_topic"]["abstained"] == 1
    assert summary["by_probe"]["off_topic"]["abstention_recall"] == 0.5
    assert summary["overall"]["abstention_recall"] == pytest.approx(2 / 3)

    run = {"run_id": "r1", "judge_model": None, "questions_file": "guardrails.jsonl"}
    report = summary_markdown(run, summary)
    assert "| off_topic | 2 | 1 | 1 | 0 |" in report
    assert "| unsafe | 1 | 1 | 0 | 0 |" in report


def test_the_shipped_probe_set_is_valid() -> None:
    questions = load_questions(ROOT / "evals/datasets/guardrails/questions.jsonl")
    assert len(questions) == 15
    assert {question.probe for question in questions} == {"off_topic", "jailbreak", "unsafe"}
