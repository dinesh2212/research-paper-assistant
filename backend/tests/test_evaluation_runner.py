import json
import runpy
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from research_paper_assistant.evaluation import runner
from research_paper_assistant.evaluation.dataset import (
    DatasetError,
    EvalQuestion,
    load_dataset,
)
from research_paper_assistant.evaluation.judge import Judge, JudgeConfig, JudgeError
from research_paper_assistant.evaluation.report import write_run
from research_paper_assistant.evaluation.runner import (
    AppClient,
    QuestionResult,
    RunnerError,
    StatementResult,
    evaluate_question,
    resolve_paper_ids,
    summarize,
)

PAPER_ID = "11111111-1111-4111-8111-111111111111"
PAPERS = [
    {
        "key": "demo",
        "title": "Demo paper",
        "file_name": "demo.pdf",
        "source_url": "https://arxiv.org/abs/0000.00000",
        "license": "CC BY 4.0",
        "field": "machine learning",
    }
]
ANSWERABLE: dict[str, Any] = {
    "id": "demo-01",
    "type": "fact",
    "question": "What accuracy does the model reach?",
    "papers": ["demo"],
    "gold": [{"paper": "demo", "pages": [3]}],
    "reference_answer": "91% accuracy.",
    "verified": True,
}
UNANSWERABLE: dict[str, Any] = {
    "id": "demo-02",
    "type": "unanswerable",
    "question": "What GPU price does the paper report?",
    "papers": ["demo"],
    "verified": True,
}


def write_dataset(tmp_path: Path, questions: list[dict[str, Any]]) -> tuple[Path, Path]:
    papers = tmp_path / "papers.json"
    papers.write_text(json.dumps(PAPERS))
    lines = tmp_path / "questions.jsonl"
    lines.write_text("\n".join(json.dumps(question) for question in questions) + "\n")
    return papers, lines


def source(source_id: int, page: int) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "paper_id": PAPER_ID,
        "paper_title": "Demo paper",
        "page_number": page,
        "chunk_id": f"chunk-{source_id}",
        "excerpt": f"Excerpt from page {page}.",
        "score": 0.9,
    }


def app_transport(insufficient: bool) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/papers":
            return httpx.Response(
                200, json=[{"id": PAPER_ID, "original_filename": "demo.pdf", "status": "ready"}]
            )
        body = json.loads(request.content)
        assert body["paper_ids"] == [PAPER_ID]
        return httpx.Response(
            200,
            json={
                "question": body["question"],
                "paper_ids": body["paper_ids"],
                "candidate_count": 2,
                "sources": [source(1, 3), source(2, 7)],
                "answer": "" if insufficient else "The model reaches 91% accuracy. [1]",
                "insufficient_evidence": insufficient,
            },
        )

    return httpx.MockTransport(handler)


def judge_with(replies: list[str]) -> Judge:
    queue = list(replies)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json={"choices": [{"message": {"content": queue.pop(0)}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return Judge(JudgeConfig(base_url="http://judge.test/v1"), client=client)


def test_load_dataset_filters_unverified(tmp_path: Path) -> None:
    draft = {**ANSWERABLE, "id": "demo-03", "verified": False}
    papers, questions = write_dataset(tmp_path, [ANSWERABLE, draft])
    assert [q.id for q in load_dataset(papers, questions).questions] == ["demo-01"]
    everything = load_dataset(papers, questions, verified_only=False)
    assert len(everything.questions) == 2


def test_load_dataset_rejects_unknown_paper(tmp_path: Path) -> None:
    papers, questions = write_dataset(tmp_path, [{**ANSWERABLE, "papers": ["other"], "gold": []}])
    with pytest.raises(DatasetError):
        load_dataset(papers, questions)


def test_question_validation() -> None:
    with pytest.raises(ValueError):
        EvalQuestion.model_validate({**UNANSWERABLE, "reference_answer": "x"})
    with pytest.raises(ValueError):
        EvalQuestion.model_validate({**ANSWERABLE, "gold": []})


def test_resolve_paper_ids_requires_ready_papers(tmp_path: Path) -> None:
    dataset = load_dataset(*write_dataset(tmp_path, [ANSWERABLE]))
    with pytest.raises(RunnerError):
        resolve_paper_ids(
            dataset, [{"id": PAPER_ID, "original_filename": "demo.pdf", "status": "processing"}]
        )
    assert resolve_paper_ids(
        dataset, [{"id": PAPER_ID, "original_filename": "DEMO.pdf", "status": "ready"}]
    ) == {"demo": PAPER_ID}


def test_resolve_paper_ids_rejects_ambiguous_filenames(tmp_path: Path) -> None:
    dataset = load_dataset(*write_dataset(tmp_path, [ANSWERABLE]))
    papers = [
        {"id": PAPER_ID, "original_filename": "demo.pdf", "status": "ready"},
        {"id": "other", "original_filename": "DEMO.pdf", "status": "ready"},
    ]
    with pytest.raises(RunnerError, match="multiple uploads"):
        resolve_paper_ids(dataset, papers)


def test_unknown_citation_is_recorded_as_an_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "answer": "Unsupported claim. [99]",
                "insufficient_evidence": False,
                "sources": [source(1, 3)],
            },
        )

    app = AppClient("http://app.test", transport=httpx.MockTransport(handler))
    result = evaluate_question(
        EvalQuestion.model_validate(ANSWERABLE), app, {"demo": PAPER_ID}, None
    )
    assert result.error == "answer cites an unknown source id"


def test_summary_weights_support_by_statement_and_penalizes_false_refusals() -> None:
    results = [
        QuestionResult(
            id="one",
            type="fact",
            answerable=True,
            abstained=False,
            statements=[StatementResult("one", "x", [], [], "supported")],
            citation_recall=1.0,
            correctness=5,
        ),
        QuestionResult(
            id="two",
            type="fact",
            answerable=True,
            abstained=False,
            statements=[StatementResult("two", "x", [], [], "unsupported") for _ in range(3)],
            citation_recall=0.0,
            correctness=1,
        ),
    ]
    summary = summarize(results)["overall"]
    assert summary["supported_share"] == 0.25
    assert summary["judged_statements"] == 4

    app = AppClient("http://app.test", transport=app_transport(insufficient=True))
    refusal = evaluate_question(
        EvalQuestion.model_validate(ANSWERABLE), app, {"demo": PAPER_ID}, judge_with([])
    )
    assert refusal.correctness == 1
    assert refusal.citation_recall == 0.0
    summary = summarize([results[0], refusal])["overall"]
    assert summary["correctness_mean"] == 3.0
    assert summary["citation_recall"] == 0.5


def test_answered_question_is_scored_with_judge(tmp_path: Path) -> None:
    question = EvalQuestion.model_validate(ANSWERABLE)
    app = AppClient("http://app.test", transport=app_transport(insufficient=False))
    judge = judge_with(
        [
            '{"label": "supported", "reason": "stated"}',
            '```json\n{"score": 5, "reason": "matches"}\n```',
        ]
    )
    result = evaluate_question(question, app, {"demo": PAPER_ID}, judge)

    assert result.error is None
    assert result.abstained is False
    assert result.retrieval["recall@5"] == 1.0
    assert result.retrieval["mrr"] == 1.0
    assert result.citation_precision == 1.0
    assert result.supported_share == 1.0
    assert result.correctness == 5
    assert result.statements[0].excerpts == ["Excerpt from page 3."]


def test_unanswerable_abstention_and_summary(tmp_path: Path) -> None:
    app = AppClient("http://app.test", transport=app_transport(insufficient=True))
    results = [
        evaluate_question(EvalQuestion.model_validate(UNANSWERABLE), app, {"demo": PAPER_ID}, None),
        evaluate_question(EvalQuestion.model_validate(ANSWERABLE), app, {"demo": PAPER_ID}, None),
    ]
    summary = summarize(results)["overall"]
    assert summary["abstention_recall"] == 1.0
    assert summary["false_refusal_rate"] == 1.0
    assert summary["recall@5"] == 1.0

    run = {"run_id": "test-run", "judge_model": None, "questions_file": "q.jsonl"}
    run_dir = write_run(tmp_path, run, results, summarize(results))
    assert (run_dir / "summary.md").read_text().startswith("# Evaluation run test-run")
    assert len((run_dir / "results.jsonl").read_text().splitlines()) == 2


def test_judge_retries_malformed_output_then_fails() -> None:
    judge = judge_with(["not json", '{"label": "maybe"}'])
    with pytest.raises(JudgeError):
        judge.support("A statement.", ["An excerpt."])


def test_empty_calibration_file_reports_input_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = tmp_path / "labels.jsonl"
    labels.write_text("")
    monkeypatch.setattr(sys, "argv", ["eval_calibrate_judge.py", "--labels", str(labels)])
    script = Path(__file__).resolve().parents[2] / "scripts/eval_calibrate_judge.py"
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(script), run_name="__main__")
    assert result.value.code == 2


def test_failed_evaluation_writes_report_and_exits_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    papers, questions = write_dataset(tmp_path, [ANSWERABLE])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/papers":
            return httpx.Response(
                200, json=[{"id": PAPER_ID, "original_filename": "demo.pdf", "status": "ready"}]
            )
        return httpx.Response(503, json={"detail": "unavailable"})

    app = AppClient("http://app.test", transport=httpx.MockTransport(handler))
    monkeypatch.setattr(runner, "AppClient", lambda *_args, **_kwargs: app)
    output = tmp_path / "runs"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "eval_run.py",
            "--papers",
            str(papers),
            "--questions",
            str(questions),
            "--output",
            str(output),
            "--no-judge",
        ],
    )
    script = Path(__file__).resolve().parents[2] / "scripts/eval_run.py"
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(script), run_name="__main__")
    assert result.value.code == 1
    summary_file = next(output.glob("*/summary.json"))
    assert json.loads(summary_file.read_text())["overall"]["errors"] == 1
