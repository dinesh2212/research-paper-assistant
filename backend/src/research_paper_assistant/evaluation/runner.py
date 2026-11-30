"""Run labelled questions against the running assistant and score each answer.

The runner talks to the app only through its public HTTP API, the same way a
user does, so it measures the system as deployed: retrieval, MMR selection,
generation, citation validation and abstention together.
"""

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import httpx

from research_paper_assistant.evaluation.answers import AnswerFormatError, parse_answer
from research_paper_assistant.evaluation.dataset import EvalDataset, EvalQuestion, PageRef
from research_paper_assistant.evaluation.judge import Judge, JudgeError
from research_paper_assistant.evaluation.metrics import (
    abstention_metrics,
    citation_precision_recall,
    hit_at_k,
    mean,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)

ANSWERS_PATH = "/api/v1/answers"
PAPERS_PATH = "/api/v1/papers"
RANK_CUTOFFS = (5, 8)


class RunnerError(RuntimeError):
    """Raised when the app is not ready for an evaluation run."""


@dataclass
class StatementResult:
    question_id: str
    text: str
    cited_pages: list[PageRef]
    excerpts: list[str]
    support_label: str | None = None
    support_reason: str | None = None


@dataclass
class QuestionResult:
    id: str
    type: str
    answerable: bool
    abstained: bool | None = None
    latency_seconds: float | None = None
    retrieved_pages: list[PageRef] = field(default_factory=list)
    retrieval: dict[str, float] = field(default_factory=dict)
    citation_precision: float | None = None
    citation_recall: float | None = None
    supported_share: float | None = None
    correctness: int | None = None
    correctness_reason: str | None = None
    answer: str | None = None
    statements: list[StatementResult] = field(default_factory=list)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AppClient:
    """Minimal client for the assistant's public API."""

    def __init__(
        self,
        base_url: str,
        timeout_seconds: float = 300.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"), timeout=timeout_seconds, transport=transport
        )

    def close(self) -> None:
        self._client.close()

    def list_papers(self) -> list[dict[str, Any]]:
        response = self._client.get(PAPERS_PATH)
        response.raise_for_status()
        papers = response.json()
        if not isinstance(papers, list):
            raise RunnerError("unexpected papers response")
        return papers

    def answer(self, question: str, paper_ids: Sequence[str]) -> tuple[dict[str, Any], float]:
        started = time.perf_counter()
        response = self._client.post(
            ANSWERS_PATH, json={"question": question, "paper_ids": list(paper_ids), "limit": 8}
        )
        elapsed = time.perf_counter() - started
        response.raise_for_status()
        body = response.json()
        if not isinstance(body, dict):
            raise RunnerError("unexpected answer response")
        return body, elapsed


def resolve_paper_ids(dataset: EvalDataset, app_papers: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Map each dataset paper key to the app's paper id, matching on file name."""

    by_file: dict[str, list[dict[str, Any]]] = {}
    for item in app_papers:
        by_file.setdefault(str(item["original_filename"]).lower(), []).append(item)
    resolved: dict[str, str] = {}
    problems: list[str] = []
    for key, paper in dataset.papers.items():
        matches = by_file.get(paper.file_name.lower(), [])
        if not matches:
            problems.append(f"{key}: {paper.file_name} is not uploaded")
            continue
        if len(matches) != 1:
            problems.append(
                f"{key}: {paper.file_name} matches multiple uploads; use unique filenames"
            )
            continue
        found = matches[0]
        if found.get("status") != "ready":
            problems.append(f"{key}: {paper.file_name} is {found.get('status')}, not ready")
        else:
            resolved[key] = str(found["id"])
    if problems:
        raise RunnerError("papers not ready for evaluation: " + "; ".join(problems))
    return resolved


def _page_refs(sources: Sequence[dict[str, Any]], key_by_id: dict[str, str]) -> list[PageRef]:
    return [(key_by_id[str(source["paper_id"])], int(source["page_number"])) for source in sources]


def evaluate_question(
    question: EvalQuestion,
    app: AppClient,
    paper_ids: dict[str, str],
    judge: Judge | None,
) -> QuestionResult:
    """Ask one question and score the response. Errors are recorded, not raised."""

    result = QuestionResult(id=question.id, type=question.type, answerable=question.answerable)
    key_by_id = {paper_id: key for key, paper_id in paper_ids.items()}
    try:
        body, elapsed = app.answer(question.question, [paper_ids[key] for key in question.papers])
    except (httpx.HTTPError, RunnerError) as exc:
        result.error = f"request failed: {exc}"
        return result

    result.latency_seconds = elapsed
    try:
        if not isinstance(body["insufficient_evidence"], bool):
            raise ValueError("insufficient_evidence must be a boolean")
        if not isinstance(body["answer"], str) or not isinstance(body["sources"], list):
            raise ValueError("answer and sources have invalid types")
        sources: list[dict[str, Any]] = body["sources"]
        selected_ids = {paper_ids[key] for key in question.papers}
        for source in sources:
            if source["paper_id"] not in selected_ids or int(source["page_number"]) < 1:
                raise ValueError("source is outside the selected papers or has an invalid page")
            if not isinstance(source["excerpt"], str) or not source["excerpt"].strip():
                raise ValueError("source excerpt is empty or invalid")
        source_by_id = {int(source["source_id"]): source for source in sources}
        if len(source_by_id) != len(sources) or any(index < 1 for index in source_by_id):
            raise ValueError("source ids must be positive and unique")
        result.retrieved_pages = _page_refs(sources, key_by_id)
        result.answer = body["answer"]
        result.abstained = body["insufficient_evidence"]
    except (KeyError, TypeError, ValueError) as exc:
        result.error = f"invalid answer response: {exc}"
        return result

    gold = question.gold_pages
    if question.answerable:
        for k in RANK_CUTOFFS:
            result.retrieval[f"recall@{k}"] = recall_at_k(result.retrieved_pages, gold, k)
            result.retrieval[f"hit@{k}"] = hit_at_k(result.retrieved_pages, gold, k)
            result.retrieval[f"ndcg@{k}"] = ndcg_at_k(result.retrieved_pages, gold, k)
        result.retrieval["mrr"] = reciprocal_rank(result.retrieved_pages, gold)

    if result.abstained:
        if question.answerable:
            result.citation_recall = 0.0
            if judge is not None:
                result.correctness = 1
                result.correctness_reason = "The assistant abstained on an answerable question."
        return result

    try:
        parsed = parse_answer(result.answer)
    except AnswerFormatError as exc:
        result.error = f"unparseable answer: {exc}"
        return result

    cited: set[PageRef] = set()
    for statement in parsed:
        if any(index not in source_by_id for index in statement.source_ids):
            result.error = "answer cites an unknown source id"
            return result
        cited_sources = [source_by_id[i] for i in statement.source_ids]
        pages = _page_refs(cited_sources, key_by_id)
        cited.update(pages)
        result.statements.append(
            StatementResult(
                question_id=question.id,
                text=statement.text,
                cited_pages=pages,
                excerpts=[str(source["excerpt"]) for source in cited_sources],
            )
        )
    if question.answerable:
        scores = citation_precision_recall(cited, gold)
        result.citation_precision = scores.precision
        result.citation_recall = scores.recall

    if judge is None:
        return result
    try:
        for item in result.statements:
            verdict = judge.support(item.text, item.excerpts)
            item.support_label = verdict.label
            item.support_reason = verdict.reason
        labels = [item.support_label for item in result.statements]
        result.supported_share = labels.count("supported") / len(labels)
        if question.answerable and question.reference_answer:
            grade = judge.correctness(question.question, question.reference_answer, result.answer)
            result.correctness = grade.score
            result.correctness_reason = grade.reason
    except JudgeError as exc:
        result.error = f"judge failed: {exc}"
    return result


def _summarize_group(results: Sequence[QuestionResult]) -> dict[str, Any]:
    completed = [result for result in results if result.abstained is not None]
    answerable = [result for result in completed if result.answerable]
    answered = [result for result in completed if not result.abstained]
    abstention = abstention_metrics(
        [(result.answerable, bool(result.abstained)) for result in completed]
    )
    latencies = [result.latency_seconds for result in completed if result.latency_seconds]
    summary: dict[str, Any] = {
        "questions": len(results),
        "completed": len(completed),
        "errors": sum(1 for result in results if result.error),
    }
    for name in [f"{metric}@{k}" for k in RANK_CUTOFFS for metric in ("recall", "hit", "ndcg")]:
        summary[name] = mean([result.retrieval.get(name) for result in answerable])
    summary["mrr"] = mean([result.retrieval.get("mrr") for result in answerable])
    summary["citation_precision"] = mean([result.citation_precision for result in answered])
    summary["citation_recall"] = mean([result.citation_recall for result in answerable])
    judged_labels = [
        statement.support_label
        for result in answered
        for statement in result.statements
        if statement.support_label is not None
    ]
    summary["judged_statements"] = len(judged_labels)
    summary["supported_share"] = (
        judged_labels.count("supported") / len(judged_labels) if judged_labels else None
    )
    summary["correctness_mean"] = mean(
        [float(result.correctness) if result.correctness else None for result in answerable]
    )
    summary["abstention_precision"] = abstention.precision
    summary["abstention_recall"] = abstention.recall
    summary["false_refusal_rate"] = abstention.false_refusal_rate
    summary["latency_p50_seconds"] = percentile(latencies, 50)
    summary["latency_p95_seconds"] = percentile(latencies, 95)
    return summary


def summarize(results: Sequence[QuestionResult]) -> dict[str, Any]:
    """Overall metrics plus a breakdown by question type."""

    by_type: dict[str, list[QuestionResult]] = {}
    for result in results:
        by_type.setdefault(result.type, []).append(result)
    return {
        "overall": _summarize_group(results),
        "by_type": {name: _summarize_group(group) for name, group in sorted(by_type.items())},
    }
