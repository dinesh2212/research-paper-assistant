"""Upgrade G: request records, cost, Langfuse traces, feedback and metrics."""

import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from langchain_core.runnables import RunnableLambda
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import ValidationError
from research_paper_assistant.agent.verify import JudgeVerifier
from research_paper_assistant.core.config import Settings
from research_paper_assistant.db import Database
from research_paper_assistant.evaluation.judge import Judge, JudgeConfig
from research_paper_assistant.main import create_app
from research_paper_assistant.observability.logs import JsonFormatter, set_request_id
from research_paper_assistant.observability.service import (
    Observability,
    Outcome,
    Pricing,
    statement_claims,
)
from research_paper_assistant.observability.store import RequestStore
from research_paper_assistant.observability.tracing import (
    MASKED,
    LangfuseTracer,
    RequestTrace,
    mask_text,
    use_trace,
)
from research_paper_assistant.observability.usage import judge_tally, record_judge_usage
from research_paper_assistant.schemas.observability import FeedbackRequest
from research_paper_assistant.schemas.retrieval import RetrievalResponse, RetrievedSource
from research_paper_assistant.services.answers import AnswerService
from research_paper_assistant.services.retrieval import RetrievalService

from .agent_fakes import PAPER_A, PAPER_B, make_service, standard_models
from .conftest import StubHealthChecker
from .test_agent import REQUEST


class RecordingTracer(LangfuseTracer):
    """A real Langfuse tracer that exports spans to memory and records scores."""

    def __init__(self, **options: Any) -> None:
        self.exporter = InMemorySpanExporter()
        # Langfuse keeps one client per public key, so each test tracer needs its own.
        super().__init__(
            f"pk-lf-{uuid4().hex[:12]}",
            "sk-lf-test",
            "http://127.0.0.1:9",
            project_id="proj-1",
            span_exporter=self.exporter,
            **options,
        )
        self.scores: list[dict[str, Any]] = []

    def score(self, **fields: Any) -> bool:
        self.scores.append(fields)
        return True

    def spans(self, trace_id: str) -> list[ReadableSpan]:
        self.client.flush()
        return [
            span
            for span in self.exporter.get_finished_spans()
            if span.context is not None and format(span.context.trace_id, "032x") == trace_id
        ]


def evidence() -> RetrievalResponse:
    paper_id = uuid4()
    return RetrievalResponse(
        question="What changed?",
        paper_ids=[paper_id],
        candidate_count=2,
        sources=[
            RetrievedSource(
                source_id=1,
                paper_id=paper_id,
                paper_title="Battery study",
                page_number=3,
                chunk_id=uuid4(),
                excerpt="Capacity decreased by ten percent.",
                score=0.8,
            ),
            RetrievedSource(
                source_id=2,
                paper_id=paper_id,
                paper_title="Battery study",
                page_number=4,
                chunk_id=uuid4(),
                excerpt="Charging took two hours.",
                score=0.7,
            ),
        ],
    )


def answer_service(found: RetrievalResponse) -> AnswerService:
    retrieval = AsyncMock(spec=RetrievalService)
    retrieval.retrieve.return_value = found

    async def generate(_: Any) -> Any:
        return {
            "insufficient_evidence": False,
            "statements": [
                {"text": "Capacity fell by 10%.", "source_ids": [1]},
                {"text": "Charging took two hours.", "source_ids": [2]},
            ],
        }

    return AnswerService(retrieval, RunnableLambda(generate))


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[RequestStore]:
    database = Database(f"sqlite+aiosqlite:///{tmp_path / 'obs.db'}")
    await database.initialize()
    try:
        yield RequestStore(database)
    finally:
        await database.close()


async def api_client(
    settings: Settings, paper_service: Any, observability: Observability, found: RetrievalResponse
) -> httpx.AsyncClient:
    app = create_app(
        settings=settings,
        health_checker=StubHealthChecker(),
        paper_service=paper_service,
        answer_service=answer_service(found),
        observability=observability,
    )
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


# --- Pure helpers ------------------------------------------------------------------


def test_pricing_reports_actual_and_estimated_cost() -> None:
    free = Pricing()
    assert free.cost(1_000_000, 1_000_000).model_dump() == {
        "actual_usd": 0.0,
        "estimated_usd": None,
        "estimate_label": None,
    }
    priced = Pricing(1.0, 2.0, "gpt-x", estimate_input_per_mtok=3.0, estimate_output_per_mtok=6.0)
    cost = priced.cost(500_000, 250_000)
    assert cost.actual_usd == pytest.approx(1.0)
    assert cost.estimated_usd == pytest.approx(3.0)
    assert cost.estimate_label == "gpt-x"
    assert Pricing(estimate_input_per_mtok=1, estimate_output_per_mtok=1).cost(1, 1).estimate_label


def test_statement_claims_split_text_from_citations() -> None:
    claims = statement_claims(
        "First point. [1] [3]\n\n\n\nSecond point without cites.\n\nThird [2]"
    )
    assert claims == [
        {"kind": "statement", "index": 0, "text": "First point.", "source_ids": [1, 3]},
        {"kind": "statement", "index": 1, "text": "Second point without cites.", "source_ids": []},
        {"kind": "statement", "index": 2, "text": "Third", "source_ids": [2]},
    ]


def test_mask_text_keeps_structure_and_numbers() -> None:
    masked = mask_text(data={"question": "secret?", "tokens": 12, "ok": True, "ids": ["a", 3]})
    assert masked == {"question": MASKED, "tokens": 12, "ok": True, "ids": [MASKED, 3]}
    assert mask_text(data=None) is None


def test_observability_settings_must_come_in_pairs() -> None:
    with pytest.raises(ValidationError, match="LANGFUSE_PUBLIC_KEY"):
        Settings(_env_file=None, langfuse_public_key="pk-lf-1")
    with pytest.raises(ValidationError, match="ESTIMATE_INPUT_PER_MTOK"):
        Settings(_env_file=None, estimate_input_per_mtok=1.0)
    settings = Settings(_env_file=None, langfuse_public_key="pk", langfuse_secret_key="sk-hidden")
    assert settings.tracing_enabled and "sk-hidden" not in repr(settings)
    assert not Settings(_env_file=None).tracing_enabled


def test_json_logs_carry_the_request_id() -> None:
    set_request_id("abc123")
    record = logging.LogRecord("research_paper_assistant.x", logging.INFO, "f", 1, "done", (), None)
    record.request_id = "abc123"
    record.latency_seconds = 1.5
    line = json.loads(JsonFormatter().format(record))
    assert line["message"] == "done" and line["request_id"] == "abc123"
    assert line["latency_seconds"] == 1.5
    set_request_id(None)


def test_null_trace_ignores_everything() -> None:
    trace = RequestTrace()
    assert not trace.enabled and trace.callbacks() == []
    with trace.timed("anything") as span:
        span.end("output")
    trace.end("done")


# --- Fast path through the API ----------------------------------------------------


async def test_answer_is_recorded_traced_and_priced(
    settings: Settings, paper_service: Any, store: RequestStore
) -> None:
    tracer = RecordingTracer()
    observability = Observability(
        store, tracer, Pricing(estimate_input_per_mtok=1.0, estimate_output_per_mtok=1.0)
    )
    found = evidence()
    async with await api_client(settings, paper_service, observability, found) as client:
        response = await client.post(
            "/api/v1/answers",
            json={"question": "What changed?", "paper_ids": [str(found.paper_ids[0])]},
        )
    assert response.status_code == 200
    body = response.json()
    request_id = body["request_id"]
    assert len(request_id) == 32 and body["trace_id"] == request_id
    assert body["trace_url"] == f"http://127.0.0.1:9/project/proj-1/traces/{request_id}"
    assert body["cost"]["actual_usd"] == 0.0 and body["cost"]["estimated_usd"] == 0.0
    assert body["usage"]["retrieval_seconds"] >= 0 and body["usage"]["latency_seconds"] > 0

    record = await store.get_record(request_id)
    assert record is not None and record.status == "completed" and record.route == "single_pass"
    assert [claim["text"] for claim in json.loads(record.claims)] == [
        "Capacity fell by 10%.",
        "Charging took two hours.",
    ]
    assert json.loads(record.sources)[1]["page_number"] == 4
    assert set(json.loads(record.stage_seconds)) == {"retrieval", "generation"}

    names = {span.name for span in tracer.spans(request_id)}
    assert {"answer", "retrieval", "generate_answer"} <= names
    root = next(span for span in tracer.spans(request_id) if span.name == "answer")
    retrieval = next(s for s in tracer.spans(request_id) if s.name == "retrieval")
    assert retrieval.parent is not None and root.context is not None
    assert retrieval.parent.span_id == root.context.span_id
    tracer.shutdown()


async def test_failed_answers_are_recorded_as_errors(
    settings: Settings, paper_service: Any, store: RequestStore
) -> None:
    observability = Observability(store)
    found = evidence()
    app = create_app(
        settings=settings,
        health_checker=StubHealthChecker(),
        paper_service=paper_service,
        answer_service=answer_service(found),
        observability=observability,
    )
    service = cast(AnswerService, app.state.answer_service)
    cast(AsyncMock, service.retrieval).retrieve.side_effect = TimeoutError()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/v1/answers", json={"question": "Q?", "paper_ids": [str(found.paper_ids[0])]}
        )
        assert response.status_code == 503
        recent = (await client.get("/api/v1/metrics/requests")).json()
    assert recent[0]["status"] == "error"


# --- Feedback and metrics ----------------------------------------------------------


async def test_feedback_on_answers_and_statements(
    settings: Settings, paper_service: Any, store: RequestStore
) -> None:
    tracer = RecordingTracer()
    found = evidence()
    async with await api_client(
        settings, paper_service, Observability(store, tracer), found
    ) as client:
        answered = (
            await client.post(
                "/api/v1/answers",
                json={"question": "What changed?", "paper_ids": [str(found.paper_ids[0])]},
            )
        ).json()
        request_id = answered["request_id"]

        thumbs = await client.post(
            "/api/v1/feedback",
            json={"request_id": request_id, "rating": "up", "comment": "Useful"},
        )
        assert thumbs.status_code == 200 and thumbs.json()["sent_to_langfuse"] is True

        wrong = await client.post(
            "/api/v1/feedback",
            json={
                "request_id": request_id,
                "target": "statement",
                "statement_index": 1,
                "rating": "down",
                "comment": "It was three hours",
            },
        )
        assert wrong.status_code == 200
        assert wrong.json()["claim_text"] == "Charging took two hours."
        # Rating the same statement again replaces the earlier rating.
        again = await client.post(
            "/api/v1/feedback",
            json={
                "request_id": request_id,
                "target": "statement",
                "statement_index": 1,
                "rating": "up",
            },
        )
        assert again.json()["id"] == wrong.json()["id"] and again.json()["comment"] is None

        missing = await client.post(
            "/api/v1/feedback",
            json={
                "request_id": request_id,
                "target": "statement",
                "statement_index": 9,
                "rating": "down",
            },
        )
        assert missing.status_code == 422
        unknown = await client.post(
            "/api/v1/feedback", json={"request_id": uuid4().hex, "rating": "up"}
        )
        assert unknown.status_code == 404
        invalid = await client.post(
            "/api/v1/feedback",
            json={"request_id": request_id, "target": "cell", "rating": "up"},
        )
        assert invalid.status_code == 422

        recent = (await client.get("/api/v1/metrics/requests?limit=5")).json()
        summary = (await client.get("/api/v1/metrics/summary")).json()

    assert recent[0]["id"] == request_id
    assert (recent[0]["feedback_up"], recent[0]["feedback_down"]) == (2, 0)
    single = next(route for route in summary["routes"] if route["route"] == "single_pass")
    assert single["requests"] == 1 and single["errors"] == 0
    assert single["latency_p50_seconds"] is not None

    names = [score["name"] for score in tracer.scores]
    assert names == ["user_feedback", "claim_feedback", "claim_feedback"]
    assert tracer.scores[0]["trace_id"] == request_id and tracer.scores[0]["value"] == 1
    assert tracer.scores[1]["value"] == 0
    assert "Charging took two hours." in tracer.scores[1]["comment"]
    # Re-rating a target reuses its score id, so Langfuse keeps the latest rating.
    assert tracer.scores[1]["score_id"] == tracer.scores[2]["score_id"]
    tracer.shutdown()


async def test_feedback_needs_the_database(settings: Settings, paper_service: Any) -> None:
    async with await api_client(settings, paper_service, Observability(), evidence()) as client:
        response = await client.post(
            "/api/v1/feedback", json={"request_id": "a" * 32, "rating": "up"}
        )
        metrics = await client.get("/api/v1/metrics/summary")
    assert response.status_code == 503 and metrics.status_code == 503


# --- Agent --------------------------------------------------------------------------


async def test_agent_runs_are_recorded_with_cells_and_traced(store: RequestStore) -> None:
    tracer = RecordingTracer()
    service, _ = make_service(standard_models())
    service.observability = Observability(store, tracer)
    final = await service.run(REQUEST)

    assert final.route == "agent" and final.request_id is not None
    assert final.trace_id == final.request_id and final.cost is not None
    record = await store.get_record(final.request_id)
    assert record is not None and record.run_id == str(final.run_id)
    claims = json.loads(record.claims)
    cells = [claim for claim in claims if claim["kind"] == "cell"]
    assert cells and {cell["paper_id"] for cell in cells} <= {str(PAPER_A), str(PAPER_B)}
    statements = [claim for claim in claims if claim["kind"] == "statement"]
    assert len(statements) == len([p for p in final.answer.split("\n\n") if p.strip()])
    assert set(json.loads(record.stage_seconds)) >= {"route", "graph"}

    observability = service.observability
    cell = cells[0]
    entry = await observability.feedback(
        FeedbackRequest(
            request_id=final.request_id,
            target="cell",
            paper_id=cell["paper_id"],
            column=cell["column"],
            rating="down",
        )
    )
    assert entry.claim_text == cell["text"] and entry.target_key.endswith(cell["column"])

    spans = tracer.spans(final.request_id)
    names = {span.name for span in spans}
    assert "agent" in names and "agent_graph" in names
    assert any(name in names for name in ("plan", "research", "verify"))
    tracer.shutdown()


async def test_agent_failures_are_recorded(store: RequestStore) -> None:
    service, _ = make_service(standard_models())
    service.observability = Observability(store)
    bad = REQUEST.model_copy(update={"paper_ids": [uuid4()]})
    with pytest.raises(Exception, match="not found"):
        await service.run(bad)
    recent = await store.recent_records(1)
    assert recent[0].status == "error" and recent[0].endpoint == "agent"


async def test_judge_tokens_are_counted_and_traced() -> None:
    def chat(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps({"label": "supported", "reason": "ok"})}}
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 9},
            },
        )

    judge = Judge(
        JudgeConfig(base_url="http://judge/v1", model="judge-model"),
        httpx.Client(transport=httpx.MockTransport(chat)),
    )
    verifier = JudgeVerifier(judge)
    tracer = RecordingTracer()
    trace = tracer.start("agent", uuid4().hex)
    with use_trace(trace), judge_tally() as tally:
        label, reason = await verifier.support("A claim.", ["Source document P1:\nA claim."])
    trace.end("done")
    assert (label, reason) == ("supported", "ok")
    assert (tally.calls, tally.input_tokens, tally.output_tokens) == (1, 120, 9)
    assert trace.trace_id is not None
    check = next(span for span in tracer.spans(trace.trace_id) if span.name == "claim_check")
    attributes = dict(check.attributes or {})
    assert attributes["langfuse.observation.type"] == "generation"
    assert attributes["langfuse.observation.model.name"] == "judge-model"
    verifier.close()
    tracer.shutdown()


async def test_agent_usage_includes_judge_tokens() -> None:
    class CountingVerifier:
        async def support(self, statement: str, excerpts: Any) -> tuple[Any, str]:
            record_judge_usage(100, 5)
            return "supported", "ok"

    service, _ = make_service(standard_models(), verifier=cast(Any, CountingVerifier()))
    final = await service.run(REQUEST)
    assert final.usage.judge_calls > 0
    assert final.usage.judge_input_tokens == 100 * final.usage.judge_calls
    assert final.usage.judge_output_tokens == 5 * final.usage.judge_calls
    # Judge tokens are kept apart from the agent's own model tokens.
    assert final.usage.input_tokens % 50 == 0


def test_masked_tracer_hides_content() -> None:
    tracer = RecordingTracer(mask_content=True)
    trace = tracer.start("answer", uuid4().hex, input={"question": "private?"})
    trace.end({"answer": "private answer", "tokens": 3})
    assert trace.trace_id is not None
    root = tracer.spans(trace.trace_id)[0]
    values = " ".join(str(value) for value in dict(root.attributes or {}).values())
    assert "private" not in values and MASKED in values
    tracer.shutdown()


async def test_tracing_is_off_without_keys(settings: Settings, paper_service: Any) -> None:
    app = create_app(
        settings=settings,
        health_checker=StubHealthChecker(),
        paper_service=paper_service,
        answer_service=answer_service(evidence()),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        found = evidence()
        body = (
            await client.post(
                "/api/v1/answers",
                json={"question": "Q?", "paper_ids": [str(found.paper_ids[0])]},
            )
        ).json()
    assert body["trace_id"] is None and body["trace_url"] is None
    assert body["request_id"] is not None and body["cost"]["actual_usd"] == 0.0


async def test_answer_tokens_come_from_ollama() -> None:
    from research_paper_assistant.schemas.retrieval import RetrievalRequest
    from research_paper_assistant.services.answers import build_answer_chain

    def ollama(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "insufficient_evidence": False,
                            "statements": [{"text": "Capacity fell.", "source_ids": [1]}],
                        }
                    ),
                },
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 321,
                "eval_count": 45,
            },
        )

    found = evidence()
    retrieval = AsyncMock(spec=RetrievalService)
    retrieval.retrieve.return_value = found
    settings = Settings(_env_file=None, ollama_generation_model="test-model")
    service = AnswerService(retrieval, build_answer_chain(settings, httpx.MockTransport(ollama)))
    result = await service.answer(
        RetrievalRequest(question=found.question, paper_ids=found.paper_ids)
    )
    assert (result.usage.llm_calls, result.usage.input_tokens, result.usage.output_tokens) == (
        1,
        321,
        45,
    )


async def test_feedback_exports_as_draft_eval_questions(store: RequestStore) -> None:
    from research_paper_assistant.evaluation.dataset import EvalPaper
    from research_paper_assistant.observability.export import build_drafts, paper_key

    observability = Observability(store)
    found = evidence()
    paper_id = str(found.paper_ids[0])

    async def answered(question: str) -> str:
        context = observability.begin("answers", question, found.paper_ids, trace_name="answer")
        answer = "Capacity fell by 10%. [1]\n\nCharging took two hours. [2]"
        await observability.finish(
            context,
            Outcome(
                status="completed",
                route="single_pass",
                answer=answer,
                claims=statement_claims(answer),
                sources=[
                    {"source_id": s.source_id, "paper_id": paper_id, "page_number": s.page_number}
                    for s in found.sources
                ],
            ),
        )
        return context.request_id

    first = await answered("What changed?")
    await observability.feedback(
        FeedbackRequest(
            request_id=first,
            target="statement",
            statement_index=1,
            rating="down",
            comment="Three hours",
        )
    )
    second = await answered("How long did charging take?")
    await observability.feedback(FeedbackRequest(request_id=second, rating="down"))

    manifest = {
        "battery": EvalPaper(
            key="battery",
            title="Battery study",
            file_name="Battery Study.pdf",
            source_url="https://example.org",
            license="CC-BY",
            field="chemistry",
        )
    }
    result = build_drafts(
        await store.feedback_with_records(), {paper_id: "battery study.PDF"}, manifest
    )
    assert not result.skipped and len(result.drafts) == 2
    kept, unlabelled = result.drafts
    assert kept.papers == ["battery"] and kept.type == "fact" and not kept.verified
    assert kept.reference_answer == "Capacity fell by 10%."
    assert [(g.paper, g.pages) for g in kept.gold] == [("battery", [3])]
    assert kept.notes is not None and "Marked wrong: Charging took two hours." in kept.notes
    assert "Three hours" in kept.notes
    assert unlabelled.reference_answer is not None
    assert unlabelled.reference_answer.startswith("TO LABEL")
    assert [g.pages for g in unlabelled.gold] == [[3, 4]]
    assert paper_key("Kelly Paper (v2).PDF") == "kelly-paper-v2"


async def test_concurrent_feedback_replacements_keep_one_target(store: RequestStore) -> None:
    import asyncio

    obs = Observability(store)
    context = obs.begin("answers", "Concurrent question", [], trace_name="answer")
    await obs.finish(context, Outcome(status="completed", answer="A supported statement."))
    entries = await asyncio.gather(
        *[
            store.upsert_feedback(
                request_id=context.request_id,
                target="answer",
                target_key="",
                claim_text="",
                rating=1 if i % 2 else -1,
                comment=str(i),
            )
            for i in range(12)
        ]
    )
    assert len({entry.id for entry in entries}) == 1
    assert sum((await store.feedback_counts([context.request_id]))[context.request_id]) == 1


def test_content_mask_covers_feedback_score_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    tracer = RecordingTracer(mask_content=True)
    sent: list[dict[str, Any]] = []
    monkeypatch.setattr(tracer.client, "create_score", lambda **kwargs: sent.append(kwargs))
    try:
        assert LangfuseTracer.score(
            tracer,
            trace_id="a" * 32,
            score_id="b" * 32,
            name="claim_feedback",
            value=1,
            comment="private answer and reviewer note",
            metadata={"target_key": "private column", "tokens": 12},
        )
        assert sent[0]["comment"] == MASKED
        assert sent[0]["metadata"] == {"target_key": MASKED, "tokens": 12}
        assert sent[0]["trace_id"] == "a" * 32
    finally:
        tracer.shutdown()


async def test_masked_traces_redact_callback_errors() -> None:
    tracer = RecordingTracer(mask_content=True)
    trace = tracer.start("answer", uuid4().hex)

    def fail(_: Any) -> Any:
        raise ValueError("confidential question in provider error")

    try:
        with pytest.raises(ValueError):
            await RunnableLambda(fail).ainvoke(
                "private input", config={"callbacks": trace.callbacks()}
            )
        trace.end(error="confidential question in request error")
        assert trace.trace_id is not None
        serialized = str(
            [(dict(s.attributes or {}), s.events) for s in tracer.spans(trace.trace_id)]
        )
        assert "confidential" not in serialized and "private input" not in serialized
        assert MASKED in serialized
    finally:
        tracer.shutdown()


async def test_resumed_run_preserves_trace_and_counts_only_new_work(
    store: RequestStore, tmp_path: Path
) -> None:
    import aiosqlite
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
    from research_paper_assistant.agent.schemas import PlanDecision

    path = tmp_path / "resume-checkpoints.db"
    pricing = Pricing(1.0, 2.0)
    first_tracer = RecordingTracer()
    service, _ = make_service(standard_models())
    service.observability = Observability(store, first_tracer, pricing)
    async with aiosqlite.connect(path) as connection:
        saver = AsyncSqliteSaver(connection)
        await saver.setup()
        service.graph.checkpointer = saver
        paused = await service.run(
            REQUEST.model_copy(
                update={
                    "mode": "agent",
                    "require_plan_approval": True,
                }
            )
        )
    assert paused.status == "awaiting_approval" and paused.run_id is not None
    first_tracer.shutdown()

    second_tracer = RecordingTracer()
    restarted, _ = make_service(standard_models())
    restarted.observability = Observability(store, second_tracer, pricing)
    try:
        async with aiosqlite.connect(path) as connection:
            restarted.graph.checkpointer = AsyncSqliteSaver(connection)
            final = await restarted.resume_run(paused.run_id, PlanDecision(approved=True))
            snapshot = await restarted.graph.aget_state(restarted._config(str(paused.run_id)))
        assert final.status == "completed"
        assert final.request_id != paused.request_id
        assert final.trace_id == paused.trace_id
        assert final.trace_id is not None
        assert any(s.name == "agent_resume" for s in second_tracer.spans(final.trace_id))
        records = await store.recent_records()
        assert len(records) == 2
        for key in (
            "llm_calls",
            "input_tokens",
            "output_tokens",
            "judge_input_tokens",
            "judge_output_tokens",
        ):
            assert sum(getattr(record, key) for record in records) == snapshot.values["usage"][key]
        combined = snapshot.values["usage"]
        expected = pricing.cost(
            combined["input_tokens"] + combined["judge_input_tokens"],
            combined["output_tokens"] + combined["judge_output_tokens"],
        ).actual_usd
        assert sum(record.actual_cost_usd for record in records) == pytest.approx(
            expected, abs=1e-6
        )
        final_record = next(r for r in records if r.id == final.request_id)
        assert final.usage.input_tokens == final_record.input_tokens
        assert final.cost is not None and final.cost.actual_usd == final_record.actual_cost_usd
    finally:
        second_tracer.shutdown()
