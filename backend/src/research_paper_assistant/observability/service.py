"""Per-request bookkeeping: trace, timings, tokens, cost, the stored record and feedback."""

import json
import logging
import re
import statistics
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

from research_paper_assistant.models import RequestRecord
from research_paper_assistant.observability.logs import set_request_id
from research_paper_assistant.observability.store import RequestStore
from research_paper_assistant.observability.tracing import RequestTrace, Tracer
from research_paper_assistant.schemas.observability import (
    CostSummary,
    FeedbackRequest,
    FeedbackResponse,
    MetricsSummary,
    RequestSummary,
    RouteSummary,
)

logger = logging.getLogger(__name__)
_TRAILING_CITATIONS = re.compile(r"((?:\s*\[\d+\])+)\s*$")


class FeedbackUnavailableError(RuntimeError):
    """Feedback needs the request database, which this app instance does not have."""


class RequestNotFoundError(LookupError):
    """No stored request has this id."""


class FeedbackTargetError(ValueError):
    """The statement or cell named by the feedback is not in the stored answer."""


@dataclass(frozen=True)
class Pricing:
    """USD per million tokens: what you pay, and an optional hosted-model estimate."""

    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0
    estimate_label: str = ""
    estimate_input_per_mtok: float | None = None
    estimate_output_per_mtok: float | None = None

    def cost(self, input_tokens: int, output_tokens: int) -> CostSummary:
        actual = (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1e6
        estimated: float | None = None
        if self.estimate_input_per_mtok is not None and self.estimate_output_per_mtok is not None:
            estimated = (
                input_tokens * self.estimate_input_per_mtok
                + output_tokens * self.estimate_output_per_mtok
            ) / 1e6
        return CostSummary(
            actual_usd=round(actual, 6),
            estimated_usd=None if estimated is None else round(estimated, 6),
            estimate_label=(self.estimate_label or "hosted model")
            if estimated is not None
            else None,
        )


@dataclass
class RequestContext:
    """A request being served: its ids, trace and stage timings."""

    request_id: str
    endpoint: str
    question: str
    paper_ids: list[str]
    trace: RequestTrace
    started: float = field(default_factory=time.perf_counter)
    stages: dict[str, float] = field(default_factory=dict)
    prior_usage: dict[str, int] = field(default_factory=dict)

    @property
    def trace_id(self) -> str | None:
        return self.trace.trace_id

    def elapsed(self) -> float:
        return time.perf_counter() - self.started


@dataclass
class Outcome:
    """What a finished request produced, for the stored record and the log line."""

    status: str
    route: str | None = None
    run_id: str | None = None
    answer: str = ""
    claims: list[dict[str, Any]] = field(default_factory=list)
    sources: list[dict[str, Any]] = field(default_factory=list)
    latency_seconds: float | None = None
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0
    tool_calls: int = 0
    judge_calls: int = 0
    error: str | None = None


def statement_claims(answer: str) -> list[dict[str, Any]]:
    """Split a cited answer into statements: text plus the source ids it cites."""

    claims: list[dict[str, Any]] = []
    paragraphs = [part.strip() for part in re.split(r"\n\n+", answer) if part.strip()]
    for index, paragraph in enumerate(paragraphs):
        match = _TRAILING_CITATIONS.search(paragraph)
        text = paragraph[: match.start()].strip() if match else paragraph
        ids = [int(value) for value in re.findall(r"\[(\d+)\]", match.group(1))] if match else []
        claims.append({"kind": "statement", "index": index, "text": text, "source_ids": ids})
    return claims


class Observability:
    def __init__(
        self,
        store: RequestStore | None = None,
        tracer: Tracer | None = None,
        pricing: Pricing | None = None,
    ) -> None:
        self.store = store
        self.tracer = tracer or Tracer()
        self.pricing = pricing or Pricing()

    # -- requests ---------------------------------------------------------------

    def begin(
        self,
        endpoint: str,
        question: str,
        paper_ids: Sequence[UUID | str],
        *,
        trace_name: str,
        trace_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RequestContext:
        request_id = uuid4().hex
        ids = [str(value) for value in paper_ids]
        set_request_id(request_id)
        trace = self.tracer.start(
            trace_name,
            trace_id or request_id,
            input={"question": question, "paper_ids": ids},
            metadata={"request_id": request_id, "endpoint": endpoint, **(metadata or {})},
        )
        return RequestContext(request_id, endpoint, question, ids, trace)

    def cost(self, input_tokens: int, output_tokens: int) -> CostSummary:
        return self.pricing.cost(input_tokens, output_tokens)

    def trace_url(self, trace_id: str | None) -> str | None:
        return self.tracer.trace_url(trace_id)

    async def finish(self, context: RequestContext, outcome: Outcome) -> None:
        """Close the trace, store the record and write one log line. Never raises."""

        latency = (
            outcome.latency_seconds if outcome.latency_seconds is not None else context.elapsed()
        )
        tokens_in = outcome.input_tokens + outcome.judge_input_tokens
        tokens_out = outcome.output_tokens + outcome.judge_output_tokens
        cost = self.cost(tokens_in, tokens_out)
        context.trace.end(
            {"status": outcome.status, "answer": outcome.answer} if not outcome.error else None,
            error=outcome.error,
            metadata={
                "status": outcome.status,
                "route": outcome.route,
                "run_id": outcome.run_id,
                "latency_seconds": round(latency, 3),
                "stage_seconds": {k: round(v, 3) for k, v in context.stages.items()},
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "actual_cost_usd": cost.actual_usd,
                "estimated_cost_usd": cost.estimated_usd,
            },
        )
        logger.info(
            "request finished",
            extra={
                "event": "request_finished",
                "request_id": context.request_id,
                "endpoint": context.endpoint,
                "route": outcome.route,
                "run_id": outcome.run_id,
                "trace_id": context.trace_id,
                "status": outcome.status,
                "latency_seconds": round(latency, 3),
                "stage_seconds": {k: round(v, 3) for k, v in context.stages.items()},
                "llm_calls": outcome.llm_calls,
                "input_tokens": tokens_in,
                "output_tokens": tokens_out,
                "actual_cost_usd": cost.actual_usd,
                "estimated_cost_usd": cost.estimated_usd,
                "error": outcome.error,
            },
        )
        if self.store is None:
            return
        try:
            await self.store.save_record(
                RequestRecord(
                    id=context.request_id,
                    endpoint=context.endpoint,
                    route=outcome.route,
                    run_id=outcome.run_id,
                    trace_id=context.trace_id,
                    status=outcome.status,
                    error=outcome.error,
                    question=context.question,
                    paper_ids=json.dumps(context.paper_ids),
                    answer=outcome.answer,
                    claims=json.dumps(outcome.claims, ensure_ascii=False),
                    sources=json.dumps(outcome.sources, ensure_ascii=False),
                    latency_seconds=latency,
                    stage_seconds=json.dumps(context.stages),
                    llm_calls=outcome.llm_calls,
                    input_tokens=outcome.input_tokens,
                    output_tokens=outcome.output_tokens,
                    judge_input_tokens=outcome.judge_input_tokens,
                    judge_output_tokens=outcome.judge_output_tokens,
                    tool_calls=outcome.tool_calls,
                    judge_calls=outcome.judge_calls,
                    actual_cost_usd=cost.actual_usd,
                    estimated_cost_usd=cost.estimated_usd,
                )
            )
        except Exception:
            logger.exception("Could not store the request record")

    # -- feedback ----------------------------------------------------------------

    async def feedback(self, request: FeedbackRequest) -> FeedbackResponse:
        if self.store is None:
            raise FeedbackUnavailableError("Feedback storage is not initialized")
        record = await self.store.get_record(request.request_id)
        if record is None:
            raise RequestNotFoundError("No stored answer has this request id")
        claims: list[dict[str, Any]] = json.loads(record.claims or "[]")
        target_key, claim_text = "", ""
        if request.target == "statement":
            match = next(
                (
                    claim
                    for claim in claims
                    if claim["kind"] == "statement" and claim["index"] == request.statement_index
                ),
                None,
            )
            if match is None:
                raise FeedbackTargetError("The answer has no statement at this position")
            target_key, claim_text = str(request.statement_index), str(match["text"])
        elif request.target == "cell":
            match = next(
                (
                    claim
                    for claim in claims
                    if claim["kind"] == "cell"
                    and claim["paper_id"] == str(request.paper_id)
                    and claim["column"] == request.column
                ),
                None,
            )
            if match is None:
                raise FeedbackTargetError("The comparison table has no verified cell there")
            target_key, claim_text = f"{request.paper_id}|{request.column}", str(match["text"])
        rating = 1 if request.rating == "up" else -1
        entry = await self.store.upsert_feedback(
            request_id=record.id,
            target=request.target,
            target_key=target_key,
            claim_text=claim_text,
            rating=rating,
            comment=request.comment,
        )
        sent = False
        if record.trace_id and self.tracer.enabled:
            comment = request.comment
            if claim_text:
                comment = f"Claim: {claim_text}" + (f"\nNote: {comment}" if comment else "")
            sent = self.tracer.score(
                trace_id=record.trace_id,
                name="user_feedback" if request.target == "answer" else "claim_feedback",
                value=1 if rating > 0 else 0,
                score_id=uuid5(
                    NAMESPACE_URL, f"rpa-feedback:{record.id}:{request.target}:{target_key}"
                ).hex,
                comment=comment,
                metadata={
                    "request_id": record.id,
                    "target": request.target,
                    "target_key": target_key,
                },
            )
            if sent:
                await self.store.mark_sent(entry.id)
        logger.info(
            "feedback saved",
            extra={
                "event": "feedback_saved",
                "request_id": record.id,
                "target": request.target,
                "target_key": target_key,
                "rating": request.rating,
                "sent_to_langfuse": sent,
            },
        )
        return FeedbackResponse(
            id=UUID(entry.id),
            request_id=record.id,
            target=request.target,
            target_key=target_key,
            claim_text=claim_text,
            rating=request.rating,
            comment=entry.comment,
            sent_to_langfuse=sent,
            created_at=entry.created_at,
            updated_at=entry.updated_at,
        )

    # -- metrics ----------------------------------------------------------------

    async def recent(self, limit: int = 50) -> list[RequestSummary]:
        if self.store is None:
            raise FeedbackUnavailableError("Request storage is not initialized")
        records = await self.store.recent_records(limit)
        counts = await self.store.feedback_counts([record.id for record in records])
        return [record_summary(record, counts.get(record.id, (0, 0))) for record in records]

    async def summary(self, days: int = 7) -> MetricsSummary:
        if self.store is None:
            raise FeedbackUnavailableError("Request storage is not initialized")
        since = datetime.now(UTC) - timedelta(days=days)
        records = await self.store.recent_records(limit=10_000, since=since)
        counts = await self.store.feedback_counts([record.id for record in records])
        groups: dict[str, list[RequestRecord]] = defaultdict(list)
        for record in records:
            groups[record.route or record.endpoint].append(record)
        estimating = self.pricing.estimate_input_per_mtok is not None
        routes = []
        for route, items in sorted(groups.items()):
            ok = [item for item in items if item.status != "error"]
            latencies = sorted(item.latency_seconds for item in ok)
            routes.append(
                RouteSummary(
                    route=route,
                    requests=len(items),
                    errors=len(items) - len(ok),
                    latency_p50_seconds=_percentile(latencies, 50),
                    latency_p95_seconds=_percentile(latencies, 95),
                    mean_input_tokens=(
                        statistics.fmean(i.input_tokens + i.judge_input_tokens for i in ok)
                        if ok
                        else None
                    ),
                    mean_output_tokens=(
                        statistics.fmean(i.output_tokens + i.judge_output_tokens for i in ok)
                        if ok
                        else None
                    ),
                    total_actual_cost_usd=round(sum(i.actual_cost_usd for i in items), 6),
                    total_estimated_cost_usd=(
                        round(sum(i.estimated_cost_usd or 0.0 for i in items), 6)
                        if estimating
                        else None
                    ),
                    feedback_up=sum(counts.get(i.id, (0, 0))[0] for i in items),
                    feedback_down=sum(counts.get(i.id, (0, 0))[1] for i in items),
                )
            )
        return MetricsSummary(
            since=since,
            estimate_label=(self.pricing.estimate_label or "hosted model") if estimating else None,
            routes=routes,
        )

    def flush(self) -> None:
        self.tracer.flush()

    def shutdown(self) -> None:
        self.tracer.shutdown()


def _percentile(values: Sequence[float], percent: int) -> float | None:
    """Nearest-rank percentile of already sorted values."""

    if not values:
        return None
    rank = max(1, -(-percent * len(values) // 100))
    return round(values[min(rank, len(values)) - 1], 3)


def record_summary(record: RequestRecord, counts: tuple[int, int]) -> RequestSummary:
    return RequestSummary(
        id=record.id,
        created_at=record.created_at,
        endpoint=record.endpoint,
        route=record.route,
        run_id=record.run_id,
        trace_id=record.trace_id,
        status=record.status,
        question=record.question,
        latency_seconds=record.latency_seconds,
        stage_seconds=json.loads(record.stage_seconds or "{}"),
        llm_calls=record.llm_calls,
        input_tokens=record.input_tokens,
        output_tokens=record.output_tokens,
        judge_input_tokens=record.judge_input_tokens,
        judge_output_tokens=record.judge_output_tokens,
        tool_calls=record.tool_calls,
        judge_calls=record.judge_calls,
        actual_cost_usd=record.actual_cost_usd,
        estimated_cost_usd=record.estimated_cost_usd,
        feedback_up=counts[0],
        feedback_down=counts[1],
    )
