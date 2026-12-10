"""User feedback on answers, and the request metrics recorded for each answer."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from research_paper_assistant.api.dependencies import require_library_admin
from research_paper_assistant.api.routes.answers import get_observability
from research_paper_assistant.observability.service import (
    FeedbackTargetError,
    FeedbackUnavailableError,
    Observability,
    RequestNotFoundError,
)
from research_paper_assistant.schemas.observability import (
    FeedbackRequest,
    FeedbackResponse,
    MetricsSummary,
    RequestSummary,
)

router = APIRouter(tags=["feedback and metrics"])
ObservabilityDep = Annotated[Observability, Depends(get_observability)]


@router.post("/feedback", response_model=FeedbackResponse)
async def give_feedback(
    request: FeedbackRequest, observability: ObservabilityDep
) -> FeedbackResponse:
    """Rate an answer, a statement or a comparison cell; rating a target again replaces it."""

    try:
        return await observability.feedback(request)
    except FeedbackUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RequestNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FeedbackTargetError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get(
    "/metrics/requests",
    response_model=list[RequestSummary],
    dependencies=[Depends(require_library_admin)],
)
async def recent_requests(
    observability: ObservabilityDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 50,
) -> list[RequestSummary]:
    """The most recent requests with their timings, tokens, cost and feedback counts."""

    try:
        return await observability.recent(limit)
    except FeedbackUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/metrics/summary", response_model=MetricsSummary)
async def metrics_summary(
    observability: ObservabilityDep,
    days: Annotated[int, Query(ge=1, le=365)] = 7,
) -> MetricsSummary:
    """Per-route request counts, latency percentiles, tokens, cost and feedback."""

    try:
        return await observability.summary(days)
    except FeedbackUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
