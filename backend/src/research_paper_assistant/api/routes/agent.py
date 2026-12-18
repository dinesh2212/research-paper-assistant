"""Routed answers: the fast single-pass pipeline or the agent, as JSON or a live stream."""

import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Annotated, cast
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from research_paper_assistant.agent.llm import AgentModelError
from research_paper_assistant.agent.schemas import (
    AgentEvent,
    AgentRequest,
    AgentResponse,
    AgentRunStatus,
    PlanDecision,
)
from research_paper_assistant.agent.service import (
    AgentRunNotFoundError,
    AgentRunStateError,
    AgentService,
)
from research_paper_assistant.api.rate_limit import agent_units, charge
from research_paper_assistant.api.selection import check_selection
from research_paper_assistant.services.answers import GenerationError
from research_paper_assistant.services.indexing import IndexingError
from research_paper_assistant.services.papers import PaperNotFoundError, PaperStateError

router = APIRouter(prefix="/agent", tags=["agent"])
logger = logging.getLogger(__name__)


async def get_agent_service(request: Request) -> AgentService:
    service = getattr(request.app.state, "agent_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Agent service is not initialized")
    return cast(AgentService, service)


Service = Annotated[AgentService, Depends(get_agent_service)]


def to_http(exc: Exception) -> HTTPException:
    if isinstance(exc, PaperNotFoundError | AgentRunNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, PaperStateError | AgentRunStateError):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, IndexingError | GenerationError | AgentModelError):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, TimeoutError):
        return HTTPException(status_code=503, detail="The request timed out; try again.")
    raise exc


MODEL_FAILURES = (IndexingError, GenerationError, AgentModelError, TimeoutError)


def sse(
    events: AsyncIterator[AgentEvent], refund: Callable[[], None] = lambda: None
) -> StreamingResponse:
    """Stream events as server-sent events; failures become a final ``error`` event."""

    async def body() -> AsyncIterator[str]:
        try:
            async for event in events:
                yield f"event: {event.type}\ndata: {json.dumps(event.data, ensure_ascii=False)}\n\n"
        except Exception as exc:
            if isinstance(exc, MODEL_FAILURES):
                refund()
            try:
                detail = to_http(exc).detail
            except Exception:
                logger.exception("Agent stream failed")
                detail = "The agent failed unexpectedly."
            yield f"event: error\ndata: {json.dumps({'detail': detail})}\n\n"

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/config")
async def agent_config(request: Request, service: Service) -> dict[str, object]:
    """Tell the web app the agent is available. The route exists only when it is enabled."""

    info = getattr(request.app.state, "agent_info", {})
    return {
        "enabled": True,
        "provider": info.get("provider"),
        "model": info.get("model"),
        "max_verify_rounds": service.limits.max_verify_rounds,
        "timeout_seconds": service.limits.timeout_seconds,
    }


@router.post("/answers", response_model=AgentResponse)
async def answer(request: AgentRequest, service: Service, http: Request) -> AgentResponse:
    check_selection(http, request.paper_ids)
    refund = charge(http, agent_units(http, request.mode))
    try:
        return await service.run(request)
    except Exception as exc:
        if isinstance(exc, MODEL_FAILURES):
            refund()  # the model service failed, not the visitor
        if not isinstance(exc, PaperNotFoundError | PaperStateError | TimeoutError):
            logger.exception("Agent request failed")
        raise to_http(exc) from exc


@router.post("/answers/stream")
async def answer_stream(
    request: AgentRequest, service: Service, http: Request
) -> StreamingResponse:
    check_selection(http, request.paper_ids)
    refund = charge(http, agent_units(http, request.mode))
    return sse(service.detached(service.stream(request)), refund)


@router.post("/runs/{run_id}/resume", response_model=AgentResponse)
async def resume(run_id: UUID, decision: PlanDecision, service: Service) -> AgentResponse:
    try:
        return await service.resume_run(run_id, decision)
    except Exception as exc:
        raise to_http(exc) from exc


@router.post("/runs/{run_id}/resume/stream")
async def resume_stream(
    run_id: UUID, decision: PlanDecision, service: Service
) -> StreamingResponse:
    return sse(service.detached(service.resume(run_id, decision)))


@router.get("/runs/{run_id}", response_model=AgentRunStatus)
async def run_status(run_id: UUID, service: Service) -> AgentRunStatus:
    try:
        return await service.status(run_id)
    except Exception as exc:
        raise to_http(exc) from exc
