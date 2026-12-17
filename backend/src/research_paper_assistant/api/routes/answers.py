"""Generate an answer from explicitly selected ready papers."""

import logging
from typing import Annotated, cast

from fastapi import APIRouter, Depends, HTTPException, Request

from research_paper_assistant.api.rate_limit import charge
from research_paper_assistant.api.selection import check_selection
from research_paper_assistant.observability.service import (
    Observability,
    Outcome,
    statement_claims,
)
from research_paper_assistant.schemas.answers import AnswerResponse
from research_paper_assistant.schemas.retrieval import RetrievalRequest
from research_paper_assistant.services.answers import AnswerService, GenerationError
from research_paper_assistant.services.indexing import IndexingError
from research_paper_assistant.services.papers import PaperNotFoundError, PaperStateError

router = APIRouter(prefix="/answers", tags=["answers"])
logger = logging.getLogger(__name__)


async def get_answer_service(request: Request) -> AnswerService:
    service = getattr(request.app.state, "answer_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Answer service is not initialized")
    return cast(AnswerService, service)


async def get_observability(request: Request) -> Observability:
    observability = getattr(request.app.state, "observability", None)
    if observability is None:
        # Requests still work without a database; they are just not recorded.
        observability = Observability()
        request.app.state.observability = observability
    return cast(Observability, observability)


def source_snapshot(response: AnswerResponse) -> list[dict[str, object]]:
    return [
        {
            "source_id": source.source_id,
            "paper_id": str(source.paper_id),
            "paper_title": source.paper_title,
            "page_number": source.page_number,
        }
        for source in response.sources
    ]


@router.post("", response_model=AnswerResponse)
async def answer(
    request: RetrievalRequest,
    service: Annotated[AnswerService, Depends(get_answer_service)],
    observability: Annotated[Observability, Depends(get_observability)],
    http: Request,
) -> AnswerResponse:
    check_selection(http, request.paper_ids)
    charge(http, 1)
    context = observability.begin(
        "answers", request.question, request.paper_ids, trace_name="answer"
    )
    try:
        response = await service.answer(request, context.trace)
    except Exception as exc:
        await observability.finish(
            context,
            Outcome(status="error", route="single_pass", error=f"{type(exc).__name__}: {exc}"),
        )
        if isinstance(exc, PaperNotFoundError):
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if isinstance(exc, PaperStateError):
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if isinstance(exc, IndexingError | GenerationError):
            logger.exception("Answer request failed")
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        if isinstance(exc, TimeoutError):
            raise HTTPException(status_code=503, detail="Retrieval timed out; try again.") from exc
        raise
    usage = response.usage
    context.stages.update(retrieval=usage.retrieval_seconds, generation=usage.generation_seconds)
    await observability.finish(
        context,
        Outcome(
            status="insufficient_evidence" if response.insufficient_evidence else "completed",
            route="single_pass",
            answer=response.answer,
            claims=[] if response.insufficient_evidence else statement_claims(response.answer),
            sources=source_snapshot(response),
            llm_calls=usage.llm_calls,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        ),
    )
    return response.model_copy(
        update={
            "request_id": context.request_id,
            "trace_id": context.trace_id,
            "trace_url": observability.trace_url(context.trace_id),
            "cost": observability.cost(usage.input_tokens, usage.output_tokens),
        }
    )
