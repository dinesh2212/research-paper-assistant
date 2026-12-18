"""Read-only search over selected papers: cited passages without answer generation."""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from research_paper_assistant.api.dependencies import get_retrieval_service
from research_paper_assistant.api.rate_limit import charge
from research_paper_assistant.api.selection import check_selection
from research_paper_assistant.schemas.retrieval import RetrievalRequest, RetrievalResponse
from research_paper_assistant.services.indexing import IndexingError
from research_paper_assistant.services.papers import PaperNotFoundError, PaperStateError
from research_paper_assistant.services.retrieval import RetrievalService

router = APIRouter(prefix="/search", tags=["search"])
logger = logging.getLogger(__name__)


@router.post("", response_model=RetrievalResponse)
async def search(
    request: RetrievalRequest,
    service: Annotated[RetrievalService, Depends(get_retrieval_service)],
    http: Request,
) -> RetrievalResponse:
    """Return the passages the answer pipeline would cite, ranked, for the selected papers.

    Unlike ``/debug/retrieval`` this endpoint is always available; it is what the MCP
    server's ``search_papers`` tool calls.
    """

    check_selection(http, request.paper_ids)
    charge(http, 1)
    try:
        return await service.retrieve(request)
    except PaperNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PaperStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except IndexingError as exc:
        logger.exception("Search failed")
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except TimeoutError as exc:
        raise HTTPException(status_code=503, detail="Search timed out; try again.") from exc
