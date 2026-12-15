"""Paper library routes."""

import re
from typing import Annotated
from uuid import UUID

from anyio import to_thread
from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status

from research_paper_assistant.api.dependencies import get_paper_service, require_library_admin
from research_paper_assistant.schemas.papers import PageTextResponse, PaperDetail, PaperSummary
from research_paper_assistant.services.extraction import ExtractionError, extract_pages
from research_paper_assistant.services.papers import (
    DuplicatePaperError,
    InvalidPdfError,
    PaperCleanupError,
    PaperNotFoundError,
    PaperService,
    PaperStateError,
    PdfTooLargeError,
)

router = APIRouter(prefix="/papers", tags=["papers"])
AdminOnly = [Depends(require_library_admin)]


@router.get("", response_model=list[PaperSummary])
async def list_papers(
    paper_service: Annotated[PaperService, Depends(get_paper_service)],
) -> list[PaperSummary]:
    """Return the paper library, newest first."""

    papers = await paper_service.list_papers()
    return [PaperSummary.model_validate(paper) for paper in papers]


@router.post(
    "", response_model=PaperDetail, status_code=status.HTTP_201_CREATED, dependencies=AdminOnly
)
async def upload_paper(
    file: Annotated[UploadFile, File(description="Text-based research paper PDF")],
    paper_service: Annotated[PaperService, Depends(get_paper_service)],
) -> PaperDetail:
    """Validate and store one research-paper PDF."""

    try:
        paper = await paper_service.create_paper(file)
    except PdfTooLargeError as exc:
        raise HTTPException(status_code=status.HTTP_413_CONTENT_TOO_LARGE, detail=str(exc)) from exc
    except DuplicatePaperError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except InvalidPdfError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return PaperDetail.model_validate(paper)


@router.post(
    "/{paper_id}/retry",
    response_model=PaperDetail,
    status_code=status.HTTP_202_ACCEPTED,
    dependencies=AdminOnly,
)
async def retry_ingestion(
    paper_id: UUID,
    paper_service: Annotated[PaperService, Depends(get_paper_service)],
) -> PaperDetail:
    """Requeue a failed ingestion after its underlying problem is resolved."""

    try:
        paper = await paper_service.retry_ingestion(paper_id)
    except PaperNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PaperStateError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return PaperDetail.model_validate(paper)


@router.get("/{paper_id}", response_model=PaperDetail)
async def get_paper(
    paper_id: UUID,
    paper_service: Annotated[PaperService, Depends(get_paper_service)],
) -> PaperDetail:
    """Return detailed metadata for one paper."""

    try:
        paper = await paper_service.get_paper(paper_id)
    except PaperNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return PaperDetail.model_validate(paper)


@router.get("/{paper_id}/pages/{page_number}", response_model=PageTextResponse)
async def get_page_text(
    paper_id: UUID,
    page_number: int,
    paper_service: Annotated[PaperService, Depends(get_paper_service)],
) -> PageTextResponse:
    """Return the extracted text of one page of a ready paper (read-only)."""

    # Keep the stored PDF alive until its text has been copied.
    async with paper_service.paper_lock(paper_id):
        try:
            paper = await paper_service.get_paper(paper_id)
        except PaperNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        if paper.status != "ready":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail=f"Paper is {paper.status}, not ready"
            )
        if not 1 <= page_number <= paper.page_count:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Page {page_number} is outside 1-{paper.page_count}",
            )
        try:
            pages = await to_thread.run_sync(extract_pages, paper_service.stored_path(paper))
        except ExtractionError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        text = next((page.text for page in pages if page.page_number == page_number), "")
        return PageTextResponse(
            paper_id=paper_id,
            paper_title=paper.title,
            page_number=page_number,
            page_count=paper.page_count,
            text=text,
        )


@router.get(
    "/{paper_id}/file",
    response_class=Response,
    responses={200: {"content": {"application/pdf": {}}, "description": "The stored PDF"}},
)
async def get_paper_file(
    paper_id: UUID,
    paper_service: Annotated[PaperService, Depends(get_paper_service)],
) -> Response:
    """Return the stored PDF of a ready paper, for the in-page source viewer (read-only)."""

    # Read the whole file under the lock so a concurrent delete cannot cut it short.
    async with paper_service.paper_lock(paper_id):
        try:
            paper = await paper_service.get_paper(paper_id)
        except PaperNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        if paper.status != "ready":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT, detail=f"Paper is {paper.status}, not ready"
            )
        try:
            content = await to_thread.run_sync(paper_service.stored_path(paper).read_bytes)
        except OSError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The stored PDF could not be read",
            ) from exc
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", paper.original_filename).strip("._") or "paper"
    if not name.lower().endswith(".pdf"):
        name += ".pdf"
    return Response(
        content,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{name}"',
            # The bytes of a stored paper never change; a re-upload gets a new id.
            "Cache-Control": "private, max-age=86400, immutable",
        },
    )


@router.delete("/{paper_id}", status_code=status.HTTP_204_NO_CONTENT, dependencies=AdminOnly)
async def delete_paper(
    paper_id: UUID,
    paper_service: Annotated[PaperService, Depends(get_paper_service)],
) -> Response:
    """Delete one paper and its locally stored PDF."""

    try:
        await paper_service.delete_paper(paper_id)
    except PaperNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PaperCleanupError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    return Response(status_code=status.HTTP_204_NO_CONTENT)
