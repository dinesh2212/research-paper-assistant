"""arXiv paper finder routes (change request 2).

POST /arxiv/search   find arXiv papers for a question (1 request unit)
GET  /arxiv/licence  the licence of a paper the last searches offered
POST /arxiv/load     download chosen papers into the library (demo: units per paper)

Only papers a recent search offered can have their licence looked up or be loaded, so
the server never fetches arbitrary arXiv pages on a visitor's behalf.
"""

from typing import cast

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, Field

from research_paper_assistant.api.rate_limit import charge
from research_paper_assistant.arxiv_licences import is_redistributable
from research_paper_assistant.core.config import Settings
from research_paper_assistant.services.arxiv import (
    ArxivError,
    ArxivLibrary,
    PaperFinder,
)

router = APIRouter(prefix="/arxiv", tags=["arxiv"])


class FinderRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class FinderTerm(BaseModel):
    phrase: str
    synonyms: list[str]


class FinderRound(BaseModel):
    terms: list[str]
    results: int
    new: int


class FinderPaper(BaseModel):
    arxiv_id: str
    title: str
    authors: list[str]
    year: str
    category: str
    summary: str
    score: float
    weak: bool
    url: str


class LibraryMatch(BaseModel):
    arxiv_id: str
    title: str
    paper_id: str
    score: float


class FinderResponse(BaseModel):
    terms: list[FinderTerm]
    rounds: list[FinderRound]
    papers: list[FinderPaper]
    in_library: list[LibraryMatch]
    close_matches: int
    note: str
    # The demo loads only papers whose licence allows sharing them.
    open_licence_only: bool
    max_per_load: int


class LicenceResponse(BaseModel):
    arxiv_id: str
    licence: str
    redistributable: bool


class LoadRequest(BaseModel):
    arxiv_ids: list[str] = Field(min_length=1, max_length=30)


class LoadResult(BaseModel):
    arxiv_id: str
    status: str
    detail: str
    paper_id: str | None
    licence: str


class LoadResponse(BaseModel):
    results: list[LoadResult]


def _settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


def _finder(request: Request) -> tuple[PaperFinder, ArxivLibrary]:
    finder = getattr(request.app.state, "arxiv_finder", None)
    library = getattr(request.app.state, "arxiv_library", None)
    if finder is None or library is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The arXiv finder is switched off",
        )
    return cast(PaperFinder, finder), cast(ArxivLibrary, library)


def _max_per_load(settings: Settings) -> int:
    return settings.arxiv_demo_max_per_load if settings.demo_mode else settings.arxiv_max_per_load


@router.post("/search", response_model=FinderResponse)
async def search_arxiv(body: FinderRequest, request: Request) -> FinderResponse:
    finder, library = _finder(request)
    settings = _settings(request)
    refund = charge(request, 1)
    try:
        result = await finder.find(body.question.strip(), await library.known())
    except ArxivError as exc:
        refund()
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"The arXiv search failed: {exc}. Try again in a minute.",
        ) from exc
    min_score = result.min_score
    return FinderResponse(
        terms=[
            FinderTerm(phrase=term.phrase, synonyms=list(term.synonyms)) for term in result.terms
        ],
        rounds=[
            FinderRound(terms=item.terms, results=item.results, new=item.new)
            for item in result.rounds
        ],
        papers=[
            FinderPaper(
                arxiv_id=item.arxiv_id,
                title=item.title,
                authors=list(item.authors),
                year=item.year,
                category=item.category,
                summary=item.summary,
                score=item.score,
                weak=item.score < min_score,
                url=f"{settings.arxiv_site_url.rstrip('/')}/abs/{item.arxiv_id}",
            )
            for item in result.offered
        ],
        in_library=[
            LibraryMatch(
                arxiv_id=item.arxiv_id, title=item.title, paper_id=paper_id, score=item.score
            )
            for item, paper_id in result.in_library
        ],
        close_matches=result.close_matches,
        note=result.note,
        open_licence_only=settings.demo_mode,
        max_per_load=_max_per_load(settings),
    )


@router.get("/licence/{arxiv_id:path}", response_model=LicenceResponse)
async def arxiv_licence(arxiv_id: str, request: Request) -> LicenceResponse:
    finder, _ = _finder(request)
    if arxiv_id not in finder.offered:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Search for the paper first"
        )
    try:
        licence = await finder.arxiv.licence(arxiv_id)
    except ArxivError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    return LicenceResponse(
        arxiv_id=arxiv_id, licence=licence, redistributable=is_redistributable(licence)
    )


@router.post("/load", response_model=LoadResponse)
async def load_arxiv(body: LoadRequest, request: Request) -> LoadResponse:
    finder, library = _finder(request)
    settings = _settings(request)
    ids = list(dict.fromkeys(body.arxiv_ids))
    limit = _max_per_load(settings)
    if len(ids) > limit:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Load at most {limit} papers at a time",
        )
    unknown = [arxiv_id for arxiv_id in ids if arxiv_id not in finder.offered]
    if unknown:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Search for these papers first: {', '.join(unknown)}",
        )
    units = settings.arxiv_demo_paper_units if settings.demo_mode else 0
    refunds = []
    if units:
        try:
            for _ in ids:
                refunds.append(charge(request, units))
        except HTTPException:
            for refund in refunds:
                refund()
            raise
    outcomes = await library.load(
        ids,
        demo=settings.demo_mode,
        demo_max_added=settings.arxiv_demo_max_added,
        demo_unused_days=settings.arxiv_demo_unused_days,
    )
    for refund, outcome in zip(refunds, outcomes, strict=False):
        if outcome.status != "loaded":
            refund()  # nothing new was stored, so the visitor keeps the units
    return LoadResponse(
        results=[
            LoadResult(
                arxiv_id=outcome.arxiv_id,
                status=outcome.status,
                detail=outcome.detail,
                paper_id=outcome.paper_id,
                licence=outcome.licence,
            )
            for outcome in outcomes
        ]
    )
