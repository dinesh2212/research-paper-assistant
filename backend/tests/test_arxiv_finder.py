"""arXiv paper finder (change request 2)."""

from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import UUID

import httpx
import pytest
from research_paper_assistant.arxiv_licences import is_redistributable
from research_paper_assistant.core.config import Settings
from research_paper_assistant.db import Database
from research_paper_assistant.evaluation.judge import JudgeError
from research_paper_assistant.main import create_app
from research_paper_assistant.models import ArxivSource
from research_paper_assistant.services.arxiv import (
    ArxivClient,
    ArxivError,
    ArxivLibrary,
    Candidate,
    FinderLimits,
    KeyTerm,
    PaperFinder,
    build_query,
    fallback_terms,
    parse_feed,
    tidy_terms,
    title_query,
)
from research_paper_assistant.services.papers import PaperService

from .conftest import StubHealthChecker
from .test_papers_api import make_pdf

CC_BY = "creativecommons.org/licenses/by/4.0/"
ARXIV_ONLY = "arxiv.org/licenses/nonexclusive-distrib/1.0/"
WORDS = ("adaptive", "retrieval", "generation", "graph", "agent", "survey")


def entry(arxiv_id: str, title: str, summary: str = "", year: str = "2024") -> str:
    return f"""<entry>
      <id>http://arxiv.org/abs/{arxiv_id}v2</id>
      <published>{year}-03-21T10:00:00Z</published>
      <title>{title}</title>
      <summary>  {summary}
        across lines  </summary>
      <author><name>Ada  Lovelace</name></author><author><name>Alan Turing</name></author>
      <arxiv:primary_category xmlns:arxiv="http://arxiv.org/schemas/atom" term="cs.CL"/>
    </entry>"""


def feed(*entries: str) -> str:
    return (
        '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">'
        + "".join(entries)
        + "</feed>"
    )


class WordEmbedder:
    """One dimension per word of interest, so overlap decides the meaning score."""

    model = "word-test"
    dimensions = len(WORDS) + 1

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1.0 if word in text.lower() else 0.0 for word in WORDS] + [0.1] for text in texts]


class StubWriter:
    def __init__(self, terms: list[KeyTerm] | Exception) -> None:
        self._terms = terms

    async def terms(self, question: str) -> list[KeyTerm]:
        if isinstance(self._terms, Exception):
            raise self._terms
        return self._terms


class StubArxiv:
    """Stands in for ArxivClient.search: answers by how many terms a query has."""

    def __init__(self, by_term_count: dict[int, list[Candidate]]) -> None:
        self.by_term_count = by_term_count
        self.queries: list[str] = []

    async def search(self, query: str, max_results: int) -> list[Candidate]:
        self.queries.append(query)
        return self.by_term_count.get(query.count(" AND ") + 1, [])[:max_results]


def paper(arxiv_id: str, text: str) -> Candidate:
    return Candidate(arxiv_id, text.title(), text, ("A. Author",), "2024", "cs.CL")


def finder(stub: StubArxiv, writer: StubWriter | None, **limits: Any) -> PaperFinder:
    return PaperFinder(
        cast(ArxivClient, stub),
        WordEmbedder(),
        writer,
        FinderLimits(**{"wanted": 3, "max_shown": 5, "min_score": 0.6, **limits}),
    )


TERMS = [
    KeyTerm("adaptive retrieval", ("when to retrieve",)),
    KeyTerm("generation"),
    KeyTerm("graph"),
]
QUESTION = "How does adaptive retrieval generation decide when to retrieve?"


# Parsing and query building


def test_the_feed_parser_keeps_papers_and_drops_error_entries() -> None:
    xml = feed(
        entry("2403.14403", "Adaptive-RAG:\n  Learning to Adapt", "Retrieval when needed"),
        entry("hep-th/9901001", "Old style"),
        "<entry><id>http://arxiv.org/api/errors#incorrect_id_format</id>"
        "<title>Error</title></entry>",
    )
    found = parse_feed(xml)
    assert [item.arxiv_id for item in found] == ["2403.14403", "hep-th/9901001"]
    first = found[0]
    assert first.title == "Adaptive-RAG: Learning to Adapt"
    assert first.summary == "Retrieval when needed across lines"
    assert first.authors == ("Ada Lovelace", "Alan Turing")
    assert (first.year, first.category) == ("2024", "cs.CL")
    with pytest.raises(ArxivError):
        parse_feed("not xml")


def test_terms_are_cleaned_before_they_go_into_a_query() -> None:
    terms = tidy_terms(
        [
            KeyTerm('RAG" OR ti:"x', ("retrieval-augmented generation", "rag", "c", "d")),
            KeyTerm("rag"),  # duplicate of a synonym above
            KeyTerm("one two three four five six seven"),  # too long
        ]
    )
    assert terms == [KeyTerm("RAG OR ti x", ("retrieval-augmented generation", "rag"))]
    assert build_query([KeyTerm("graph rag", ("graphrag",)), KeyTerm("summaries")]) == (
        '(ti:"graph rag" OR abs:"graph rag" OR ti:"graphrag" OR abs:"graphrag") '
        'AND (ti:"summaries" OR abs:"summaries")'
    )


def test_without_the_model_the_questions_main_words_are_used() -> None:
    phrases = [term.phrase for term in fallback_terms(QUESTION)]
    assert phrases[:2] == ["generation", "retrieval"]
    assert "how" not in phrases and "does" not in phrases


def test_licences_that_allow_sharing() -> None:
    assert is_redistributable("creativecommons.org/licenses/by/4.0/")
    assert is_redistributable("creativecommons.org/publicdomain/zero/1.0/")
    assert not is_redistributable("creativecommons.org/licenses/by-nc-sa/4.0/")
    assert not is_redistributable(ARXIV_ONLY)
    assert not is_redistributable("")


# The arXiv client


def arxiv_client(handler: Any, slept: list[float], clock: list[float] | None = None) -> ArxivClient:
    now = clock if clock is not None else [100.0]

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    return ArxivClient(
        httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        "https://export.arxiv.org/api/query",
        "https://arxiv.org",
        interval=3.0,
        sleep=sleep,
        clock=lambda: now[0],
    )


async def test_requests_wait_three_seconds_and_retry_when_arxiv_is_busy() -> None:
    calls: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 2:
            return httpx.Response(429, headers={"retry-after": "7"})
        return httpx.Response(200, text=feed(entry("2401.00001", "Graph retrieval")))

    slept: list[float] = []
    client = arxiv_client(handler, slept)
    assert len(await client.search('ti:"graph"', 30)) == 1
    await client.search('ti:"graph"', 30)
    # The second call waited its 3 s turn, then the 7 s arXiv asked for (which already
    # covers the next 3 s turn).
    assert slept == [3.0, 7.0]
    assert calls[0].url.params["sortBy"] == "relevance"
    assert calls[0].url.params["max_results"] == "30"
    assert "research-paper-assistant" in calls[0].headers["user-agent"]


async def test_a_refusal_or_a_non_pdf_is_an_arxiv_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/pdf/"):
            return httpx.Response(200, content=b"<html>captcha</html>")
        return httpx.Response(404)

    client = arxiv_client(handler, [])
    with pytest.raises(ArxivError, match="HTTP 404"):
        await client.search("x", 5)
    with pytest.raises(ArxivError, match="did not return a PDF"):
        await client.pdf("2401.00001", 1024)


async def test_licences_are_read_from_the_abstract_page_once() -> None:
    pages: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        pages.append(request.url.path)
        return httpx.Response(
            200,
            text=f'<a href="http://{ARXIV_ONLY}">unrelated link</a>'
            f'<a href="http://{CC_BY}" title="Rights to this article">view license</a>',
        )

    client = arxiv_client(handler, [])
    assert await client.licence("2401.00001") == CC_BY
    assert await client.licence("2401.00001") == CC_BY
    assert pages == ["/abs/2401.00001"]


# Searching


async def test_terms_are_dropped_from_the_least_important_until_ten_close_matches() -> None:
    close = [paper(f"2401.0000{n}", "adaptive retrieval generation") for n in range(3)]
    stub = StubArxiv({3: [paper("2401.00009", "graph only")], 2: close[:2], 1: close})
    result = await finder(stub, StubWriter(TERMS)).find(QUESTION, {})

    assert [round_.terms for round_ in result.rounds] == [
        ["adaptive retrieval", "generation", "graph"],
        ["adaptive retrieval", "generation"],
        ["adaptive retrieval"],
    ]
    assert all('abs:"when to retrieve"' in query for query in stub.queries)
    assert result.close_matches == 3 and result.note == ""
    assert [item.arxiv_id for item in result.offered][:3] == [c.arxiv_id for c in close]
    assert result.offered[-1].arxiv_id == "2401.00009"  # weakest last


async def test_stops_early_once_enough_and_lists_library_papers_apart() -> None:
    close = [paper(f"2401.0000{n}", "adaptive retrieval generation") for n in range(4)]
    stub = StubArxiv({3: close})
    result = await finder(stub, StubWriter(TERMS)).find(
        QUESTION, {"2401.00000": "paper-in-library"}
    )
    assert len(result.rounds) == 1
    assert [(item.arxiv_id, paper_id) for item, paper_id in result.in_library] == [
        ("2401.00000", "paper-in-library")
    ]
    assert "2401.00000" not in [item.arxiv_id for item in result.offered]


async def test_too_few_matches_are_reported_and_the_rounds_are_capped() -> None:
    stub = StubArxiv({3: [paper("2401.00001", "adaptive retrieval generation")]})
    finder_ = finder(stub, StubWriter(TERMS), max_rounds=2)
    result = await finder_.find(QUESTION, {})
    assert len(result.rounds) == 2
    assert result.note == "Only 1 close match found; the rest are broader."
    assert "2401.00001" in finder_.offered and "2499.99999" not in finder_.offered


async def test_the_list_is_capped_and_the_model_failing_falls_back_to_words() -> None:
    many = [paper(f"2401.000{n:02d}", "adaptive retrieval generation") for n in range(12)]
    stub = StubArxiv({1: many, 2: many, 3: many, 4: many, 5: many, 6: many})
    result = await finder(stub, StubWriter(JudgeError("bad reply"))).find(QUESTION, {})
    assert len(result.offered) == 5
    assert result.terms == fallback_terms(QUESTION)


async def test_a_typed_title_is_looked_up_and_listed_first() -> None:
    title = "Graph Agent: A Survey"
    exact = Candidate("2401.00050", title, "unrelated words", ("A",), "2024", "cs.CL")
    close = [paper(f"2401.0000{n}", "graph agent survey retrieval") for n in range(3)]

    class TitleArxiv(StubArxiv):
        async def search(self, query: str, max_results: int) -> list[Candidate]:
            if query == 'ti:"Graph Agent A Survey"':
                self.queries.append(query)
                return [exact]
            return await super().search(query, max_results)

    stub = TitleArxiv({1: close, 2: close, 3: close})
    result = await finder(stub, StubWriter(TERMS)).find(title, {})
    assert stub.queries[0] == 'ti:"Graph Agent A Survey"'
    assert result.offered[0].arxiv_id == "2401.00050"
    # The title lookup is not one of the key-term rounds.
    assert result.rounds[0].terms == [term.phrase for term in TERMS]


def test_questions_and_short_topics_are_not_looked_up_as_titles() -> None:
    assert title_query(QUESTION) is None
    assert title_query("graph rag") is None
    assert title_query('Self-RAG: "Learning" to Retrieve') == 'ti:"Self-RAG Learning to Retrieve"'


# Loading into the library


class StubSite:
    def __init__(self, licences: dict[str, str], pdfs: dict[str, bytes]) -> None:
        self.licences = licences
        self.pdfs = pdfs

    async def licence(self, arxiv_id: str) -> str:
        return self.licences.get(arxiv_id, "")

    async def pdf(self, arxiv_id: str, max_bytes: int) -> bytes:
        if arxiv_id not in self.pdfs:
            raise ArxivError("arXiv answered HTTP 404")
        return self.pdfs[arxiv_id]


def library(
    database: Database, papers: PaperService, site: StubSite, now: list[datetime] | None = None
) -> ArxivLibrary:
    clock = now or [datetime(2026, 12, 17, tzinfo=UTC)]
    return ArxivLibrary(database, papers, cast(ArxivClient, site), 1024 * 1024, lambda: clock[0])


async def test_loading_stores_papers_once_and_respects_demo_licences(
    database: Database, paper_service: PaperService
) -> None:
    site = StubSite(
        {"2401.00001": CC_BY, "2401.00002": ARXIV_ONLY},
        {"2401.00001": make_pdf("Open paper"), "2401.00002": make_pdf("Closed paper")},
    )
    loader = library(database, paper_service, site)

    first = await loader.load(["2401.00001", "2401.00003"], demo=True)
    # No licence found: not shared on the demo.
    assert [(item.status, item.licence) for item in first] == [
        ("loaded", CC_BY),
        ("skipped", ""),
    ]
    again = await loader.load(["2401.00001", "2401.00002"], demo=True)
    assert [item.status for item in again] == ["exists", "skipped"]
    assert again[0].paper_id == first[0].paper_id
    # On a PC any licence is fine.
    local = await loader.load(["2401.00002", "2401.00003"], demo=False)
    assert [item.status for item in local] == ["loaded", "failed"]
    assert local[1].detail == "arXiv answered HTTP 404"
    assert await loader.known() == {
        "2401.00001": first[0].paper_id,
        "2401.00002": local[0].paper_id,
    }
    assert await loader.added_count() == 1


async def test_a_pdf_that_was_already_uploaded_is_linked_not_copied(
    database: Database, paper_service: PaperService, client: httpx.AsyncClient
) -> None:
    pdf = make_pdf("Uploaded by hand")
    uploaded = await client.post(
        "/api/v1/papers", files={"file": ("mine.pdf", pdf, "application/pdf")}
    )
    loader = library(database, paper_service, StubSite({"2401.00005": CC_BY}, {"2401.00005": pdf}))
    (outcome,) = await loader.load(["2401.00005"], demo=True)
    assert (outcome.status, outcome.paper_id) == ("exists", uploaded.json()["id"])
    # Not loaded by a visitor, so the demo never removes it.
    assert await loader.added_count() == 0


async def test_the_demo_removes_unused_and_least_recently_used_added_papers(
    database: Database, paper_service: PaperService
) -> None:
    ids = [f"2401.0001{n}" for n in range(4)]
    site = StubSite(dict.fromkeys(ids, CC_BY), {i: make_pdf(f"Paper {i}") for i in ids})
    now = [datetime(2026, 12, 1, tzinfo=UTC)]
    loader = library(database, paper_service, site, now)
    loaded = {}
    for arxiv_id in ids[:3]:
        (outcome,) = await loader.load([arxiv_id], demo=True)
        loaded[arxiv_id] = outcome.paper_id
        now[0] += timedelta(days=1)

    # The first paper is used again, so the second is now the least recently used.
    now[0] = datetime(2026, 12, 10, tzinfo=UTC)
    await paper_service.mark_used([UUID(cast(str, loaded[ids[0]]))])
    async with database.session() as session:
        row = await session.get(ArxivSource, loaded[ids[0]])
        assert row is not None
        row.last_used_at = now[0]
        await session.commit()

    removed = await loader.tidy_demo(max_added=2, unused_days=14, room_for=1)
    assert removed == [loaded[ids[1]], loaded[ids[2]]]

    now[0] = datetime(2026, 12, 30, tzinfo=UTC)  # 20 days unused
    assert await loader.tidy_demo(max_added=100, unused_days=14) == [loaded[ids[0]]]


async def test_demo_retention_preserves_starters_and_does_not_evict_for_a_rejected_load(
    database: Database, paper_service: PaperService
) -> None:
    starter, older, closed, newer = "2310.11511", "2401.00001", "2401.00002", "2401.00003"
    site = StubSite(
        {starter: CC_BY, older: CC_BY, closed: ARXIV_ONLY, newer: CC_BY},
        {i: make_pdf(f"Paper {i}") for i in (starter, older, newer)},
    )
    now = [datetime(2026, 12, 1, tzinfo=UTC)]
    loader = library(database, paper_service, site, now)
    await loader.load([starter], demo=True, demo_max_added=1)
    await loader.load([older], demo=True, demo_max_added=1)
    now[0] += timedelta(days=1)

    (outcome,) = await loader.load([closed], demo=True, demo_max_added=1)
    assert outcome.status == "skipped"
    assert set(await loader.known()) == {starter, older}

    await loader.load([newer], demo=True, demo_max_added=1)
    assert set(await loader.known()) == {starter, newer}
    now[0] += timedelta(days=20)
    await loader.tidy_demo(1, 14)
    assert set(await loader.known()) == {starter}


# Routes


@pytest.fixture
async def finder_app(
    settings: Settings, paper_service: PaperService, database: Database
) -> AsyncIterator[tuple[httpx.AsyncClient, Settings]]:
    yield await _app(settings, paper_service, database)


async def _app(
    settings: Settings, paper_service: PaperService, database: Database, **overrides: Any
) -> tuple[httpx.AsyncClient, Settings]:
    app_settings = Settings(**{**settings.model_dump(), **overrides})
    app = create_app(
        settings=app_settings, health_checker=StubHealthChecker(), paper_service=paper_service
    )
    close = [paper(f"2401.0002{n}", "adaptive retrieval generation") for n in range(3)]
    app.state.arxiv_finder = finder(StubArxiv({3: close}), StubWriter(TERMS))
    site = StubSite(
        {"2401.00020": CC_BY, "2401.00021": ARXIV_ONLY, "2401.00022": CC_BY},
        {item.arxiv_id: make_pdf(item.arxiv_id) for item in close},
    )
    app.state.arxiv_library = library(database, paper_service, site)
    app.state.arxiv_finder.arxiv = cast(ArxivClient, _Combined(StubArxiv({3: close}), site))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
    return client, app_settings


class _Combined:
    def __init__(self, search: StubArxiv, site: StubSite) -> None:
        self._search = search
        self._site = site

    async def search(self, query: str, max_results: int) -> Sequence[Candidate]:
        return await self._search.search(query, max_results)

    async def licence(self, arxiv_id: str) -> str:
        return await self._site.licence(arxiv_id)


async def test_search_then_licence_then_load_through_the_api(
    finder_app: tuple[httpx.AsyncClient, Settings],
) -> None:
    client, _ = finder_app
    found = (await client.post("/api/v1/arxiv/search", json={"question": QUESTION})).json()
    assert [item["arxiv_id"] for item in found["papers"]] == [
        "2401.00020",
        "2401.00021",
        "2401.00022",
    ]
    first = found["papers"][0]
    assert first["url"] == "https://arxiv.org/abs/2401.00020" and first["weak"] is False
    assert found["terms"][0] == {"phrase": "adaptive retrieval", "synonyms": ["when to retrieve"]}
    assert (found["open_licence_only"], found["max_per_load"]) == (False, 10)

    licence = await client.get("/api/v1/arxiv/licence/2401.00021")
    assert licence.json() == {
        "arxiv_id": "2401.00021",
        "licence": ARXIV_ONLY,
        "redistributable": False,
    }
    assert (await client.get("/api/v1/arxiv/licence/2499.00001")).status_code == 404
    assert (
        await client.post("/api/v1/arxiv/load", json={"arxiv_ids": ["2499.00001"]})
    ).status_code == 400

    loaded = await client.post("/api/v1/arxiv/load", json={"arxiv_ids": ["2401.00020"]})
    (result,) = loaded.json()["results"]
    assert result["status"] == "loaded" and result["licence"] == CC_BY
    papers = (await client.get("/api/v1/papers")).json()
    assert [item["id"] for item in papers] == [result["paper_id"]]


async def test_the_demo_limits_papers_per_load_and_charges_units(
    settings: Settings, paper_service: PaperService, database: Database
) -> None:
    client, _ = await _app(
        settings,
        paper_service,
        database,
        demo_mode=True,
        rate_limit_enabled=True,
        rate_limit_per_hour=5,
        arxiv_demo_max_per_load=2,
    )
    await client.post("/api/v1/arxiv/search", json={"question": QUESTION})  # 1 unit
    too_many = await client.post(
        "/api/v1/arxiv/load", json={"arxiv_ids": ["2401.00020", "2401.00021", "2401.00022"]}
    )
    assert too_many.status_code == 422
    # One loads (2 units), one is skipped for its licence (refunded): 3 of 5 used.
    loaded = await client.post(
        "/api/v1/arxiv/load", json={"arxiv_ids": ["2401.00020", "2401.00021"]}
    )
    assert [item["status"] for item in loaded.json()["results"]] == ["loaded", "skipped"]
    assert (
        await client.post("/api/v1/arxiv/search", json={"question": QUESTION})
    ).status_code == 200
    over = await client.post("/api/v1/arxiv/load", json={"arxiv_ids": ["2401.00022"]})
    assert over.status_code == 429


async def test_the_finder_answers_503_when_switched_off(client: httpx.AsyncClient) -> None:
    response = await client.post("/api/v1/arxiv/search", json={"question": QUESTION})
    assert response.status_code == 503
