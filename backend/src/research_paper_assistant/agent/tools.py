"""Typed tools over the existing services, scoped to the papers the user selected.

Every passage a tool returns is registered as numbered evidence. The model cites
those numbers; the agent never accepts a citation it did not hand out, and a tool
can never reach a paper outside the selection.
"""

import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

from anyio import to_thread
from pydantic import BaseModel, ValidationError

from research_paper_assistant.agent.llm import tool_spec
from research_paper_assistant.agent.schemas import (
    GetMetadataInput,
    GetPageInput,
    ListPapersInput,
    SearchPapersInput,
)
from research_paper_assistant.schemas.retrieval import RetrievalRequest
from research_paper_assistant.services.extraction import ExtractionError, extract_pages
from research_paper_assistant.services.papers import PaperService
from research_paper_assistant.services.retrieval import RetrievalService

PAGE_EXCERPT_CHARS = 4000
PASSAGE_PREVIEW_CHARS = 600
TOOL_INPUTS: dict[str, type[BaseModel]] = {
    "search_papers": SearchPapersInput,
    "get_page": GetPageInput,
    "list_papers": ListPapersInput,
    "get_metadata": GetMetadataInput,
}
TOOL_SPECS = [tool_spec(name, model) for name, model in TOOL_INPUTS.items()]


@dataclass(frozen=True)
class PaperRef:
    key: str
    id: str
    title: str
    original_filename: str
    page_count: int


@dataclass
class ToolOutcome:
    content: str
    evidence: list[dict[str, Any]]
    valid: bool
    new_ids: list[int]


def _preview(text: str) -> str:
    if len(text) <= PASSAGE_PREVIEW_CHARS:
        return text
    return text[:PASSAGE_PREVIEW_CHARS].rsplit(" ", 1)[0] + " …"


def scope_from_refs(refs: list[dict[str, Any]]) -> dict[str, PaperRef]:
    return {ref["key"]: PaperRef(**ref) for ref in refs}


def add_evidence(
    evidence: list[dict[str, Any]], item: dict[str, Any]
) -> tuple[list[dict[str, Any]], int]:
    """Register ``item`` once; the same chunk or page keeps its first id."""

    for existing in evidence:
        same_chunk = item["chunk_id"] is not None and existing["chunk_id"] == item["chunk_id"]
        same_page = (
            item["origin"] == "page"
            and existing["origin"] == "page"
            and existing["paper_id"] == item["paper_id"]
            and existing["page_number"] == item["page_number"]
        )
        if same_chunk or same_page:
            return evidence, int(existing["id"])
    new_id = len(evidence) + 1
    return [*evidence, {**item, "id": new_id}], new_id


class PaperTools:
    def __init__(
        self, papers: PaperService, retrieval: RetrievalService, page_cache_size: int = 8
    ) -> None:
        self.papers = papers
        self.retrieval = retrieval
        self._page_cache: OrderedDict[str, dict[int, str]] = OrderedDict()
        self._page_cache_size = page_cache_size

    async def search(
        self,
        query: str,
        refs: list[PaperRef],
        k: int,
        evidence: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[int]]:
        # One retrieval per paper, so one paper's passages cannot crowd out another's.
        sources = []
        for ref in refs:
            response = await self.retrieval.retrieve(
                RetrievalRequest(question=query, paper_ids=[UUID(ref.id)], limit=k)
            )
            sources.extend(response.sources)
        key_by_id = {ref.id: ref.key for ref in refs}
        ids: list[int] = []
        for source in sources:
            evidence, evidence_id = add_evidence(
                evidence,
                {
                    "paper_key": key_by_id[str(source.paper_id)],
                    "paper_id": str(source.paper_id),
                    "paper_title": source.paper_title,
                    "page_number": source.page_number,
                    "chunk_id": str(source.chunk_id),
                    "excerpt": source.excerpt,
                    "score": source.score,
                    "section": source.section,
                    "origin": "search",
                },
            )
            ids.append(evidence_id)
        return evidence, ids

    async def _pages(self, ref: PaperRef) -> dict[int, str]:
        cached = self._page_cache.get(ref.id)
        if cached is not None:
            self._page_cache.move_to_end(ref.id)
            return cached
        paper = await self.papers.get_paper(UUID(ref.id))
        path: Path = self.papers.stored_path(paper)
        pages = await to_thread.run_sync(extract_pages, path)
        text_by_page = {page.page_number: page.text for page in pages}
        self._page_cache[ref.id] = text_by_page
        while len(self._page_cache) > self._page_cache_size:
            self._page_cache.popitem(last=False)
        return text_by_page

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        scope: dict[str, PaperRef],
        evidence: list[dict[str, Any]],
    ) -> ToolOutcome:
        """Run one tool call. Invalid calls return an error the model can correct."""

        def error(message: str) -> ToolOutcome:
            return ToolOutcome(json.dumps({"error": message}), evidence, False, [])

        def paper(key: str) -> PaperRef | None:
            return scope.get(key.strip().upper())

        model = TOOL_INPUTS.get(name)
        if model is None:
            return error(f"unknown tool {name!r}; use one of {sorted(TOOL_INPUTS)}")
        try:
            args = model.model_validate(arguments)
        except ValidationError as exc:
            return error(f"invalid arguments: {exc.errors(include_url=False)}")

        if isinstance(args, ListPapersInput):
            listing = [
                {"paper": ref.key, "title": ref.title, "pages": ref.page_count}
                for ref in scope.values()
            ]
            return ToolOutcome(json.dumps(listing, ensure_ascii=False), evidence, True, [])

        if isinstance(args, GetMetadataInput):
            ref = paper(args.paper)
            if ref is None:
                return error(f"paper {args.paper!r} is not selected; use one of {list(scope)}")
            body = {
                "paper": ref.key,
                "title": ref.title,
                "file_name": ref.original_filename,
                "pages": ref.page_count,
            }
            return ToolOutcome(json.dumps(body, ensure_ascii=False), evidence, True, [])

        if isinstance(args, GetPageInput):
            ref = paper(args.paper)
            if ref is None:
                return error(f"paper {args.paper!r} is not selected; use one of {list(scope)}")
            if args.page > ref.page_count:
                return error(f"{ref.key} has {ref.page_count} pages")
            try:
                pages = await self._pages(ref)
            except ExtractionError as exc:
                return error(str(exc))
            text = pages.get(args.page)
            if text is None:
                return error(f"page {args.page} of {ref.key} has no extractable text")
            evidence, evidence_id = add_evidence(
                evidence,
                {
                    "paper_key": ref.key,
                    "paper_id": ref.id,
                    "paper_title": ref.title,
                    "page_number": args.page,
                    "chunk_id": None,
                    "excerpt": text[:PAGE_EXCERPT_CHARS],
                    "score": None,
                    "section": None,
                    "origin": "page",
                },
            )
            body = {
                "evidence": evidence_id,
                "paper": ref.key,
                "page": args.page,
                "text": text[:PAGE_EXCERPT_CHARS],
                "truncated": len(text) > PAGE_EXCERPT_CHARS,
            }
            return ToolOutcome(
                json.dumps(body, ensure_ascii=False),
                evidence,
                True,
                [evidence_id],
            )

        assert isinstance(args, SearchPapersInput)
        refs: list[PaperRef] = []
        for key in args.papers or list(scope):
            ref = paper(key)
            if ref is None:
                return error(f"paper {key!r} is not selected; use one of {list(scope)}")
            if ref not in refs:
                refs.append(ref)
        evidence, ids = await self.search(args.query, refs, args.k, evidence)
        by_id = {item["id"]: item for item in evidence}
        passages = [
            {
                "evidence": evidence_id,
                "paper": by_id[evidence_id]["paper_key"],
                "page": by_id[evidence_id]["page_number"],
                "section": by_id[evidence_id]["section"],
                # A preview keeps the model's context small; extraction sees the full text.
                "text": _preview(str(by_id[evidence_id]["excerpt"])),
            }
            for evidence_id in ids
        ]
        content = json.dumps(passages or {"result": "no passages found"}, ensure_ascii=False)
        return ToolOutcome(content, evidence, True, ids)
