"""Section-aware chunking: heading detection from PDF font data, and token windows.

Chunks still never cross a page, so every citation keeps a single page number.
They do break at section headings, carry the section title in their payload,
and mark the references section so retrieval can down-weight it.
"""

import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import UUID, uuid5

import pymupdf

from research_paper_assistant.services.extraction import (
    ExtractionError,
    PageText,
    TextChunk,
    chunk_pages,
    normalize_text,
    ordered_text_blocks,
)

KNOWN_SECTIONS = {
    "abstract",
    "introduction",
    "related work",
    "background",
    "preliminaries",
    "method",
    "methods",
    "methodology",
    "approach",
    "model",
    "experiments",
    "experimental setup",
    "evaluation",
    "results",
    "discussion",
    "limitations",
    "conclusion",
    "conclusions",
    "future work",
    "acknowledgments",
    "acknowledgements",
    "references",
    "bibliography",
    "appendix",
}
REFERENCE_SECTIONS = {"references", "bibliography", "reference", "works cited", "literature cited"}

_NUMBERED = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVXLC]+\.|[A-Z]\.)\s+(?=\S)")
_CAPTION = re.compile(r"^(?:fig(?:ure)?|table|algorithm|eq(?:uation)?)\.?\s*\d", re.IGNORECASE)
BOLD_FLAG = 16


@dataclass(frozen=True)
class Heading:
    page_number: int
    offset: int  # character offset in the page's normalized text
    title: str
    is_references: bool


@dataclass(frozen=True)
class _Line:
    page_number: int
    text: str
    size: float
    bold: bool


class TokenOffsets(Protocol):
    """Anything that can return (start, end) character offsets for each token."""

    def offsets(self, text: str) -> list[tuple[int, int]]: ...


def bare_title(title: str) -> str:
    """Lowercase heading text without its numbering or trailing punctuation."""

    return _NUMBERED.sub("", title).strip().rstrip(":.").strip().lower()


def is_heading(text: str, size: float, bold: bool, body_size: float) -> bool:
    """Heuristic test for one text line, using its font size and weight."""

    words = text.split()
    if not 1 <= len(words) <= 12 or len(text) > 80 or not any(c.isalpha() for c in text):
        return False
    if _CAPTION.match(text) or text.endswith((",", ";")):
        return False
    bare = bare_title(text)
    larger = body_size > 0 and size >= body_size * 1.1
    if bare in KNOWN_SECTIONS or bare.startswith("appendix"):
        return bold or larger or text.isupper() or bool(_NUMBERED.match(text))
    if text.endswith("."):
        return False
    return bool(_NUMBERED.match(text)) and (bold or larger)


def _read_lines(path: Path, page_numbers: set[int]) -> list[_Line]:
    lines: list[_Line] = []
    try:
        with pymupdf.open(path) as document:  # type: ignore[no-untyped-call]
            for index in range(document.page_count):
                if index + 1 not in page_numbers:
                    continue
                # Same order as the page text, so heading offsets line up.
                for block in ordered_text_blocks(document.load_page(index)):
                    for line in block.get("lines", []):
                        spans = [s for s in line.get("spans", []) if str(s.get("text", "")).strip()]
                        if not spans:
                            continue
                        lines.append(
                            _Line(
                                page_number=index + 1,
                                text=normalize_text(
                                    "".join(str(s.get("text", "")) for s in line.get("spans", []))
                                ),
                                size=max(float(s.get("size", 0)) for s in spans),
                                bold=all(
                                    int(s.get("flags", 0)) & BOLD_FLAG
                                    or "bold" in str(s.get("font", "")).lower()
                                    for s in spans
                                ),
                            )
                        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise ExtractionError("Unable to read section headings from the stored PDF") from exc
    return lines


def detect_headings(path: Path, pages: Sequence[PageText]) -> list[Heading]:
    """Find section headings and their positions in the extracted page text."""

    page_text = {page.page_number: page.text for page in pages}
    lines = _read_lines(path, set(page_text))
    if not lines:
        return []
    sizes: Counter[float] = Counter()
    for line in lines:
        sizes[round(line.size, 1)] += len(line.text)
    body_size = sizes.most_common(1)[0][0]
    first_page = min(page_text)
    title_size = max(line.size for line in lines if line.page_number == first_page)

    headings: list[Heading] = []
    cursors: dict[int, int] = {}
    for line in lines:
        if not line.text or not is_heading(line.text, line.size, line.bold, body_size):
            continue
        bare = bare_title(line.text)
        # The paper title is the largest text on the first page; it is not a section.
        if (
            line.page_number == first_page
            and line.size >= title_size - 0.1
            and title_size > body_size
            and bare not in KNOWN_SECTIONS
        ):
            continue
        text = page_text[line.page_number]
        offset = text.find(line.text, cursors.get(line.page_number, 0))
        if offset < 0:
            continue
        cursors[line.page_number] = offset + len(line.text)
        headings.append(Heading(line.page_number, offset, line.text, bare in REFERENCE_SECTIONS))
    return headings


def _estimate_windows(
    text: str, lo: int, hi: int, chunk_tokens: int, overlap_tokens: int
) -> list[tuple[int, int]]:
    """The original ~4 characters/token windows, restricted to text[lo:hi]."""

    size, overlap = chunk_tokens * 4, overlap_tokens * 4
    windows: list[tuple[int, int]] = []
    start = lo
    while start < hi:
        end = min(start + size, hi)
        if end < hi:
            boundary = text.rfind(" ", start + max(size // 2, overlap + 1), end)
            if boundary > start:
                end = boundary
        windows.append((start, end))
        if end == hi:
            break
        start = max(start + 1, end - overlap)
    return windows


def _token_windows(
    text: str,
    lo: int,
    hi: int,
    chunk_tokens: int,
    overlap_tokens: int,
    tokenizer: TokenOffsets,
) -> list[tuple[int, int]]:
    """Windows of at most chunk_tokens real tokens, preferring whitespace cuts."""

    tokens = [(lo + a, lo + b) for a, b in tokenizer.offsets(text[lo:hi]) if b > a]
    if not tokens:
        return [(lo, hi)] if text[lo:hi].strip() else []
    ends = [end for _, end in tokens]
    windows: list[tuple[int, int]] = []
    count = len(tokens)
    first = 0
    while first < count:
        last = min(first + chunk_tokens, count)
        start, end = tokens[first][0], tokens[last - 1][1]
        if last < count:
            floor = tokens[min(first + max(chunk_tokens // 2, overlap_tokens + 1), last - 1)][0]
            boundary = text.rfind(" ", floor, end)
            if boundary > start:
                cut = bisect_right(ends, boundary)
                if cut > first:
                    end, last = boundary, cut
        # Tokenization changes at substring boundaries and after trimming spaces.
        # Count the actual excerpt rather than trusting offsets from the full page.
        while len(tokenizer.offsets(text[start:end].strip())) > chunk_tokens:
            last -= 1
            if last <= first:
                raise ExtractionError(
                    "CHUNK_TOKENS is too small for a complete token at this text boundary"
                )
            end = tokens[last - 1][1]
        windows.append((start, end))
        if last >= count:
            break
        first = max(first + 1, last - overlap_tokens)
    return windows


def chunk_document(
    paper_id: UUID,
    pages: Sequence[PageText],
    chunk_tokens: int = 700,
    overlap_tokens: int = 100,
    headings: Sequence[Heading] | None = None,
    tokenizer: TokenOffsets | None = None,
) -> list[TextChunk]:
    """Chunk pages, optionally breaking at headings and counting real tokens.

    With neither headings nor a tokenizer this is exactly ``chunk_pages``, so the
    original pipeline stays reproducible. Chunk ids keep the page:index scheme.
    """

    if headings is None and tokenizer is None:
        return chunk_pages(paper_id, list(pages), chunk_tokens, overlap_tokens)
    if chunk_tokens < 1 or not 0 <= overlap_tokens < chunk_tokens:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size")

    by_page: dict[int, list[Heading]] = {}
    for item in sorted(headings or [], key=lambda entry: (entry.page_number, entry.offset)):
        by_page.setdefault(item.page_number, []).append(item)

    chunks: list[TextChunk] = []
    current: Heading | None = None
    for page in pages:
        segments: list[tuple[int, int, Heading | None]] = []
        start = 0
        for found in by_page.get(page.page_number, []):
            if found.offset > start:
                segments.append((start, found.offset, current))
            current, start = found, found.offset
        segments.append((start, len(page.text), current))

        index = 0
        for lo, hi, heading in segments:
            windows = (
                _estimate_windows(page.text, lo, hi, chunk_tokens, overlap_tokens)
                if tokenizer is None
                else _token_windows(page.text, lo, hi, chunk_tokens, overlap_tokens, tokenizer)
            )
            for a, b in windows:
                text = page.text[a:b].strip()
                if not text:
                    continue
                chunks.append(
                    TextChunk(
                        id=str(uuid5(paper_id, f"{page.page_number}:{index}")),
                        page_number=page.page_number,
                        chunk_index=index,
                        text=text,
                        section=None if heading is None else heading.title,
                        is_references=heading is not None and heading.is_references,
                    )
                )
                index += 1
    return chunks
