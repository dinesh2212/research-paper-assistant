"""Page-preserving PDF extraction and deterministic, bounded text chunks."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID, uuid5

import pymupdf


class ExtractionError(Exception):
    """The PDF cannot supply usable text without unsupported OCR."""


@dataclass(frozen=True)
class PageText:
    page_number: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    id: str
    page_number: int
    chunk_index: int
    text: str
    section: str | None = None
    is_references: bool = False


def normalize_text(text: str) -> str:
    """Normalize Unicode and whitespace while preserving paragraph breaks."""

    # Compatibility normalization (NFKC) would turn x² into x2 and H₂O into
    # H2O. Preserve scientific symbols; expand only typographic ligatures.
    text = unicodedata.normalize("NFC", text).translate(
        {
            ord("ﬀ"): "ff",
            ord("ﬁ"): "fi",
            ord("ﬂ"): "fl",
            ord("ﬃ"): "ffi",
            ord("ﬄ"): "ffl",
            ord("ﬅ"): "st",
            ord("ﬆ"): "st",
        }
    )
    text = text.replace("\x00", "").replace("\u00ad", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    paragraphs = re.split(r"\n\s*\n", text)
    return "\n\n".join(" ".join(part.split()) for part in paragraphs if part.strip())


def _block_text(block: dict[str, Any]) -> str:
    return "\n".join(
        "".join(str(span.get("text", "")) for span in line.get("spans", []))
        for line in block.get("lines", [])
    )


def ordered_text_blocks(page: Any) -> list[dict[str, Any]]:
    """Return a page's text blocks in reading order, column by column.

    PyMuPDF's ``sort=True`` text mode lays a page out line by line across its full
    width, which interleaves the lines of two-column papers. Blocks are a column's
    paragraphs, so ordering whole blocks keeps each column intact: on a two-column
    page, blocks spanning both columns (title, wide figures, footers) split the page
    into bands, and each band is read left column first, then right. Other pages
    are read top to bottom.
    """

    data: dict[str, Any] = page.get_text("dict")
    blocks = [
        block
        for block in data.get("blocks", [])
        if block.get("type") == 0 and _block_text(block).strip()
    ]
    rect = page.rect
    middle = rect.x0 + rect.width / 2
    gutter = rect.width * 0.02
    left: list[dict[str, Any]] = []
    right: list[dict[str, Any]] = []
    spanning: list[dict[str, Any]] = []
    for block in blocks:
        x0, _, x1, _ = block["bbox"]
        if x1 <= middle + gutter:
            left.append(block)
        elif x0 >= middle - gutter:
            right.append(block)
        else:
            spanning.append(block)

    def top(block: dict[str, Any]) -> tuple[float, float]:
        return (round(float(block["bbox"][1]), 1), float(block["bbox"][0]))

    def size(group: list[dict[str, Any]]) -> int:
        return sum(len(_block_text(block)) for block in group)

    total = size(blocks) or 1
    two_column = (
        len(left) >= 2
        and len(right) >= 2
        and size(left) >= 0.15 * total
        and size(right) >= 0.15 * total
    )
    if not two_column:
        return sorted(blocks, key=top)

    ordered: list[dict[str, Any]] = []
    left.sort(key=top)
    right.sort(key=top)
    for divider in sorted(spanning, key=top):
        limit = float(divider["bbox"][1])
        ordered.extend(block for block in left if float(block["bbox"][1]) < limit)
        ordered.extend(block for block in right if float(block["bbox"][1]) < limit)
        left = [block for block in left if float(block["bbox"][1]) >= limit]
        right = [block for block in right if float(block["bbox"][1]) >= limit]
        ordered.append(divider)
    return ordered + left + right


def page_text(page: Any) -> str:
    """Extract one page's text in reading order (see ``ordered_text_blocks``)."""

    return "\n".join(_block_text(block) for block in ordered_text_blocks(page))


def extract_pages(path: Path) -> list[PageText]:
    """Read physical PDF pages (1-based), skipping blank/image-only pages.

    Mixed PDFs retain extractable text only. A wholly image-only or empty PDF
    fails clearly; no OCR, header removal, or page renumbering is performed.
    """

    pages: list[PageText] = []
    try:
        with pymupdf.open(path) as document:  # type: ignore[no-untyped-call]
            if document.needs_pass:
                raise ExtractionError("Password-protected PDFs are not supported")
            for index in range(document.page_count):
                page = document.load_page(index)
                text = normalize_text(page_text(page))
                if any(character.isalnum() for character in text):
                    pages.append(PageText(page_number=index + 1, text=text))
    except ExtractionError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise ExtractionError("Unable to extract text from the stored PDF") from exc
    if not pages:
        raise ExtractionError(
            "No extractable text found. Scanned or empty PDFs require OCR, "
            "which is not supported yet."
        )
    return pages


def chunk_pages(
    paper_id: UUID,
    pages: list[PageText],
    chunk_tokens: int = 700,
    overlap_tokens: int = 100,
) -> list[TextChunk]:
    """Split within pages using ~4 characters/token for English research prose.

    These are token estimates, not Qwen tokenizer counts. End cuts prefer
    whitespace; overlap is approximately the configured character budget.
    Exact normalized source substrings and deterministic UUIDs retain citations.
    """

    if chunk_tokens < 1 or not 0 <= overlap_tokens < chunk_tokens:
        raise ValueError("Chunk size must be positive and overlap smaller than chunk size")
    size, overlap = chunk_tokens * 4, overlap_tokens * 4
    chunks: list[TextChunk] = []
    for page in pages:
        start = 0
        page_index = 0
        while start < len(page.text):
            end = min(start + size, len(page.text))
            if end < len(page.text):
                # Only prefer a boundary near the end; long words still advance.
                boundary = page.text.rfind(" ", start + max(size // 2, overlap + 1), end)
                if boundary > start:
                    end = boundary
            text = page.text[start:end].strip()
            if text:
                chunks.append(
                    TextChunk(
                        id=str(uuid5(paper_id, f"{page.page_number}:{page_index}")),
                        page_number=page.page_number,
                        chunk_index=page_index,
                        text=text,
                    )
                )
                page_index += 1
            if end == len(page.text):
                break
            start = max(start + 1, end - overlap)
    return chunks


_PLACEHOLDER_TITLES = {"untitled", "title", "no title", "unknown", "abstract", "paper"}
_FILE_LIKE = re.compile(r"\.(pdf|docx?|tex|dvi|ps|rtf)$", re.IGNORECASE)
_ARXIV_ID = re.compile(r"^(arxiv:)?\d{4}\.\d{4,5}(v\d+)?$", re.IGNORECASE)
_DOI = re.compile(r"^10\.\d{4,9}/\S+$", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]{2,}")


def clean_title(candidate: str | None) -> str | None:
    """Return a normalized title, or None when the text looks like a placeholder."""

    if not candidate:
        return None
    title = " ".join(normalize_text(candidate).split()).strip(" .,:;-")
    lowered = title.lower()
    if (
        not 4 <= len(title) <= 300
        or lowered in _PLACEHOLDER_TITLES
        or lowered.startswith(("microsoft word -", "doi:", "doi "))
        or "://" in title
        or _FILE_LIKE.search(title)
        or _ARXIV_ID.match(title)
        or _DOI.match(title)
        or len(_WORD.findall(title)) < 2
    ):
        return None
    return title


def _first_page_heading(page: Any) -> str | None:
    """Find the largest horizontal text near the top of page 1, if it stands out.

    The heading must be at least 20% larger than the dominant body font, so
    uniformly typeset pages (and rotated margin stamps such as arXiv IDs) never
    produce a title.
    """

    data: dict[str, Any] = page.get_text("dict", sort=True)
    lines: list[tuple[float, float, float, str]] = []
    characters_by_size: Counter[float] = Counter()
    for block in data.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            direction = line.get("dir", (1.0, 0.0))
            if abs(direction[0] - 1.0) > 0.01 or abs(direction[1]) > 0.01:
                continue
            spans = [span for span in line.get("spans", []) if span.get("text", "").strip()]
            if not spans:
                continue
            for span in spans:
                characters_by_size[round(float(span["size"]), 1)] += len(span["text"].strip())
            size = round(max(float(span["size"]) for span in spans), 1)
            top_y, bottom_y = float(line["bbox"][1]), float(line["bbox"][3])
            # Font changes can split a single word into multiple spans (small caps).
            # Keep the PDF's own spaces, including whitespace-only spans.
            text = "".join(span.get("text", "") for span in line.get("spans", []))
            lines.append((size, top_y, bottom_y, text))
    if not lines:
        return None
    body_size = characters_by_size.most_common(1)[0][0]
    upper_half = float(page.rect.height) / 2
    candidates = [line for line in lines if line[1] < upper_half and line[0] >= body_size * 1.2]
    if not candidates:
        return None
    heading_size = max(line[0] for line in candidates)
    heading_lines = sorted(
        (line for line in candidates if abs(line[0] - heading_size) < 0.6),
        key=lambda line: line[1],
    )
    selected = [heading_lines[0]]
    for line in heading_lines[1:]:
        # Stop at the first large vertical gap: later lines belong to other headings.
        if line[1] - selected[-1][2] > heading_size * 1.5:
            break
        selected.append(line)
    return clean_title(" ".join(line[3] for line in selected))


def detect_title(document: Any) -> str | None:
    """Prefer usable PDF metadata, then a distinct first-page heading."""

    metadata = document.metadata or {}
    title = clean_title(str(metadata.get("title") or ""))
    if title is not None:
        return title
    if document.page_count < 1:
        return None
    return _first_page_heading(document.load_page(0))
