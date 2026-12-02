"""Extraction, page citations, and chunk coverage tests."""

from pathlib import Path
from uuid import UUID, uuid4

import pymupdf
import pytest
from research_paper_assistant.core.config import Settings
from research_paper_assistant.services.extraction import (
    ExtractionError,
    PageText,
    chunk_pages,
    clean_title,
    detect_title,
    extract_pages,
    normalize_text,
)


def test_normalization_preserves_paragraphs_and_scientific_content() -> None:
    assert normalize_text("  ﬁndings\x00\t  x² = 4\n continue\n\n Next\u00a0part\u00ad ") == (
        "findings x² = 4 continue\n\nNext part"
    )


def test_extraction_keeps_physical_page_numbers_and_skips_blanks(tmp_path: Path) -> None:
    path = tmp_path / "pages.pdf"
    with pymupdf.open() as doc:  # type: ignore[no-untyped-call]
        doc.new_page().insert_text((72, 72), "First page evidence")
        doc.new_page()
        doc.new_page().insert_text((72, 72), "Third page evidence")
        doc.save(path)
    pages = extract_pages(path)
    assert [(page.page_number, page.text) for page in pages] == [
        (1, "First page evidence"),
        (3, "Third page evidence"),
    ]


@pytest.mark.parametrize("image_only", [False, True])
def test_empty_and_scanned_pdf_fail_with_ocr_explanation(tmp_path: Path, image_only: bool) -> None:
    path = tmp_path / "unreadable.pdf"
    with pymupdf.open() as doc:  # type: ignore[no-untyped-call]
        page = doc.new_page()
        if image_only:
            # A synthetic raster page: no extractable text layer.
            pixmap = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 16, 16), False)  # type: ignore[no-untyped-call]
            pixmap.clear_with(255)  # type: ignore[no-untyped-call]
            page.insert_image((0, 0, 200, 200), pixmap=pixmap)
        doc.save(path)
    with pytest.raises(ExtractionError, match="Scanned or empty PDFs require OCR"):
        extract_pages(path)


def test_corrupt_or_missing_stored_pdf_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(ExtractionError, match="Unable to extract"):
        extract_pages(tmp_path / "missing.pdf")


def test_chunk_coverage_overlap_and_stable_citation_ids() -> None:
    paper_id = uuid4()
    text = " ".join(f"evidence{index:04d}" for index in range(1000))
    pages = [PageText(2, text), PageText(5, "A short final page.")]
    chunks = chunk_pages(paper_id, pages)
    assert chunks == chunk_pages(paper_id, pages)
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    for chunk in chunks:
        assert UUID(chunk.id).version == 5
        assert len(chunk.text) <= 2800
    first_page = [chunk for chunk in chunks if chunk.page_number == 2]
    starts = [text.index(chunk.text) for chunk in first_page]
    assert starts[0] == 0
    assert starts[-1] + len(first_page[-1].text) == len(text)
    for previous, current, chunk in zip(starts, starts[1:], first_page, strict=False):
        assert 399 <= previous + len(chunk.text) - current <= 400
    assert chunks[-1].page_number == 5
    assert chunks[-1].text == pages[-1].text
    assert chunks[-1].chunk_index == 0
    assert chunk_pages(uuid4(), pages)[0].id != chunks[0].id


def test_unbroken_text_chunks_progress_without_losing_characters() -> None:
    chunks = chunk_pages(uuid4(), [PageText(1, "x" * 7200)])
    assert [len(chunk.text) for chunk in chunks] == [2800, 2800, 2400]


def test_invalid_chunk_configuration_is_rejected() -> None:
    with pytest.raises(ValueError, match="overlap"):
        chunk_pages(uuid4(), [], 100, 100)
    with pytest.raises(ValueError, match="CHUNK_OVERLAP_TOKENS"):
        Settings(chunk_tokens=100, chunk_overlap_tokens=100)


BODY_LINES = [
    "We study grounded question answering over scientific papers in detail.",
    "Our method retrieves passages and validates every citation it returns.",
    "Experiments cover three domains and report retrieval and answer quality.",
]


def write_paper(
    path: Path,
    headings: list[tuple[str, float]],
    metadata_title: str = "",
    stamp: str = "",
) -> None:
    with pymupdf.open() as doc:  # type: ignore[no-untyped-call]
        page = doc.new_page()
        y = 90.0
        for text, size in headings:
            page.insert_text((72, y), text, fontsize=size)
            y += size * 1.3
        y += 24
        for line in BODY_LINES:
            page.insert_text((72, y), line, fontsize=10)
            y += 14
        if stamp:
            page.insert_text((30, 600), stamp, fontsize=20, rotate=90)
        if metadata_title:
            doc.set_metadata({"title": metadata_title})
        doc.save(path)


def detect(path: Path) -> str | None:
    with pymupdf.open(path) as doc:  # type: ignore[no-untyped-call]
        return detect_title(doc)


def test_title_prefers_usable_pdf_metadata(tmp_path: Path) -> None:
    path = tmp_path / "2405.01234v2.pdf"
    write_paper(
        path, [("A Different Heading Here", 18)], metadata_title="Attention Is All You Need"
    )
    assert detect(path) == "Attention Is All You Need"


@pytest.mark.parametrize(
    "junk",
    [
        "Untitled",
        "Microsoft Word - draft.docx",
        "paper_final.pdf",
        "2405.01234v2",
        "doi:10.1/x",
        "10.1234/example.paper",
    ],
)
def test_placeholder_metadata_falls_back_to_first_page_heading(tmp_path: Path, junk: str) -> None:
    path = tmp_path / "paper.pdf"
    write_paper(path, [("Grounded Answers for Research Papers", 18)], metadata_title=junk)
    assert detect(path) == "Grounded Answers for Research Papers"


def test_multi_line_heading_is_joined(tmp_path: Path) -> None:
    path = tmp_path / "paper.pdf"
    write_paper(path, [("Citation-Grounded Retrieval", 18), ("for Scientific Literature", 18)])
    assert detect(path) == "Citation-Grounded Retrieval for Scientific Literature"


def test_small_caps_heading_preserves_words_and_spaces(tmp_path: Path) -> None:
    path = tmp_path / "small-caps.pdf"
    with pymupdf.open() as document:  # type: ignore[no-untyped-call]
        page = document.new_page()
        x = 72.0
        for text, size in [("B", 18), ("LOCK", 14), (" ", 18), ("D", 18), ("IFFUSION", 14)]:
            page.insert_text((x, 90), text, fontsize=size)
            x += float(pymupdf.get_text_length(text, fontsize=size))
        for index, text in enumerate(BODY_LINES):
            page.insert_text((72, 150 + index * 14), text, fontsize=10)
        document.save(path)
    assert detect(path) == "BLOCK DIFFUSION"


def test_uniform_text_and_rotated_stamps_produce_no_title(tmp_path: Path) -> None:
    uniform = tmp_path / "uniform.pdf"
    write_paper(uniform, [])
    assert detect(uniform) is None
    stamped = tmp_path / "stamped.pdf"
    write_paper(stamped, [], stamp="arXiv:2405.01234v2 [cs.CL] 1 May 2024")
    assert detect(stamped) is None


def test_clean_title_normalizes_whitespace_and_rejects_short_text() -> None:
    assert clean_title("  Learning   to  Rank\n Papers. ") == "Learning to Rank Papers"
    assert clean_title("abc") is None
    assert clean_title(None) is None


def _write_lines(page: pymupdf.Page, x: float, y: float, lines: list[str]) -> None:
    for index, line in enumerate(lines):
        page.insert_text((x, y + index * 14), line, fontsize=10)


def test_two_column_pages_are_read_column_by_column(tmp_path: Path) -> None:
    path = tmp_path / "two-column.pdf"
    with pymupdf.open() as doc:  # type: ignore[no-untyped-call]
        page = doc.new_page(width=612, height=792)
        page.insert_text((150, 60), "A Spanning Paper Title", fontsize=16)
        _write_lines(page, 54, 110, ["Left one alpha", "Left one beta"])
        _write_lines(page, 54, 170, ["Left two gamma", "Left two delta"])
        _write_lines(page, 318, 110, ["Right one epsilon", "Right one zeta"])
        _write_lines(page, 318, 170, ["Right two eta", "Right two theta"])
        page.insert_text(
            (54, 260), "Figure 1: A caption that runs across both of the columns here", fontsize=10
        )
        _write_lines(page, 54, 300, ["Left three iota"])
        _write_lines(page, 318, 300, ["Right three kappa"])
        doc.save(path)
    (only,) = extract_pages(path)
    order = [
        "A Spanning Paper Title",
        "Left one alpha",
        "Left two delta",
        "Right one epsilon",
        "Right two theta",
        "Figure 1",
        "Left three iota",
        "Right three kappa",
    ]
    positions = [only.text.index(marker) for marker in order]
    assert positions == sorted(positions)
    # Lines of the two columns are never interleaved.
    assert "alpha Right" not in only.text and "beta Left one" not in only.text


def test_single_column_pages_keep_top_to_bottom_order(tmp_path: Path) -> None:
    path = tmp_path / "one-column.pdf"
    with pymupdf.open() as doc:  # type: ignore[no-untyped-call]
        page = doc.new_page(width=612, height=792)
        page.insert_text((72, 300), "Second paragraph of body text that runs wide", fontsize=10)
        page.insert_text((72, 100), "First paragraph of body text that runs wide", fontsize=10)
        page.insert_text((420, 760), "7", fontsize=9)
        doc.save(path)
    (only,) = extract_pages(path)
    assert only.text.index("First paragraph") < only.text.index("Second paragraph")
    assert only.text.endswith("7")
