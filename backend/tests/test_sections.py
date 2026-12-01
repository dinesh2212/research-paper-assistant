"""Section-aware chunking, heading detection and real-token windows."""

import re
from pathlib import Path
from uuid import uuid4, uuid5

import pymupdf
import pytest
from research_paper_assistant.services.extraction import PageText, chunk_pages, extract_pages
from research_paper_assistant.services.sections import (
    Heading,
    bare_title,
    chunk_document,
    detect_headings,
    is_heading,
)
from research_paper_assistant.services.tokens import HuggingFaceTokenizer, load_tokenizer
from tokenizers import Tokenizer, models, pre_tokenizers


class WhitespaceTokenizer:
    """One token per run of non-space characters."""

    def offsets(self, text: str) -> list[tuple[int, int]]:
        return [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]


def test_defaults_reproduce_original_chunking() -> None:
    paper_id = uuid4()
    pages = [PageText(1, "alpha " * 900), PageText(2, "beta " * 50)]
    assert chunk_document(paper_id, pages, 700, 100) == chunk_pages(paper_id, pages, 700, 100)


def test_chunks_break_at_headings_and_carry_sections_across_pages() -> None:
    paper_id = uuid4()
    page_one = "Intro text here. 2 Method We train a model."
    method_at = page_one.index("2 Method")
    pages = [PageText(1, page_one), PageText(2, "More method detail. References [1] A. Author.")]
    references_at = pages[1].text.index("References")
    headings = [
        Heading(1, 0, "Intro", False),
        Heading(1, method_at, "2 Method", False),
        Heading(2, references_at, "References", True),
    ]
    chunks = chunk_document(paper_id, pages, 700, 100, headings=headings)

    assert [(c.page_number, c.section, c.is_references) for c in chunks] == [
        (1, "Intro", False),
        (1, "2 Method", False),
        (2, "2 Method", False),
        (2, "References", True),
    ]
    assert chunks[1].text.startswith("2 Method")
    assert [c.chunk_index for c in chunks] == [0, 1, 0, 1]
    assert chunks[3].id == str(uuid5(paper_id, "2:1"))
    assert all(c.text in pages[c.page_number - 1].text for c in chunks)


def test_token_windows_respect_the_token_budget() -> None:
    words = [f"w{index}" for index in range(250)]
    page = PageText(1, " ".join(words))
    chunks = chunk_document(uuid4(), [page], 100, 20, tokenizer=WhitespaceTokenizer())

    assert all(len(chunk.text.split()) <= 100 for chunk in chunks)
    assert chunks[0].text.split()[0] == "w0"
    assert chunks[-1].text.split()[-1] == "w249"
    # Consecutive windows overlap by the configured number of tokens.
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-20:] == second[:20]


def test_chunk_document_validates_sizes() -> None:
    with pytest.raises(ValueError):
        chunk_document(uuid4(), [PageText(1, "text")], 10, 10, headings=[])


def test_token_budget_is_checked_after_reencoding_trimmed_chunk_boundaries() -> None:
    # A leading space lets BPE merge the whole word. Removing it expands that
    # token into five tokens, as happens at real Qwen chunk boundaries.
    vocabulary = ["a", "l", "p", "h", "Ġ", "Ġa", "Ġal", "Ġalp", "Ġalph", "Ġalpha"]
    merges = [("Ġ", "a"), ("Ġa", "l"), ("Ġal", "p"), ("Ġalp", "h"), ("Ġalph", "a")]
    tokenizer = Tokenizer(
        models.BPE({value: index for index, value in enumerate(vocabulary)}, merges)
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    wrapped = HuggingFaceTokenizer(tokenizer)
    chunks = chunk_document(
        uuid4(), [PageText(1, " ".join(["alpha"] * 50))], 6, 2, tokenizer=wrapped
    )
    assert len(chunks) > 1
    assert all(len(wrapped.offsets(chunk.text)) <= 6 for chunk in chunks)
    text = " ".join(["alpha"] * 50)
    assert all(chunk.text in text for chunk in chunks)
    assert chunks[0].text.startswith("alpha") and chunks[-1].text.endswith("alpha")


def test_section_heading_preserves_whitespace_only_font_spans(tmp_path: Path) -> None:
    path = tmp_path / "split-heading.pdf"
    with pymupdf.open() as document:  # type: ignore[no-untyped-call]
        page = document.new_page()
        page.insert_text((72, 60), "A Study of Things", fontsize=18)
        x = 72.0
        for text, size in [("1", 11), (" ", 12), ("Introduction", 11)]:
            page.insert_text((x, 100), text, fontsize=size, fontname="hebo")
            x += float(pymupdf.get_text_length(text, fontsize=size, fontname="hebo"))
        for index in range(5):
            page.insert_text(
                (72, 130 + index * 14), "Body text about the research problem.", fontsize=10
            )
        document.save(path)
    headings = detect_headings(path, extract_pages(path))
    assert [heading.title for heading in headings] == ["1 Introduction"]


@pytest.mark.parametrize(
    ("text", "size", "bold", "expected"),
    [
        ("1 Introduction", 10, True, True),
        ("3.2 Training Details", 12, False, True),
        ("References", 10, True, True),
        ("REFERENCES", 10, False, True),
        ("Figure 3 Accuracy over time", 12, True, False),
        ("We train the model for ten epochs.", 12, True, False),
        ("2 Method", 10, False, True),
        ("Method", 10, False, False),
        ("A Simple Baseline", 10, True, False),
        ("A long line " * 10, 14, True, False),
    ],
)
def test_is_heading(text: str, size: float, bold: bool, expected: bool) -> None:
    assert is_heading(text, size, bold, body_size=10) is expected


def test_bare_title_strips_numbering() -> None:
    assert bare_title("4.1 Results:") == "results"
    assert bare_title("IV. Conclusion") == "conclusion"


def test_detect_headings_from_pdf_fonts(tmp_path: Path) -> None:
    path = tmp_path / "paper.pdf"
    with pymupdf.open() as document:  # type: ignore[no-untyped-call]
        page = document.new_page()
        page.insert_text((72, 72), "A Study of Things", fontsize=18, fontname="hebo")
        page.insert_text((72, 110), "1 Introduction", fontsize=11, fontname="hebo")
        page.insert_text((72, 130), "Body text about the problem.", fontsize=10)
        page = document.new_page()
        page.insert_text((72, 72), "More body text on page two.", fontsize=10)
        page.insert_text((72, 100), "References", fontsize=11, fontname="hebo")
        page.insert_text((72, 120), "[1] A. Author. A paper. 2020.", fontsize=10)
        document.save(path)

    pages = extract_pages(path)
    headings = detect_headings(path, pages)

    assert [(h.page_number, h.title, h.is_references) for h in headings] == [
        (1, "1 Introduction", False),
        (2, "References", True),
    ]
    for heading in headings:
        text = pages[heading.page_number - 1].text
        assert text[heading.offset :].startswith(heading.title)


def test_estimate_tokenizer_needs_no_download() -> None:
    assert load_tokenizer("estimate") is None


def test_headings_in_the_right_column_line_up_with_the_page_text(tmp_path: Path) -> None:
    path = tmp_path / "two-column-headings.pdf"
    with pymupdf.open() as doc:  # type: ignore[no-untyped-call]
        page = doc.new_page(width=612, height=792)
        for column, x in (("left", 54), ("right", 318)):
            for row in range(8):
                page.insert_text(
                    (x, 120 + row * 14), f"Body text in the {column} column {row}.", fontsize=10
                )
        page.insert_text((318, 260), "2 Method", fontsize=12, fontname="hebo")
        page.insert_text((318, 280), "We train the model here.", fontsize=10)
        doc.save(path)
    pages = extract_pages(path)
    (heading,) = detect_headings(path, pages)
    text = pages[0].text
    assert heading.title == "2 Method"
    assert text[heading.offset :].startswith("2 Method We train the model here.")
    # The left column is read first, so the heading sits after all of it.
    assert text.index("left column 7") < heading.offset
