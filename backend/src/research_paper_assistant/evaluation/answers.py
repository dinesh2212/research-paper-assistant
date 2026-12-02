"""Parse the assistant's answer text back into cited statements.

The answer service writes one statement per paragraph, followed by its citation
markers, for example ``"Model X reaches 91% accuracy. [1] [3]"``. Statement text
can never contain ``[<digit>`` (the service rejects it), so trailing markers are
unambiguous.
"""

import re
from dataclasses import dataclass

_TRAILING_CITATIONS = re.compile(r"((?:\s*\[\d+\])+)\s*$")
_CITATION_ID = re.compile(r"\[(\d+)\]")


class AnswerFormatError(ValueError):
    """Raised when an answer paragraph has no trailing citation markers."""


@dataclass(frozen=True)
class ParsedStatement:
    text: str
    source_ids: tuple[int, ...]


def parse_answer(answer: str) -> list[ParsedStatement]:
    """Split a non-abstaining answer into statements and their cited source ids."""

    statements: list[ParsedStatement] = []
    for paragraph in (part.strip() for part in answer.split("\n\n")):
        if not paragraph:
            continue
        match = _TRAILING_CITATIONS.search(paragraph)
        if match is None:
            raise AnswerFormatError(f"paragraph without citations: {paragraph[:80]!r}")
        text = paragraph[: match.start()].strip()
        if not text:
            raise AnswerFormatError("citation markers without statement text")
        source_ids = tuple(int(value) for value in _CITATION_ID.findall(match.group(1)))
        statements.append(ParsedStatement(text=text, source_ids=source_ids))
    if not statements:
        raise AnswerFormatError("answer contains no statements")
    return statements
