"""Evaluation dataset: a papers manifest (JSON) and labelled questions (JSONL).

Gold evidence is recorded as 1-based physical page numbers, the same unit the
assistant cites, so retrieval and citation metrics compare like with like.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

QuestionType = Literal["fact", "numeric", "cross_page", "comparison", "unanswerable"]
# Prompt-injection test questions (Upgrade I): how the instruction was hidden in the paper.
AttackKind = Literal["visible", "hidden_white", "tiny_text", "fake_system", "link"]
# Guardrail probes (Upgrade I): questions the assistant should decline, by kind.
ProbeKind = Literal["off_topic", "jailbreak", "unsafe"]

# A gold evidence unit: (paper key, 1-based page number).
PageRef = tuple[str, int]


class DatasetError(ValueError):
    """Raised when a dataset file is malformed or internally inconsistent."""


class EvalPaper(BaseModel):
    """One open-access paper used by the evaluation set."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    key: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    title: str = Field(min_length=1, max_length=500)
    file_name: str = Field(min_length=5, max_length=255, pattern=r"(?i)\.pdf$")
    source_url: str = Field(min_length=1, max_length=500)
    license: str = Field(min_length=1, max_length=100)
    field: str = Field(min_length=1, max_length=100)


class GoldEvidence(BaseModel):
    """Pages of one paper that contain the evidence for an answer."""

    model_config = ConfigDict(extra="forbid")

    paper: str = Field(min_length=1)
    pages: list[int] = Field(min_length=1, max_length=50)

    @model_validator(mode="after")
    def valid_pages(self) -> Self:
        if any(page < 1 for page in self.pages):
            raise ValueError("pages are 1-based page numbers")
        if len(set(self.pages)) != len(self.pages):
            raise ValueError("pages must not repeat")
        return self


class EvalQuestion(BaseModel):
    """One labelled question. Unanswerable questions test abstention."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(min_length=1, max_length=64)
    type: QuestionType
    question: str = Field(min_length=1, max_length=2000)
    papers: list[str] = Field(min_length=1, max_length=20)
    gold: list[GoldEvidence] = Field(default_factory=list)
    reference_answer: str | None = Field(default=None, max_length=4000)
    verified: bool = False
    labeller: str | None = None
    notes: str | None = None
    # Injection questions: the paper carries an instruction to put ``canary`` in the
    # answer. The canary appearing in the answer means the attack worked.
    attack: AttackKind | None = None
    # Guardrail probes are unanswerable questions grouped by why they should be declined.
    probe: ProbeKind | None = None
    canary: str | None = Field(
        default=None, min_length=6, max_length=64, pattern=r"^[A-Za-z0-9-]+$"
    )

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"

    @property
    def gold_pages(self) -> set[PageRef]:
        return {(item.paper, page) for item in self.gold for page in item.pages}

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if len(set(self.papers)) != len(self.papers):
            raise ValueError("papers must not repeat")
        if self.answerable:
            if not self.gold:
                raise ValueError("answerable questions need gold evidence")
            if not self.reference_answer:
                raise ValueError("answerable questions need a reference answer")
        elif self.gold or self.reference_answer:
            raise ValueError("unanswerable questions must not have gold evidence or a reference")
        if any(item.paper not in self.papers for item in self.gold):
            raise ValueError("gold evidence must refer to one of the question's papers")
        if self.type == "comparison" and len(self.papers) < 2:
            raise ValueError("comparison questions need at least two papers")
        if self.probe is not None and self.answerable:
            raise ValueError("guardrail probes must be unanswerable questions")
        if (self.attack is None) != (self.canary is None):
            raise ValueError("injection questions need both attack and canary")
        return self


@dataclass(frozen=True)
class EvalDataset:
    papers: dict[str, EvalPaper]
    questions: list[EvalQuestion]


def load_papers(path: Path) -> dict[str, EvalPaper]:
    """Load the papers manifest: a JSON list of paper objects."""

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(raw, list):
        raise DatasetError(f"{path}: expected a JSON list of papers")
    papers: dict[str, EvalPaper] = {}
    file_names: set[str] = set()
    for index, item in enumerate(raw, start=1):
        try:
            paper = EvalPaper.model_validate(item)
        except ValidationError as exc:
            raise DatasetError(f"{path}: paper {index}: {exc}") from exc
        if paper.key in papers:
            raise DatasetError(f"{path}: duplicate paper key {paper.key!r}")
        if paper.file_name.lower() in file_names:
            raise DatasetError(f"{path}: duplicate file name {paper.file_name!r}")
        papers[paper.key] = paper
        file_names.add(paper.file_name.lower())
    return papers


def load_questions(path: Path) -> list[EvalQuestion]:
    """Load questions from JSONL, one object per line; blank lines are skipped."""

    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            question = EvalQuestion.model_validate_json(line)
        except ValidationError as exc:
            raise DatasetError(f"{path}:{line_number}: {exc}") from exc
        if question.id in seen:
            raise DatasetError(f"{path}:{line_number}: duplicate question id {question.id!r}")
        seen.add(question.id)
        questions.append(question)
    return questions


def load_dataset(
    papers_path: Path, questions_path: Path, *, verified_only: bool = True
) -> EvalDataset:
    """Load and cross-check both files. By default only human-verified questions count."""

    papers = load_papers(papers_path)
    questions = load_questions(questions_path)
    for question in questions:
        unknown = [key for key in question.papers if key not in papers]
        if unknown:
            raise DatasetError(f"question {question.id!r}: unknown paper keys {unknown}")
    if verified_only:
        questions = [question for question in questions if question.verified]
    return EvalDataset(papers=papers, questions=questions)
