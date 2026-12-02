"""Draft candidate questions for one paper with a local LLM, for a human to verify.

Drafts are written with "verified": false. The runner ignores them until a person
checks each question, answer and page against the PDF and flips the flag
(see evals/LABELLING_GUIDE.md). Unanswerable questions are not drafted here:
write those by hand, because a model tends to make them answerable by accident.

Example:
    uv run python scripts/eval_draft_questions.py --paper-key attention \
        --pdf evals/papers/attention.pdf --out evals/datasets/drafts/attention.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

import pymupdf
from pydantic import BaseModel, ConfigDict, Field
from research_paper_assistant.evaluation.dataset import EvalQuestion
from research_paper_assistant.evaluation.judge import Judge, JudgeConfig, JudgeError

DRAFT_SYSTEM = """You write evaluation questions about one research paper.
You get the paper's text page by page, each page headed "=== Page N ===".
Write questions a careful reader could answer from the paper alone, each with a short
reference answer and the page numbers that hold the evidence. Mix the types:
- fact: a specific claim stated on one page.
- numeric: a number from a table, figure caption or text.
- cross_page: needs evidence from two or more pages.
Avoid questions answerable from the title or abstract alone.
Reply with a JSON object only: {"questions": [{"type": "fact" | "numeric" | "cross_page",
"question": "...", "reference_answer": "...", "pages": [N, ...]}]}."""

MAX_CHARS = 60_000


class DraftItem(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    type: str
    question: str = Field(min_length=1)
    reference_answer: str = Field(min_length=1)
    pages: list[int] = Field(min_length=1)


class DraftReply(BaseModel):
    model_config = ConfigDict(extra="ignore")

    questions: list[DraftItem]


def paper_text(pdf: Path) -> tuple[str, int]:
    with pymupdf.open(pdf) as document:
        pages = [
            f"=== Page {number} ===\n{page.get_text()}"
            for number, page in enumerate(document, start=1)
        ]
        return "\n\n".join(pages)[:MAX_CHARS], len(pages)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paper-key", required=True)
    parser.add_argument("--pdf", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=6)
    args = parser.parse_args()

    text, page_count = paper_text(args.pdf)
    judge = Judge(JudgeConfig.from_env())
    try:
        reply = judge.complete_json(
            DRAFT_SYSTEM, f"Write {args.count} questions.\n\n{text}", DraftReply
        )
    except JudgeError as exc:
        print(f"drafting failed: {exc}", file=sys.stderr)
        return 1
    finally:
        judge.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with args.out.open("a", encoding="utf-8") as handle:
        for index, item in enumerate(reply.questions, start=1):
            pages = sorted({page for page in item.pages if 1 <= page <= page_count})
            if item.type not in {"fact", "numeric", "cross_page"} or not pages:
                continue
            question = EvalQuestion.model_validate(
                {
                    "id": f"{args.paper_key}-draft-{index:02d}",
                    "type": item.type,
                    "question": item.question,
                    "papers": [args.paper_key],
                    "gold": [{"paper": args.paper_key, "pages": pages}],
                    "reference_answer": item.reference_answer,
                    "verified": False,
                    "notes": "LLM draft: check question, answer and pages against the PDF",
                }
            )
            handle.write(json.dumps(question.model_dump(exclude_none=True)) + "\n")
            kept += 1
    print(f"wrote {kept} draft questions to {args.out} (rename ids when you verify them)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
