"""Export user feedback as draft evaluation questions for a human to verify.

Reads the app's database directly (the backend does not need to be running) and
writes one JSONL line per answer that received feedback, in the Upgrade C question
format with "verified": false. Check each draft against the PDF, fix the reference
answer and pages, then set "verified": true (see evals/LABELLING_GUIDE.md).

Example:
    uv run python scripts/export_feedback.py --out evals/datasets/drafts/feedback.jsonl \
        --papers evals/datasets/papers.json
"""

import argparse
import asyncio
import sys
from pathlib import Path

from research_paper_assistant.core.config import Settings
from research_paper_assistant.db import Database
from research_paper_assistant.evaluation.dataset import load_papers
from research_paper_assistant.models import Paper
from research_paper_assistant.observability.export import build_drafts
from research_paper_assistant.observability.store import RequestStore
from sqlalchemy import select


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="JSONL file to write")
    parser.add_argument(
        "--papers", type=Path, help="papers manifest; its keys are used when file names match"
    )
    parser.add_argument("--database-url", help="defaults to DATABASE_URL from .env")
    parser.add_argument("--limit", type=int, default=5000, help="most feedback entries to read")
    return parser.parse_args()


async def export(args: argparse.Namespace) -> int:
    database = Database(args.database_url or Settings().database_url)
    await database.initialize()
    try:
        pairs = await RequestStore(database).feedback_with_records(args.limit)
        async with database.session() as session:
            papers = (await session.scalars(select(Paper))).all()
    finally:
        await database.close()
    manifest = load_papers(args.papers) if args.papers else None
    result = build_drafts(pairs, {paper.id: paper.original_filename for paper in papers}, manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for draft in result.drafts:
            handle.write(draft.model_dump_json(exclude_none=True) + "\n")
    print(f"Wrote {len(result.drafts)} draft questions to {args.out}")
    for line in result.skipped:
        print(f"Skipped {line}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(export(parse_args())))
