"""Turn user feedback into draft evaluation questions (Upgrade C format, unverified).

Each answer that received feedback becomes one draft. Statements or cells rated
correct (or, failing that, those not rated wrong) become the draft reference
answer, and the pages they cite become the draft gold evidence. Everything a
user marked wrong, and every comment, goes into ``notes`` so the labeller can
see exactly what to check against the PDF before setting ``verified`` to true.
"""

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from research_paper_assistant.evaluation.dataset import EvalPaper, EvalQuestion, GoldEvidence
from research_paper_assistant.models import FeedbackEntry, RequestRecord


@dataclass
class ExportResult:
    drafts: list[EvalQuestion] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def paper_key(file_name: str) -> str:
    """A manifest-style key from a file name, e.g. "Kelly Paper (v2).pdf" -> "kelly-paper-v2"."""

    stem = re.sub(r"\.pdf$", "", file_name, flags=re.IGNORECASE).lower()
    key = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")[:64].strip("-")
    return key or "paper"


def _claim_key(claim: Mapping[str, Any]) -> tuple[str, str]:
    if claim["kind"] == "statement":
        return "statement", str(claim["index"])
    return "cell", f"{claim['paper_id']}|{claim['column']}"


def _claim_label(claim: Mapping[str, Any]) -> str:
    if claim["kind"] == "cell":
        title = claim.get("paper_title") or claim["paper_id"]
        return f"{title} / {claim['column']}: {claim['text']}"
    return str(claim["text"])


def build_drafts(
    pairs: Sequence[tuple[FeedbackEntry, RequestRecord]],
    paper_files: Mapping[str, str],
    manifest: Mapping[str, EvalPaper] | None = None,
) -> ExportResult:
    """Group feedback by request and draft one question per request.

    ``paper_files`` maps paper ids to their uploaded file names; ``manifest``
    (optional) supplies the evaluation set's paper keys, matched by file name.
    """

    by_file = {paper.file_name.lower(): key for key, paper in (manifest or {}).items()}
    grouped: dict[str, list[FeedbackEntry]] = defaultdict(list)
    records: dict[str, RequestRecord] = {}
    for entry, record in pairs:
        grouped[record.id].append(entry)
        records[record.id] = record

    result = ExportResult()
    for request_id, entries in grouped.items():
        record = records[request_id]
        paper_ids: list[str] = json.loads(record.paper_ids or "[]")
        keys: dict[str, str] = {}
        for paper_id in paper_ids:
            file_name = paper_files.get(paper_id, paper_id)
            keys[paper_id] = by_file.get(file_name.lower()) or paper_key(file_name)
        claims: list[dict[str, Any]] = json.loads(record.claims or "[]")
        sources = {int(item["source_id"]): item for item in json.loads(record.sources or "[]")}
        ratings = {(entry.target, entry.target_key): entry for entry in entries}
        answer_entry = ratings.get(("answer", ""))

        confirmed = [c for c in claims if (r := ratings.get(_claim_key(c))) and r.rating > 0]
        wrong = [c for c in claims if (r := ratings.get(_claim_key(c))) and r.rating < 0]
        if confirmed:
            kept = confirmed
        elif answer_entry is not None and answer_entry.rating < 0:
            kept = []
        else:
            kept = [claim for claim in claims if claim not in wrong]

        notes: list[str] = []
        if answer_entry is not None:
            verdict = "correct" if answer_entry.rating > 0 else "wrong"
            notes.append(
                f"Whole answer rated {verdict}"
                + (f": {answer_entry.comment}" if answer_entry.comment else ".")
            )
        for claim in wrong:
            entry = ratings[_claim_key(claim)]
            notes.append(
                f"Marked wrong: {_claim_label(claim)}"
                + (f" (note: {entry.comment})" if entry.comment else "")
            )
        for claim in confirmed:
            entry = ratings[_claim_key(claim)]
            if entry.comment:
                notes.append(f"Confirmed: {_claim_label(claim)} (note: {entry.comment})")

        cited = kept or claims
        pages: dict[str, set[int]] = defaultdict(set)
        for claim in cited:
            for source_id in claim.get("source_ids", []):
                source = sources.get(int(source_id))
                if source is not None and source["paper_id"] in keys:
                    pages[keys[source["paper_id"]]].add(int(source["page_number"]))
        if not pages:
            result.skipped.append(
                f"{request_id}: no cited pages to draft gold evidence from; "
                f"label by hand: {record.question}"
            )
            continue

        if kept:
            reference = " ".join(_claim_label(claim) for claim in kept)
        else:
            notes.insert(0, "No statement was confirmed: write the reference answer from the PDF.")
            reference = "TO LABEL: " + " ".join(_claim_label(claim) for claim in claims)
        unique_keys = list(dict.fromkeys(keys.values()))
        draft = EvalQuestion(
            id=f"fb-{request_id[:12]}",
            type="comparison" if len(unique_keys) > 1 else "fact",
            question=record.question[:2000],
            papers=unique_keys,
            gold=[
                GoldEvidence(paper=key, pages=sorted(found)[:50]) for key, found in pages.items()
            ],
            reference_answer=reference[:4000],
            verified=False,
            labeller=None,
            notes=(f"From user feedback on request {request_id}. " + " | ".join(notes))[:4000],
        )
        result.drafts.append(draft)
    return result
