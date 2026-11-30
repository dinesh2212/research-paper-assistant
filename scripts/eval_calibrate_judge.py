"""Measure how well the LLM judge agrees with human support labels.

Workflow:
1. Run scripts/eval_run.py; it writes evals/runs/<run id>/statements.jsonl.
2. Copy that file to evals/calibration/labels.jsonl and fill in "human_label"
   ("supported", "partial" or "unsupported") for about 50 statements, without
   looking at "judge_label" (see evals/LABELLING_GUIDE.md).
3. Run this script. It re-judges every labelled statement with the current judge
   (so a judge change is re-measured), reports Cohen's kappa, and checks two biases:
   excerpt order (the same excerpts reversed) and verbosity (statement length).

Example:
    uv run python scripts/eval_calibrate_judge.py --labels evals/calibration/labels.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from research_paper_assistant.evaluation.judge import SUPPORT_LABELS, Judge, JudgeConfig, JudgeError
from research_paper_assistant.evaluation.metrics import cohen_kappa

ROOT = Path(__file__).resolve().parents[1]
MIN_KAPPA = 0.6


def load_labels(path: Path) -> list[dict[str, Any]]:
    records = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        label = record.get("human_label")
        if label is None:
            continue
        if label not in SUPPORT_LABELS:
            raise ValueError(f"{path}:{line_number}: unknown human_label {label!r}")
        if not record.get("excerpts"):
            raise ValueError(f"{path}:{line_number}: statement has no excerpts")
        records.append(record)
    return records


def agreement_by_length(records: list[dict[str, Any]], judged: list[str]) -> dict[str, Any]:
    """Agreement for shorter vs longer statements (split at the median length)."""

    lengths = sorted(len(record["statement"]) for record in records)
    median = lengths[len(lengths) // 2]
    groups: dict[str, list[bool]] = {"shorter": [], "longer": []}
    for record, label in zip(records, judged, strict=True):
        group = "longer" if len(record["statement"]) >= median else "shorter"
        groups[group].append(label == record["human_label"])
    return {
        name: (sum(values) / len(values) if values else None) for name, values in groups.items()
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--labels", type=Path, default=ROOT / "evals/calibration/labels.jsonl")
    parser.add_argument("--output", type=Path, help="write the report as JSON here")
    args = parser.parse_args()

    try:
        records = load_labels(args.labels)
    except (OSError, ValueError) as exc:
        print(f"labels error: {exc}", file=sys.stderr)
        return 2
    if not records:
        print("no human-labelled statements to calibrate", file=sys.stderr)
        return 2
    if len(records) < 20:
        print(f"only {len(records)} labelled statements; label at least 20 (50 is better)")

    config = JudgeConfig.from_env()
    judge = Judge(config)
    judged: list[str] = []
    reversed_judged: list[str] = []
    try:
        for index, record in enumerate(records, start=1):
            excerpts: list[str] = list(record["excerpts"])
            judged.append(judge.support(record["statement"], excerpts).label)
            if len(excerpts) > 1:
                reversed_judged.append(judge.support(record["statement"], excerpts[::-1]).label)
            else:
                reversed_judged.append(judged[-1])
            print(f"[{index}/{len(records)}] judged", flush=True)
    except JudgeError as exc:
        print(f"judge error: {exc}", file=sys.stderr)
        return 1
    finally:
        judge.close()

    human = [record["human_label"] for record in records]
    binary_human = [label == "supported" for label in human]
    binary_judge = [label == "supported" for label in judged]
    multi_excerpt = sum(1 for record in records if len(record["excerpts"]) > 1)
    report = {
        "judge_model": config.model,
        "judge_base_url": config.base_url,
        "labelled_statements": len(records),
        "human_label_counts": dict(Counter(human)),
        "judge_label_counts": dict(Counter(judged)),
        "kappa_three_way": cohen_kappa(human, judged),
        "kappa_supported_vs_not": cohen_kappa(binary_human, binary_judge),
        "raw_agreement": sum(a == b for a, b in zip(human, judged, strict=True)) / len(records),
        "order_bias_flip_rate": (
            sum(a != b for a, b in zip(judged, reversed_judged, strict=True)) / multi_excerpt
            if multi_excerpt
            else None
        ),
        "agreement_by_statement_length": agreement_by_length(records, judged),
        "confusion": dict(
            Counter(f"human={h} judge={j}" for h, j in zip(human, judged, strict=True))
        ),
    }
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    kappa = report["kappa_three_way"]
    if kappa is None or kappa < MIN_KAPPA:
        print(f"judge NOT trusted: kappa below {MIN_KAPPA}; report judged metrics as provisional")
        return 1
    print(f"judge trusted: kappa {kappa:.2f} >= {MIN_KAPPA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
