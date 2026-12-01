"""Run the labelled evaluation set against the running app and write a report.

Example:
    uv run python scripts/eval_run.py \
        --papers evals/datasets/papers.json --questions evals/datasets/questions.jsonl

The papers in the manifest must already be uploaded and ready. Results go to
evals/runs/<run id>/ and, when MLflow is installed, to an MLflow experiment.
"""

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Any

import httpx
from research_paper_assistant.evaluation.dataset import DatasetError, load_dataset
from research_paper_assistant.evaluation.judge import Judge, JudgeConfig
from research_paper_assistant.evaluation.report import (
    log_to_mlflow,
    new_run_id,
    write_run,
)
from research_paper_assistant.evaluation.runner import (
    AppClient,
    RunnerError,
    add_cost,
    evaluate_question,
    resolve_paper_ids,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--papers", type=Path, default=ROOT / "evals/datasets/papers.json")
    parser.add_argument("--questions", type=Path, default=ROOT / "evals/datasets/questions.jsonl")
    parser.add_argument("--base-url", default="http://127.0.0.1:5173")
    parser.add_argument("--output", type=Path, default=ROOT / "evals/runs")
    parser.add_argument("--no-judge", action="store_true", help="skip LLM-judged metrics")
    parser.add_argument(
        "--include-unverified", action="store_true", help="also run unverified drafts"
    )
    parser.add_argument("--limit", type=int, help="run only the first N questions")
    parser.add_argument("--mlflow-experiment", default="research-paper-assistant-eval")
    parser.add_argument(
        "--endpoint",
        choices=["answers", "agent"],
        default="answers",
        help="answers: the single-pass pipeline; agent: the routed agent endpoint (Upgrade E)",
    )
    parser.add_argument(
        "--agent-mode",
        choices=["auto", "single_pass", "agent"],
        default="auto",
        help="with --endpoint agent: let the router choose, or force one path",
    )
    parser.add_argument("--price-input-per-mtok", type=float, help="USD per 1M input tokens")
    parser.add_argument("--price-output-per-mtok", type=float, help="USD per 1M output tokens")
    parser.add_argument(
        "--config-label",
        default="baseline",
        help="name of the app configuration under test (see evals/ABLATIONS.md)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        dataset = load_dataset(
            args.papers, args.questions, verified_only=not args.include_unverified
        )
    except (DatasetError, OSError) as exc:
        print(f"dataset error: {exc}", file=sys.stderr)
        return 2
    questions = dataset.questions[: args.limit] if args.limit else dataset.questions
    if not questions:
        print("no questions to run (are any marked verified?)", file=sys.stderr)
        return 2

    judge_config = JudgeConfig.from_env()
    judge = None if args.no_judge else Judge(judge_config)
    app = AppClient(args.base_url, endpoint=args.endpoint, agent_mode=args.agent_mode)
    try:
        paper_ids = resolve_paper_ids(dataset, app.list_papers())
        results = []
        for index, question in enumerate(questions, start=1):
            result = evaluate_question(question, app, paper_ids, judge)
            status = "error" if result.error else ("abstained" if result.abstained else "ok")
            print(f"[{index}/{len(questions)}] {question.id}: {status}", flush=True)
            results.append(result)
    except (RunnerError, httpx.HTTPError) as exc:
        print(f"app not ready: {exc}", file=sys.stderr)
        return 2
    finally:
        app.close()
        if judge is not None:
            judge.close()

    summary = summarize(results)
    add_cost(summary, args.price_input_per_mtok, args.price_output_per_mtok)
    run: dict[str, Any] = {
        "run_id": new_run_id(),
        "config_label": args.config_label,
        "endpoint": args.endpoint,
        "agent_mode": args.agent_mode if args.endpoint == "agent" else None,
        "base_url": args.base_url,
        "questions_file": str(args.questions),
        "questions_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest(),
        "papers_sha256": hashlib.sha256(args.papers.read_bytes()).hexdigest(),
        "question_count": len(questions),
        "include_unverified": args.include_unverified,
        "judge_model": None if judge is None else judge_config.model,
        "judge_base_url": None if judge is None else judge_config.base_url,
    }
    run_dir = write_run(args.output, run, results, summary)
    logged = log_to_mlflow(run, summary, run_dir, args.mlflow_experiment)
    print((run_dir / "summary.md").read_text(encoding="utf-8"))
    print(f"results: {run_dir}" + (" (also logged to MLflow)" if logged else ""))
    return 1 if any(result.error for result in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
