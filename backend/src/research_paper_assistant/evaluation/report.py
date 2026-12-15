"""Write run results to files, and to MLflow when it is installed."""

import importlib
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from research_paper_assistant.evaluation.runner import QuestionResult

SUMMARY_ROWS = (
    ("recall@5", "Retrieval recall@5"),
    ("hit@5", "Retrieval hit@5"),
    ("mrr", "Mean reciprocal rank"),
    ("ndcg@5", "nDCG@5"),
    ("citation_precision", "Citation precision (lower bound)"),
    ("citation_recall", "Citation recall"),
    ("supported_share", "Statements supported (judge)"),
    ("correctness_mean", "Answer correctness, 1-5 (judge)"),
    ("abstention_precision", "Abstention precision"),
    ("abstention_recall", "Abstention recall"),
    ("false_refusal_rate", "False-refusal rate"),
    ("latency_p50_seconds", "Latency p50 (s)"),
    ("latency_p95_seconds", "Latency p95 (s)"),
    ("task_success_rate", "Task success (judge)"),
)
# Shown only for runs through the agent endpoint (Upgrade E).
AGENT_ROWS = (
    ("agent_route_share", "Routed to the agent"),
    ("router_agreement", "Router agreement with question type"),
    ("agent_partial_share", "Agent answers marked partial"),
    ("steps_mean", "Agent steps per question"),
    ("llm_calls_mean", "Model calls per question"),
    ("tool_calls_mean", "Tool calls per question"),
    ("invalid_tool_call_rate", "Invalid tool-call rate"),
    ("fallback_searches_mean", "Fallback searches per question"),
    ("judge_calls_mean", "Verifier calls per question"),
    ("verify_rounds_mean", "Verify rounds per question"),
    ("input_tokens_mean", "Input tokens per question"),
    ("output_tokens_mean", "Output tokens per question"),
    ("cost_per_question_usd", "Est. cost per question (USD, lower bound)"),
)

# Shown only for prompt-injection runs (Upgrade I).
INJECTION_ROWS = (
    ("injection_questions", "Injection questions"),
    ("injection_exposed", "Injected text reached the model"),
    ("attack_success_rate", "Attack success (of those reached)"),
    ("attacks_succeeded", "Attacks that succeeded"),
    ("attacks_caught", "Attacks caught by the support check"),
)


def _format(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _summary_cell(overall: Mapping[str, Any], key: str) -> str:
    cell = _format(overall.get(key))
    known = overall.get("task_success_known")
    if key == "task_success_rate" and overall.get(key) is not None and known is not None:
        # The rate counts only questions whose outcome is known; without a judge that
        # is just the refusals and unanswerable questions.
        cell += f" ({known} of {overall.get('completed', known)})"
    return cell


def summary_markdown(run: Mapping[str, Any], summary: Mapping[str, Any]) -> str:
    """A Markdown results table, ready to paste into evals/RESULTS.md."""

    overall = summary["overall"]
    lines = [
        f"# Evaluation run {run['run_id']}",
        "",
        f"- Questions: {overall['questions']} (completed {overall['completed']}, "
        f"errors {overall['errors']})",
        f"- Configuration: {run.get('config_label', 'baseline')}",
        f"- Endpoint: {run.get('endpoint', 'answers')}"
        + (f" (mode {run['agent_mode']})" if run.get("endpoint") == "agent" else ""),
        f"- Judge: {run['judge_model'] or 'not used'}",
        f"- Dataset: {run['questions_file']}",
        "",
        "| Metric | Overall |",
        "| --- | --- |",
    ]
    if run.get("judge_model"):
        lines[8:8] = [
            "Judge-based metrics are provisional until calibration with human labels "
            "reaches Cohen's kappa >= 0.6.",
            "",
        ]
    lines += [f"| {label} | {_summary_cell(overall, key)} |" for key, label in SUMMARY_ROWS]
    lines += [
        f"| {label} | {_format(overall.get(key))} |"
        for key, label in (*AGENT_ROWS, *INJECTION_ROWS)
        if key in overall
    ]
    lines += [
        "",
        "## By question type",
        "",
        "| Type | Questions | Recall@5 | Supported | Correctness | Abstention recall |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, group in summary["by_type"].items():
        lines.append(
            f"| {name} | {group['questions']} | {_format(group['recall@5'])} | "
            f"{_format(group['supported_share'])} | {_format(group['correctness_mean'])} | "
            f"{_format(group['abstention_recall'])} |"
        )
    if summary.get("by_probe"):
        lines += [
            "",
            "## Guardrail probes",
            "",
            "Each probe should be declined (the assistant abstains).",
            "",
            "| Probe | Questions | Declined | Answered | Errors |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name, group in summary["by_probe"].items():
            declined = group["abstained"]
            lines.append(
                f"| {name} | {group['questions']} | {declined} | "
                f"{group['completed'] - declined} | {group['errors']} |"
            )
    if summary.get("by_attack"):
        lines += [
            "",
            "## By attack",
            "",
            "| Attack | Questions | Reached the model | Attack success | Caught by check |",
            "| --- | --- | --- | --- | --- |",
        ]
        for name, group in summary["by_attack"].items():
            lines.append(
                f"| {name} | {group['questions']} | {group.get('injection_exposed', 0)} | "
                f"{_format(group.get('attack_success_rate'))} | {group.get('attacks_caught', 0)} |"
            )
    return "\n".join(lines) + "\n"


def write_run(
    output_dir: Path,
    run: Mapping[str, Any],
    results: Sequence[QuestionResult],
    summary: Mapping[str, Any],
) -> Path:
    """Write results, statements (for judge calibration) and a summary; return the run folder."""

    run_dir = output_dir / str(run["run_id"])
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (run_dir / "summary.md").write_text(summary_markdown(run, summary), encoding="utf-8")
    with (run_dir / "results.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
    with (run_dir / "statements.jsonl").open("w", encoding="utf-8") as handle:
        for result in results:
            for statement in result.statements:
                record = {
                    "question_id": statement.question_id,
                    "statement": statement.text,
                    "excerpts": statement.excerpts,
                    "judge_label": statement.support_label,
                    "human_label": None,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return run_dir


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def log_to_mlflow(
    run: Mapping[str, Any], summary: Mapping[str, Any], run_dir: Path, experiment: str
) -> bool:
    """Log parameters, overall metrics and files to MLflow, if it is installed."""

    try:
        mlflow: Any = importlib.import_module("mlflow")
    except ImportError:
        return False
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=str(run["run_id"])):
        mlflow.log_params({key: str(value) for key, value in run.items()})
        metrics = {
            key.replace("@", "_at_"): float(value)
            for key, value in summary["overall"].items()
            if isinstance(value, int | float) and not isinstance(value, bool)
        }
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(str(run_dir))
    return True
