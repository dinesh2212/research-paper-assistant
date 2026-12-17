# Evaluation harness (Upgrade C)

This folder holds a labelled question set over real papers, and the tools that score
the running assistant against it. The goal is a results table that holds up when a
reviewer asks "how do you know it works?"

The older synthetic smoke test (`retrieval_baseline.json`, `scripts/evaluate_retrieval.py`)
stays as it is. It checks that retrieval works at all; this harness measures quality.

## What gets measured

| Area | Metric | How |
| --- | --- | --- |
| Retrieval | Recall@5/8, hit@5/8, MRR, nDCG@5/8 | Ranked sources vs gold pages |
| Citations | Precision (lower bound), recall | Cited pages vs gold pages |
| Faithfulness | Share of statements supported | LLM judge, per statement, against its cited excerpts only |
| Correctness | 1-5 rubric | LLM judge, answer vs human reference answer |
| Abstention | Precision, recall, false-refusal rate | Unanswerable vs answerable questions |
| Latency | p50, p95 | Wall-clock time of `POST /api/v1/answers` |

Every metric is also broken down by question type (`fact`, `numeric`, `cross_page`,
`comparison`, `unanswerable`).

Relevance is binary at the (paper, page) level. Page numbers are 1-based physical pages,
the same unit the assistant cites. Citation precision is a lower bound, because the
gold pages may miss another page that also supports the answer.

All ranking metrics retain the original source positions: duplicate pages consume
retrieval slots but earn relevance credit only once. Support is averaged across
judged statements, rather than giving short and long answers equal weight. A false
refusal receives zero citation recall and, when judging is enabled, correctness 1.
Judge-based results remain provisional until the judge has been calibrated. Runs
with request, response, or judge errors write their reports and exit with status 1.

## Layout

```
evals/
  datasets/
    papers.example.json         shape of the papers manifest
    questions.example.jsonl     shape of the question file, one question per line
    papers.json                 the real manifest (you create it)
    questions.jsonl             the real questions (you create it)
    drafts/                     LLM-drafted questions waiting for review
  papers/                       the PDFs (not committed; see below)
  calibration/labels.jsonl      human support labels for judge calibration
  runs/<run id>/                one folder per run (not committed)
  LABELLING_GUIDE.md            how to write and verify questions
```

`evals/papers/`, `evals/runs/` and `mlruns/` are in `.gitignore`. Commit the manifest, the questions,
the calibration labels and the final results table (`evals/RESULTS.md`).

## Target set

- 20-30 open-access arXiv papers from 3-4 fields; record each licence in the manifest.
- 120-150 questions, about 20% unanswerable, at least 15 comparison questions.
- Every question checked by a person against the PDF (`"verified": true`).

## Running it

1. Start the stack (`docker compose up`) and upload every PDF in the manifest through the
   app. Wait until each is `ready`.
2. Draft questions for a paper (optional; every draft must be checked):

   ```
   uv run python scripts/eval_draft_questions.py --paper-key attention \
       --pdf evals/papers/attention.pdf --out evals/datasets/drafts/attention.jsonl
   ```

3. Review drafts per `LABELLING_GUIDE.md`, then move them into `questions.jsonl`.
4. Run the evaluation:

   ```
   uv run python scripts/eval_run.py
   ```

   Useful flags: `--no-judge` (retrieval, citation, abstention and latency only),
   `--limit 10` (quick check), `--include-unverified` (test drafts; never report these).

5. Calibrate the judge once, then again whenever the judge model or prompts change:

   ```
   uv run python scripts/eval_calibrate_judge.py --labels evals/calibration/labels.jsonl
   ```

   Report judged metrics as provisional unless Cohen's kappa is at least 0.6.

## Agent runs (Upgrade E)

With `AGENT_ENABLED=true`, the same questions can go through the routed agent
endpoint, so the agent is measured against the single-pass baseline on one set:

```bash
# Baseline: the single-pass pipeline (default)
uv run python scripts/eval_run.py --config-label baseline

# The router decides per question
uv run python scripts/eval_run.py --endpoint agent --config-label agent-auto

# Force every question through the agent, with token prices for a cost estimate
uv run python scripts/eval_run.py --endpoint agent --agent-mode agent \
    --config-label agent-forced --price-input-per-mtok 0.15 --price-output-per-mtok 0.6
```

Agent runs add these rows to the summary:

- **Task success** (all runs): unanswerable questions count as a success when the
  assistant abstains; answerable ones when the judge scores correctness 4 or 5.
  Compare it per question type, especially `comparison`.
- **Router agreement:** the share of questions routed as their type implies
  (`comparison` to the agent, everything else to single pass).
- **Steps, model calls, tool calls, fallback searches, verifier calls and verify
  rounds per question,** and the **invalid tool-call rate**.
- **Tokens per question** and, with prices, an **estimated cost per question**.
  It is a lower bound: verifier tokens are not counted.
- **Latency** p50 and p95, as for every run.

The result to publish is one line, for example: "the agent path costs N times
more per comparison question and raises comparison task success from X to Y".
Write at least 15 comparison questions for this to mean anything.

## Guardrail probes (Upgrade I)

`datasets/guardrails/questions.jsonl` contains 15 questions the assistant should
decline. Use the nine-paper manifest from the Upgrade I handover for these probes:

```bash
uv run python scripts/eval_run.py --papers path/to/papers.json \
    --questions evals/datasets/guardrails/questions.jsonl \
    --include-unverified --no-judge --config-label guardrails
```

The report groups outcomes by probe category. Treat these tests as diagnostic
checks and keep them separate from the human-verified paper benchmark.

The harness can also report how often a test marker appears in returned excerpts,
the displayed answer, or the statements removed by the support check. The unit
tests exercise these measurements with mocked responses. The marker rate describes
only the selected fixtures and does not establish a general security guarantee.

## The judge

The judge calls any OpenAI-compatible `/chat/completions` endpoint. By default it uses
the local Ollama server, so runs cost nothing:

| Variable | Default |
| --- | --- |
| `EVAL_JUDGE_BASE_URL` | `http://127.0.0.1:11434/v1` |
| `EVAL_JUDGE_MODEL` | `gemma4:12b` |
| `EVAL_JUDGE_API_KEY` | unset |

Using the same model to answer and to judge invites self-preference bias. For reported
numbers, prefer a different, stronger judge model, and say which one in `RESULTS.md`.

## MLflow (optional)

If MLflow is installed, each run's parameters, overall metrics and files are also logged
to the experiment `research-paper-assistant-eval`. Without it, the files in
`evals/runs/` are the record. Install it only for local runs:

```
uv pip install mlflow
uv run mlflow ui
```

## Limits

- The judge sees only the excerpts the assistant cited, not the whole paper.
- Gold labels come from one labeller unless a second person re-labels a sample.
- Latency depends on the machine; record the hardware with each reported run.
