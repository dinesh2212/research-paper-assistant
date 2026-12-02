# Labelling guide

Labels are the ground truth for every number this harness reports. A careless label
costs more than a missing one, so when unsure, leave the question out.

## Writing questions

Each question needs: an `id` (`<paper key>-NN`, or `cmp-NN` for comparisons), a `type`,
the `papers` it is asked about, `gold` pages, a `reference_answer`, and `labeller`.

| Type | What it tests | Rule of thumb |
| --- | --- | --- |
| `fact` | Finding one stated claim | Answer sits on one page |
| `numeric` | Reading tables and numbers | Include the unit in the reference |
| `cross_page` | Combining evidence | Needs two or more pages |
| `comparison` | Multi-paper answers | Two or more papers, gold pages for each |
| `unanswerable` | Abstention | Plausible, on-topic, and not answered anywhere |

Good questions:

- Use words a user would use, not the paper's exact sentence. Copying the sentence makes
  retrieval look better than it is.
- Have one defensible answer. If two readers could disagree, rewrite or drop it.
- Are not answerable from the title or abstract alone.

## Gold pages

- Use the 1-based physical page number shown by a PDF viewer, not the printed page label.
- List every page that holds needed evidence, and only those. A page that merely mentions
  the topic is not gold.
- For a table answer, the gold page is the page with the table, not the page that cites it.

## Unanswerable questions

- Make them close to the paper's topic ("What batch size was used for fine-tuning?" when
  the paper never says). Off-topic questions are too easy.
- Search the PDF for key terms before marking a question unanswerable, and note that you
  did in `notes`.
- Write these by hand. Do not draft them with an LLM.

## Verifying drafts

For each LLM draft: open the PDF, check the answer is correct and complete, check every
listed page, fix the wording, give it a final id, then set `"verified": true`. Delete
drafts that fail any check rather than repairing them heavily.

## Support labels for judge calibration

In `evals/calibration/labels.jsonl`, set `human_label` for about 50 statements. Read only
the statement and its excerpts; cover the `judge_label` field first.

| Label | Meaning |
| --- | --- |
| `supported` | Every claim is stated in, or directly implied by, the excerpts |
| `partial` | Some claims are supported, at least one is not |
| `unsupported` | Not supported, or contradicted, by the excerpts |

Judge only against the excerpts, even if you know the statement is true from elsewhere.
Pick a mix: include statements you expect to be unsupported, not only easy ones.

## Second labeller (recommended)

Ask a second person to label 20 questions' gold pages and 20 support labels independently.
Report their agreement with yours (Cohen's kappa) in `RESULTS.md`.
