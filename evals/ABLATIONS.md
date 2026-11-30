# Retrieval ablations (Upgrade D)

Every Upgrade D option is off by default, so the default settings reproduce the original
pipeline: the baseline. Turn on one option at a time, re-run the Upgrade C evaluation, and
compare against the baseline.

## Options

| Setting | Values (default first) | Changes the index? |
| --- | --- | --- |
| `INDEX_SCHEMA` | `dense`, `hybrid` (named dense vector plus server-side BM25) | Yes |
| `RETRIEVAL_MODE` | `dense`, `hybrid` (dense + BM25 fused with RRF; needs `INDEX_SCHEMA=hybrid`) | No |
| `RETRIEVAL_CANDIDATES` | `20` (candidates fetched before reranking and MMR) | No |
| `RERANKER_ENABLED` | `false`, `true` (cross-encoder; needs the `rerank` service) | No |
| `RERANKER_CANDIDATES` | `20` (top candidates sent to the reranker) | No |
| `CHUNKING_STRATEGY` | `page`, `section` (break at headings, record the section) | Yes |
| `CHUNK_TOKENIZER` | `estimate`, a Hugging Face tokenizer such as `Qwen/Qwen3-Embedding-0.6B` | Yes |
| `REFERENCES_WEIGHT` | `1.0`; for example `0.8` ranks the references section lower | No |
| `RETRIEVAL_TIMEOUT_SECONDS` | `30`; raise it if the CPU reranker is slow | No |

Chunks never cross a page, so citations keep a single page number, and the Upgrade C gold
pages stay valid for every configuration.

Real-token chunks are re-encoded after trimming, so their configured token budget
also holds at substring boundaries. Overlap follows the full-page token offsets.

## Changing an option that changes the index

Use a new collection name for each indexed configuration, so the old one stays available
for comparison, then re-index every paper once:

```
QDRANT_COLLECTION=paper_chunks_qwen3_0_6b_hybrid_section_v1 \
INDEX_SCHEMA=hybrid CHUNKING_STRATEGY=section REINDEX_ON_START=true \
docker compose up -d backend
```

Wait until every paper is `ready` again, then restart without `REINDEX_ON_START`.
A hybrid index also serves `RETRIEVAL_MODE=dense`, so dense vs hybrid can be compared
on the same chunks.

## Running the reranker

```
docker compose --profile rerank up -d reranker
RERANKER_ENABLED=true docker compose up -d backend
```

The service runs Hugging Face Text Embeddings Inference (CPU image) with
`BAAI/bge-reranker-v2-m3` by default; set `RERANKER_MODEL` to try another. The first start
downloads the model. On CPU, reranking 20 chunks of about 700 tokens may take several
seconds; record this latency in the results.

`uv run python scripts/smoke_reranker.py` waits for the model to load and checks
one synthetic relevance pair through the actual adapter. The CI workflow also
offers a manual `reranker_smoke` input for this check; it downloads the model,
so it is disabled on normal pull-request runs.

## Suggested run order

| Label (`--config-label`) | Settings on top of the baseline |
| --- | --- |
| `baseline` | none (original collection) |
| `dense-hybrid-index` | `INDEX_SCHEMA=hybrid` (should match the baseline; checks the migration) |
| `hybrid` | `INDEX_SCHEMA=hybrid RETRIEVAL_MODE=hybrid` |
| `hybrid-rerank` | the above plus `RERANKER_ENABLED=true` |
| `hybrid-rerank-section` | the above plus `CHUNKING_STRATEGY=section REFERENCES_WEIGHT=0.8` |
| `hybrid-rerank-section-tok` | the above plus `CHUNK_TOKENIZER=Qwen/Qwen3-Embedding-0.6B` |

For each run:

```
uv run python scripts/eval_run.py --config-label hybrid-rerank
```

Put recall@5, MRR, citation precision, the share of supported statements, and p50/p95
latency for each label in one table in `evals/RESULTS.md`, with one quality-vs-latency
chart. The resume line comes from that table, for example "hybrid search plus reranking
raised Recall@5 from X to Y at Z ms added latency".

## Things to check while running

- `uv run python scripts/smoke_hybrid_retrieval.py` checks the live Qdrant API
  with synthetic vectors and its own temporary collection, then removes that
  collection. It does not need Ollama or change the paper library. CI runs it
  against the Qdrant image from Compose.

- With `RETRIEVAL_MODE=hybrid`, `score_threshold` applies to the dense half only, and the
  scores returned in sources are scaled RRF or reranker scores, not cosine similarities.
- Heading detection is heuristic (font size, bold, numbering). Spot-check the `section`
  values of a few papers with the debug retrieval endpoint before trusting the section run.
- The CPU TEI 1.9 image loaded `bge-reranker-v2-m3` and passed the adapter's synthetic
  relevance check in [CI](https://github.com/dinesh2212/research-paper-assistant/actions/runs/46352373981).
  This verifies startup and request compatibility, not quality on real papers.
  Check loading and latency again when changing the model or hardware.
