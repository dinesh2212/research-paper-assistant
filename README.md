# Research Paper Assistant

[![CI](https://github.com/dinesh2212/research-paper-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/dinesh2212/research-paper-assistant/actions/workflows/ci.yml)

Ask questions across your own research papers and get answers in which every
statement cites the page it came from, or an explicit "not enough evidence"
when the papers don't support an answer. By default everything runs locally:
papers, embeddings and the language model stay on your machine. A hosted mode runs
the same app as a free public demo on AWS ([how](#public-demo-on-aws)).

**Live demo:** <!-- add https://<name>.duckdns.org once deployed --> not deployed yet.

[![Demo video: upload a paper, pick papers from the library and arXiv, ask one question across all of them, and open a cited page](docs/demo-poster.jpg)](docs/demo.mp4)

**Demo video (2.5 min, [MP4](docs/demo.mp4)):** upload a PDF, pick papers from the
library, find and load papers from arXiv, ask one question across all seven, watch the
agent plan and check its claims, and open a cited page with the passage highlighted.
Waits are cut and slow parts sped up, as the captions show; answers came from the
local `gemma4:12b`.

**Stack:** Python 3.12 · FastAPI · SQLAlchemy + SQLite · PyMuPDF · Qdrant ·
Ollama (`gemma4:12b` for answers, `qwen3-embedding:0.6b` for embeddings) ·
LangChain · LangGraph · MCP · React + strict TypeScript (Vite) · Docker Compose · Nginx ·
public demo: AWS EC2 (Graviton), Caddy (HTTPS), Gemini API (free tier)

## Results so far

| Check | Result | Scope |
| --- | --- | --- |
| Retrieval top-1 accuracy | 9/9 (100%) | Synthetic smoke baseline: 3 PDFs, 9 labelled pages ([details](evals/RETRIEVAL_BASELINE_RESULTS.md)) |
| Retrieval hit-at-3 | 9/9 (100%) | Same baseline |
| Excerpt-to-page match | 9/9 | Every returned excerpt matched its cited page |
| Backend tests | 400 passing on Python 3.14 (2026-12-21) | Validation, evaluation metrics, hybrid retrieval, token budgets, retries, concurrent deletion, hosted models, demo mode, rate limits, the agent, the MCP server and the arXiv finder |
| Web app tests | 51 passing (2026-12-21) | Library, arXiv finder, answers, citation highlighting, Markdown export, feedback and agent runs |

These numbers verify that the pipeline works end to end. They aren't a benchmark
of answer quality on real papers; that evaluation is the next item on the roadmap.

## Architecture

```mermaid
flowchart TB
    UI["React + TypeScript UI<br/>(served by Nginx)"] -->|"/api/v1"| API["FastAPI backend"]
    MCP["MCP server (rpa-mcp)<br/>read-only, for desktop AI assistants"] --> API
    API -.->|"optional traces,<br/>latency and cost"| LF["Langfuse"]

    subgraph Ingestion
        direction TB
        UP["Upload: validate, hash, store"]
        ARX["arXiv finder: search,<br/>check licence, download"]
        DB[("SQLite<br/>papers, job queue,<br/>agent checkpoints")]
        FILES[("PDF storage<br/>UUID file names")]
        WORKER["Ingestion worker:<br/>extract pages (PyMuPDF), chunk"]
        UP --> DB
        UP --> FILES
        ARX --> UP
        WORKER -->|"poll jobs"| DB
        WORKER --> FILES
    end

    subgraph Answering
        direction TB
        ROUTE{"Auto mode"}
        RET["Retrieval: dense or hybrid search,<br/>optional reranker, MMR"]
        ANS["Answer service (LangChain):<br/>validate citations or abstain"]
        AGENT["Agent (LangGraph): plan, search each<br/>paper, verify claims, re-plan"]
        ROUTE -->|"quick answer"| RET --> ANS
        ROUTE -->|"deep comparison"| AGENT
        AGENT --> RET
    end

    API --> UP
    API --> ARX
    API -->|"question + selected papers"| ROUTE

    EMB["Embedding model<br/>Ollama qwen3-embedding:0.6b<br/>or Gemini (demo)"]
    VEC[("Qdrant<br/>dense + BM25 vectors")]
    LLM["Answer model<br/>Ollama gemma4:12b<br/>or Gemini (demo)"]

    WORKER --> EMB
    WORKER --> VEC
    RET --> EMB
    RET --> VEC
    ANS --> LLM
    AGENT --> LLM
```

## Design decisions

- **Citations are checked by the server, not trusted from the model.** The model
  returns structured JSON: statements, each with the source IDs that support it.
  The backend rejects missing, duplicate or unknown IDs and adds the citation
  markers itself ([`services/answers.py`](backend/src/research_paper_assistant/services/answers.py)).
- **Abstain instead of guessing.** Empty retrieval, or a model that finds the
  excerpts insufficient, returns an explicit insufficient-evidence answer. An
  abstention that still contains claims is rejected as malformed.
- **Paper text is untrusted input.** The prompt treats titles and excerpts as
  evidence, never as instructions, which guards against prompt injection hidden
  inside PDFs.
- **Diverse evidence, not just the top hits.** Retrieval takes 20 candidates and
  uses maximal marginal relevance (relevance weight 0.7) to select up to 8
  passages, so one repetitive section can't crowd out the rest.
- **Crash-safe, idempotent ingestion.** Jobs live in a durable SQLite queue;
  interrupted jobs are requeued at startup. Chunk IDs are deterministic (UUID5 of
  paper, page and position), and stale vectors are removed before each write, so
  retries never create duplicates.
- **Citations point to physical pages.** Text is extracted and chunked within
  each PDF page, so every passage maps to a 1-based page number. Unicode is
  normalized with NFC rather than NFKC, which keeps `x²` and `H₂O` intact.
- **Readable titles.** Titles come from PDF metadata, then a distinct first-page
  heading, and only then the file name, so `2405.01234v2.pdf` still shows its
  real title in citations.
- **No deadlocks between search and deletion.** Retrieval takes per-paper locks in
  sorted order before reading, so overlapping requests and deletions can't
  deadlock or return vectors from a half-deleted paper.
- **Fail loudly, never lose evidence silently.** Ollama truncation is disabled,
  embeddings are checked for count, dimension and finite non-zero values, and
  retrieved payloads are integrity-checked before use.
- **Local-first by design.** Unpublished papers never leave the machine; the
  models run in Ollama on the host GPU. The hosted mode exists only for the public
  demo, whose library is openly licensed arXiv papers, so nothing private is sent.

## Limitations and roadmap

Current limitations:

- Single user, single backend process (SQLite and in-process locks).
- Retrieval-quality options are experimental; real-paper quality gains are not measured yet.
- Evaluation is a small synthetic smoke test; answers aren't scored yet.
- Chunk sizes use a 4-characters-per-token estimate, not the model tokenizer.
- No OCR: scanned PDFs are rejected; figures and tables aren't interpreted.
- No streaming answers or conversation history.
- The packaged setup assumes Linux with Docker host networking and a local GPU.
- The public demo runs on the AWS Free plan, which closes after 6 months, and on
  Gemini's free tier, whose limits Google can change.

Planned next:

1. Evaluation on real papers: retrieval, grounding, citation accuracy and
   abstention, with an LLM judge checked against hand labels.
2. Measure hybrid search and reranking against that evaluation.
3. Paper comparison and literature review as a tool-calling agent: built behind
   `AGENT_ENABLED` (API and web app), not yet measured.
4. An MCP server so desktop AI assistants can query the paper library: built
   (`rpa-mcp`, read-only).
5. Tracing with latency and cost per query, and user feedback that feeds the
   evaluation set: built (optional Langfuse tracing; records and feedback are
   always stored locally).
6. A public demo on AWS with hosted models, a fixed openly licensed library and
   request limits: built ([deploy guide](docs/DEPLOY_AWS.md)), not deployed yet.

The project's starting plan is in [`docs/original-plan.pdf`](docs/original-plan.pdf).
It predates the build: of the cloud options it mentions, AWS is used (one EC2
server); S3 isn't, because the demo's few papers fit on the server's disk.

## Feature list

The backend provides:

- FastAPI application setup
- environment-based configuration
- SQLite schema initialization and connectivity checks
- Ollama readiness checks, including required model availability
- Qdrant readiness checks
- liveness and readiness endpoints
- validated PDF upload with configurable size limits
- generated-name local PDF storage and SHA-256 duplicate detection
- paper titles from PDF metadata or the first-page heading, with a file-name fallback
- persistent paper metadata and ingestion-job state
- paper listing, detail, and deletion endpoints
- automatic page-preserving text extraction, chunking, and batched local embeddings
- Qdrant indexing with paper/page citation payloads and scoped vector deletion
- persisted ingestion states, interrupted-job recovery, and failed-job retries
- a development retrieval endpoint with selected-paper filtering and diverse source excerpts
- LangChain answer generation through local Ollama with validated source references

The frontend provides:

- React, Vite, and strict TypeScript setup
- a responsive local workspace interface
- live SQLite, Qdrant, and Ollama status reporting
- empty-library and backend-offline states
- PDF upload with automatic ingestion-status updates and failure explanations
- explicit selection of up to 20 ready papers (5 on the public demo) and a question form
- a short library list (the ten most recently used papers) with a title search for the rest
- an arXiv paper finder that suggests papers for a topic or title and loads the ones you choose
- generated answers with numbered citations and insufficient-evidence handling
- feedback on each answer, statement and comparison cell, with time, tokens and cost
- retrieved source excerpts with paper titles and physical PDF page numbers
- a development proxy to the FastAPI backend
- formatting, linting, tests, type checking, and production builds

## Prerequisites

- Python 3.12 through 3.14
- `uv`
- Node.js 24 or newer and npm
- Docker with Docker Compose (for the packaged application)
- Ollama available at `http://127.0.0.1:11434`
- `gemma4:12b` and `qwen3-embedding:0.6b` installed in Ollama

## Repository contents

The repository includes application source, dependency lockfiles, tests,
Docker configuration, evaluation fixtures, and project documentation.
Local `.env` settings, uploaded PDFs, SQLite data, Qdrant storage, downloaded
models, and installed dependencies are not included. An existing local library
stays on its original machine; a new checkout starts with an empty library.
Use `.env.example` as the template when configuring a new checkout.

## Packaged application

Ollama runs directly on the Linux host so it can use the AMD GPU. The backend,
frontend, and Qdrant run in Docker with host networking, allowing them to reach
Ollama while keeping all application ports bound to localhost.

Ensure Ollama and the Docker daemon are running, then start the complete
application with one command:

```bash
docker compose up --build
```

If the earlier standalone `research-paper-qdrant` container is still present,
migrate it once before the first Compose startup:

```bash
docker stop research-paper-qdrant
docker rm research-paper-qdrant
```

These commands remove only the old container, not its
`research-paper-qdrant-storage` volume. Compose attaches the replacement
Qdrant container to the same volume.

Open `http://127.0.0.1:5173`. The API and its interactive documentation are at
`http://127.0.0.1:8000` and `http://127.0.0.1:8000/docs`.

SQLite data and future uploaded papers persist in the local `data/` directory.
Qdrant data persists in the named `research-paper-qdrant-storage` Docker
volume. The Compose project reuses that volume if it already exists.

Stop the application with:

```bash
docker compose down
```

This does not remove persistent data. Avoid `docker compose down --volumes`
unless the Qdrant index should be permanently deleted.

The Compose topology uses Linux host networking because Ollama remains bound
to host localhost for privacy and direct GPU access.

## Query papers in the web app

Open `http://127.0.0.1:5173` and use **Upload a PDF** in the paper library.
Processing status updates automatically. Once a paper is `ready`, select its
checkbox, enter a question under **Ask your papers**, and click **Get answer**.
Select multiple papers to query them together. Results show an answer, retrieved
passages, paper titles, and physical PDF page numbers.

Answers use LangChain's `ChatOllama` integration and the configured local generation
model. Each generated statement references retrieved source IDs; the backend
validates those IDs and appends citation markers such as `[1]`. Empty retrieval
or a model abstention produces an explicit insufficient-evidence response.
Malformed answers and unknown citation IDs return an error instead of being displayed.

Reference validation confirms that citations point to supplied excerpts. It does
not establish that the model's claims are factually supported; review the excerpts.
Deletion and ingestion retries are available through the API documentation.
The answer endpoint works in production without enabling the debug retrieval route.
Streaming chat and conversation history are not implemented.

### Find papers on arXiv

In the paper library, type topic words or a paper's title under **Find papers on
arXiv** and click **Search arXiv**. Text that could be a title is first looked up as
one. The app's model then picks the text's key terms (with synonyms), arXiv is
searched with all of them, and the least important term is dropped and the search
repeated until ten papers are close matches by meaning (at most five searches; the
core term is never dropped). Up to 30 papers are listed, best match first: ten at
first, the rest behind **Show more**, with weak matches marked. Licences are read from
each paper's arXiv page as the list is shown. Tick papers and click **Load**:
they are downloaded, indexed like uploads and ticked in your library, ready for your
question.

Requests to arxiv.org go one at a time, 3 seconds apart, as arXiv asks. On the public
demo only openly licensed papers can be loaded, at most 5 at a time and 2 request
units each; visitor-loaded papers unused for 14 days, or beyond 100, are removed. Set
`ARXIV_FINDER_ENABLED=false` to turn the finder off. `ARXIV_MIN_SCORE` sets the
close-match score; the right value depends on the embedding model, so check it
against the scores the list shows.

## Manual development setup

```bash
uv sync
cp .env.example .env
cd frontend && npm install
```

Start the backend:

```bash
uv run uvicorn research_paper_assistant.main:app --reload
```

The API is available at `http://127.0.0.1:8000`. Interactive documentation is
available at `http://127.0.0.1:8000/docs`.

In a second terminal, start the frontend:

```bash
cd frontend
npm run dev
```

The workspace is available at `http://127.0.0.1:5173`. Vite proxies `/api`
requests to the backend at `http://127.0.0.1:8000`.

## Endpoints

```text
GET /                         Application metadata
GET /api/v1/health/live       Process liveness
GET /api/v1/health/ready      SQLite, Qdrant, and Ollama (or hosted model API) readiness
GET /api/v1/config            Local workspace or public demo, and the answer model
GET /api/v1/papers            Current paper library
POST /api/v1/papers           Upload one PDF as multipart field `file`
GET /api/v1/papers/{id}       Paper metadata and ingestion state
DELETE /api/v1/papers/{id}    Delete paper vectors, stored PDF, and metadata
POST /api/v1/papers/{id}/retry Requeue a failed ingestion attempt
POST /api/v1/answers          Generate an answer with source references
POST /api/v1/search           Ranked, cited passages for selected papers (no generation)
GET /api/v1/papers/{id}/pages/{n}  Extracted text of one page of a ready paper
POST /api/v1/debug/retrieval  Inspect retrieval (development or explicit local opt-in)
POST /api/v1/feedback         Rate an answer, a statement or a comparison cell
GET /api/v1/metrics/requests  Recent requests: time per stage, tokens, cost, feedback
GET /api/v1/metrics/summary   Per route: count, errors, p50/p95 latency, tokens, cost
POST /api/v1/arxiv/search     arXiv papers for a question, ranked by meaning
GET /api/v1/arxiv/licence/{id} Licence of a paper the finder offered
POST /api/v1/arxiv/load       Download chosen arXiv papers into the library
```

With `AGENT_ENABLED=true` (see [Agentic comparison and literature review](#agentic-comparison-and-literature-review)):

```text
POST /api/v1/agent/answers                 Routed answer: single pass or the agent (JSON)
POST /api/v1/agent/answers/stream          The same, as server-sent progress events
GET  /api/v1/agent/runs/{id}               Run status, plan and result
POST /api/v1/agent/runs/{id}/resume        Approve, edit or reject a paused plan (JSON)
POST /api/v1/agent/runs/{id}/resume/stream The same, as server-sent events
```

The readiness endpoint returns HTTP 503 when any required dependency or Ollama
model is unavailable.

Uploads must have a `.pdf` filename, a PDF content type, a valid PDF signature,
and a readable PDF structure. Password-protected, corrupt, duplicate, and
oversized files are rejected. The default upload limit is 50 MiB and can be
changed with `MAX_PDF_SIZE_BYTES`. User filenames are retained only as metadata;
stored files always use generated UUID names. The paper title is taken from the
PDF's metadata title when it looks real, otherwise from a first-page heading at
least 20% larger than the body text, and otherwise from the file name.

## Paper ingestion

Upload through the API documentation at `http://127.0.0.1:8000/docs`, or:

```bash
curl --fail -F 'file=@/path/to/paper.pdf;type=application/pdf' \
  http://127.0.0.1:5173/api/v1/papers
```

The upload returns HTTP 201 with `status: pending`. A background worker polls
the persisted SQLite queue and progresses each paper through `processing` to
`ready` or `failed`. Poll `GET /api/v1/papers/{id}` to check status and read
`error_message`. The frontend supports uploads and updates statuses automatically
while papers are pending or processing.

Text is extracted with PyMuPDF in page order, normalized, and split within each
physical PDF page. Citation page numbers are 1-based PDF page positions, not
printed page labels. Completely scanned or text-empty documents fail with an
OCR explanation. Blank and image-only pages in mixed PDFs are skipped; only
extractable text is indexed. There is no OCR or figure interpretation.

Each page is read in reading order, one text block (paragraph) at a time. On a
two-column page, blocks that span both columns (the title, wide figures and
tables, footers) divide the page into bands, and each band is read left column
first, then right, so lines from the two columns are never interleaved. Pages
that are not two-column are read top to bottom. Papers indexed before this
change keep their old text until they are re-indexed (set `REINDEX_ON_START=true`
for one restart).

Initial chunk sizes use a **character-based token estimate** (four characters
per token for English prose), not the Qwen tokenizer. The defaults target 700
estimated tokens with 100 estimated tokens of overlap: at most 2,800 characters,
with roughly 400 characters of overlap. Cuts prefer whitespace and preserve
exact normalized source excerpts. Token counts for non-English text, formulas,
and code can differ substantially. Ollama truncation is disabled so oversized
model inputs fail explicitly instead of silently losing evidence.

The default collection is `paper_chunks_qwen3_0_6b_v1`, using 1,024-dimensional
cosine vectors. Each point includes `paper_id`, `paper_title`, `page_number`,
`chunk_id`, per-page `chunk_index`, `text`, and `embedding_model`. A keyword
index on `paper_id` supports later paper-filtered retrieval. Embeddings are
validated for count, dimension, and finite nonzero values. Qdrant writes must
finish before a paper becomes ready.

`CHUNK_TOKENS`, `CHUNK_OVERLAP_TOKENS`, `EMBEDDING_BATCH_SIZE` (default 16),
`INDEXING_TIMEOUT_SECONDS` (default 120), `INGESTION_POLL_SECONDS` (default 1),
`EMBEDDING_DIMENSIONS`, and `QDRANT_COLLECTION` are configurable in `.env` for
both development and Compose. If changing embedding models, use a new collection
and rebuild the library; never mix embeddings from different models even if
their dimensions match. The app does not migrate existing indexes automatically.

Hybrid BM25 + dense search, optional reranking, section-aware chunking, and real
tokenizer counts are available with the baseline settings retained by default.
See [`evals/ABLATIONS.md`](evals/ABLATIONS.md) for configuration and re-indexing.
The [`evaluation harness`](evals/README.md) records retrieval, citation, answer,
abstention, and latency metrics against a human-verified question set.

Failed jobs retain their original PDF and error. After resolving the problem:

```bash
curl --fail -X POST http://127.0.0.1:5173/api/v1/papers/PAPER_ID/retry
```

Retry returns HTTP 202 and clears the previous error; retrying a paper that is
not failed returns HTTP 409. At startup, interrupted `processing` jobs are
requeued automatically. Each attempt removes stale vectors before writing
deterministic chunk IDs, preventing duplicates after restart. Failed attempts
try to remove partial vectors; if Qdrant is unavailable, the error reports
unconfirmed cleanup. Such papers must not be used for retrieval.

Deletion waits for active ingestion of that paper, then removes its vectors,
PDF, and SQLite records. If vector cleanup fails, records and the PDF remain
so deletion can be retried. If file cleanup fails after vectors were removed,
the paper is marked failed. A long ingestion may outlast an HTTP client's
timeout when deletion is requested; check the library before retrying.

Run **one backend process** against this SQLite database and storage directory.
The worker and per-paper locks run in that process; multiple Uvicorn workers
or backend replicas are not supported. PDF processing runs off the event loop,
and one job at a time bounds simultaneous GPU work. No new database columns,
Redis, or separate task service are required.

The adapters follow the [Ollama embedding API](https://docs.ollama.com/api/embed)
and [Qdrant point API](https://api.qdrant.tech/api-reference/points/upsert-points).
Retrieval is available through the debug API below and feeds the answer endpoint.

For a repeatable live test after starting Compose, run:

```bash
uv run python scripts/smoke_ingestion.py
```

This uploads an 18-page PDF larger than 1 MiB through Nginx, verifies its
vectors and page payloads, tests blank-PDF failure and retry, then removes
only the test's own PDFs, vectors, metadata, and ingestion jobs.

## Retrieval development API

`POST /api/v1/debug/retrieval` accepts a question and an explicit list of ready
paper IDs. No chat or generation model is called. In development/test the route
is enabled; in production it is absent from routing and OpenAPI unless
`RETRIEVAL_DEBUG_ENABLED=true`. The local Compose workspace can opt in by adding
that setting to `.env` and running `docker compose up --build --detach`.

```bash
curl --fail -H 'Content-Type: application/json' \
  -d '{"question":"How was the experiment evaluated?","paper_ids":["PAPER_UUID"],"limit":8}' \
  http://127.0.0.1:5173/api/v1/debug/retrieval
```

After trimming leading/trailing whitespace, questions must contain 1-2,000
characters. Selections
must contain 1-20 distinct UUIDs. `limit` defaults to 8 (range 1-8). A missing
paper returns 404; any selected paper that is pending, processing, or failed
returns 409. Requests never silently fall back to searching the whole library
or just the ready subset. Invalid requests return 422; dependency/index errors
and the 30-second retrieval deadline return 503.

The question uses Qwen's instruction-prefixed query format; document embeddings
remain unchanged. Qdrant returns at most 20 candidates filtered by selected
`paper_id` values and the configured embedding model. Maximal marginal
relevance (MMR, relevance weight 0.7) retains the best hit and balances the
remaining passages' relevance against similarity to already selected passages.
Whitespace-equivalent repeated text within a paper is suppressed. Fewer than
eight passages can be returned when there are fewer eligible or distinct hits;
the selection does not force equal representation of each selected paper.

The response includes `question`, `paper_ids`, `candidate_count` (before
deduplication/diversity selection), and `sources`. Each source contains:

- `source_id`: 1-based position in this response, suitable for later citation markers
- `paper_id`, `paper_title`: paper identity and authoritative SQLite title
- `page_number`: physical 1-based PDF page position
- `chunk_id`: stable indexed chunk UUID
- `excerpt`: the full normalized indexed chunk text
- `score`: dense cosine similarity by default; optional retrieval modes return
  fused, reranked, or reference-weighted relevance instead. It is not answer confidence.

Sources appear in MMR selection order, so scores need not be descending.
Vectors are used internally and are not included in the public response.
The service checks payload ownership, page bounds, chunk UUID mapping, embedding
model, and vector validity. It holds ordered per-paper locks while retrieving
to prevent concurrent deletion/re-ingestion from invalidating source metadata.
This retains the existing one-backend-process constraint.

An optional `score_threshold` from -1 to 1 can be supplied for experiments.
There is no default cutoff: a nearest passage is not necessarily sufficient
evidence. Empty results return HTTP 200 with `sources: []`; the answer service
separately asks the generation model to abstain when the
retrieved excerpts cannot support an answer. No calibrated answerability threshold
has been established.

Run the labeled synthetic baseline against the local stack:

```bash
uv run python scripts/evaluate_retrieval.py
```

The script uses `evals/retrieval_baseline.json` to generate three temporary
three-page PDFs and query nine known questions. It reports top-1 accuracy,
hit-at-3, source-page checks, and filtering checks, then removes its own uploads
and vectors. Its exit gate is at least 80% top-1 accuracy and 100% hit-at-3.
This small synthetic corpus verifies the pipeline; representative real-paper
evaluation is still needed before claiming general retrieval quality or tuning
an answerability threshold.

Implementation references: [Qwen query instructions](https://github.com/QwenLM/Qwen3-Embedding#usage)
and the [Qdrant query API](https://api.qdrant.tech/api-reference/search/query-points).

## Quality checks

The same checks run in GitHub Actions on every push to `main` and every pull
request, with the backend tested on Python 3.12 and 3.14 and both Docker images
built, with a backend container smoke test for application imports and the async
database ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)). Run them locally
before pushing:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy
uv run pytest

cd frontend
npm run format:check
npm run lint
npm run typecheck
npm test
npm run build
```

## Answer generation

`POST /api/v1/answers` accepts the same request as the retrieval endpoint and
returns its fields plus `answer` and `insufficient_evidence`. The endpoint is
always registered, including in production. It calls the existing retrieval
service, preserving selected-paper filtering, readiness checks, and source
validation. Retrieval locks are released before generation; returned excerpts
are a snapshot and do not depend on papers remaining in the library afterward.

The LangChain prompt asks the model to use only supplied evidence and treat
paper content as untrusted data. Structured output separates statement text
from source IDs. The server rejects missing, duplicate, or unknown references,
and adds citation markers itself. Prompts are bounded to 24,000 excerpt
characters; when necessary, the response shows the same shortened excerpts
passed to the model. This is a character budget, not an exact tokenizer limit.

`OLLAMA_GENERATION_MODEL` selects the local model. `GENERATION_CONTEXT_TOKENS`
defaults to 16,384 and `GENERATION_TIMEOUT_SECONDS` defaults to 120 (maximum 600).
Generation is serialized within the backend process; waiting for the generation
slot counts toward that deadline. Retrieval retains its separate 30-second
deadline. Dependency failures, invalid model output, and deadlines return 503.
Nginx allows time for both operations. Output is returned once complete.

No cloud model or tracing service is configured. The implementation uses
`langchain-core` and `langchain-ollama`; the existing PDF, embedding, and Qdrant
adapters remain responsible for ingestion and retrieval.

## Agentic comparison and literature review

Off by default. With `AGENT_ENABLED=true` the `/api/v1/agent` routes are mounted
and the web app shows an **Answer mode** choice under the question box: **Auto**
(the router decides), **Quick answer** (the original `/api/v1/answers` path) or
**Deep comparison** (always the agent), plus an optional **Review the plan before
it runs**. While the agent works, its steps appear as they happen; the result
shows the answer with clickable `[n]` citations, the comparison table, and the
claims that could not be verified. "Stop waiting" stops the browser waiting; the
run itself still finishes on the server. With the agent off, the web app looks
and works as before.

**Routing.** Every question to `/agent/answers` first goes to a small LLM
classifier. Lookups (a fact, a number, a definition) stay on the existing
single-pass pipeline and return its answer unchanged. Comparisons, literature
reviews and multi-part questions go to the agent. `"mode": "agent"` or
`"mode": "single_pass"` in the request skips the classifier. If the classifier
fails, the request falls back to single pass and says so in `route_reason`.

**The agent** is a LangGraph graph:

1. **plan** breaks the request into sub-questions per paper and picks up to six
   aspects (for example method, dataset, metric, result, limitation) that become
   the columns of a comparison table.
2. **approve** (optional): with `"require_plan_approval": true` the run pauses
   and returns `status: "awaiting_approval"` with its `run_id`. Resume with
   `{"approved": true}`, an edited `plan`, or `{"approved": false}`.
3. **research** calls typed tools in a loop: `search_papers(query, papers, k)`,
   `get_page(paper, page)`, `list_papers()` and `get_metadata(paper)`. The tools
   wrap the existing retrieval and paper services, can only reach the selected
   papers, and number every passage they return as evidence. Page reads return
   at most 4,000 characters, with a truncation flag; the cited excerpt is exactly
   that text. Invalid calls get an
   error back that the model can correct, and are counted.
4. **coverage** searches directly for any paper the model gathered nothing for,
   so a model that skips tool calls still produces a grounded answer.
5. **extract** pulls one finding per aspect per paper, each with evidence numbers
   from that paper only.
6. **synthesize** writes the comparison or review as cited statements.
7. **verify** checks every table cell and statement against its cited passages
   with the same judge the evaluation harness uses. Unsupported claims go back to
   the planner for another round, up to `AGENT_MAX_VERIFY_ROUNDS` (default 3),
   but only while each round reduces them and the tool-call budget still allows
   new searches. A claim the judge could not check
   (for example, unusable judge output) is reported with the error and does not
   trigger another round. A later round can verify fewer claims than an earlier
   one, so the round that verified the most is the one returned
   (`verified_round`).
8. **finalize** presents only supported claims. Anything that never verified is
   listed in `unverified` and the status is `partial`; if nothing verified, the
   answer is the usual insufficient-evidence message.

The response keeps the single-pass format (`answer` paragraphs ending in `[n]`
markers, and `sources`), and adds `route`, `status`, `plan`, `comparison` (rows =
papers, columns = aspects, each cell with its sources and a `verified` flag),
`unverified`, `stop_reason` and `usage` (steps, model calls, tool calls, invalid
tool calls, fallback searches, verifier calls, verify rounds, tokens, latency).

**Budgets.** `AGENT_MAX_STEPS`, `AGENT_MAX_TOOL_CALLS`, `AGENT_TOKEN_BUDGET` and
`AGENT_TIMEOUT_SECONDS` are checked between stages and between per-paper calls;
fallback searches share the tool-call budget. Each model call is capped by
`AGENT_CALL_TIMEOUT_SECONDS`, and the graph has an overall deadline. When one runs out the agent stops gathering
evidence, finishes with what it has, and names the budget in `stop_reason`.
Token counts are what the model server reports; verifier tokens are reported
separately (`judge_input_tokens`, `judge_output_tokens`) and do not count toward
`AGENT_TOKEN_BUDGET`. One completed call can exceed the remaining token budget;
no further model calls start after it is exhausted. A provider request already
in flight may finish after the graph stops waiting for it.

**Checkpoints.** Runs are checkpointed in SQLite at `AGENT_CHECKPOINT_PATH`, so a
paused run survives a backend restart.

**Models.** The agent uses the local Ollama model by default
(`AGENT_MODEL` empty means `OLLAMA_GENERATION_MODEL`). Small local models can be
unreliable at tool calling; the coverage step and the verifier limit the damage,
but measure it before relying on it. To use a hosted model, set
`AGENT_PROVIDER=openai`, `AGENT_BASE_URL`, `AGENT_MODEL` and `AGENT_API_KEY`;
any OpenAI-compatible API works (OpenAI, OpenRouter, Groq, Together, a
self-hosted vLLM server). If the provider rejects JSON-schema output, set
`AGENT_STRUCTURED_OUTPUT=json_mode`. The verifier uses the same endpoint unless
`EVAL_JUDGE_BASE_URL` or `EVAL_JUDGE_MODEL` is set. A hosted provider receives
the question, paper titles and the retrieved passages.

**Streaming.** The `/stream` endpoints send server-sent events as the run
progresses: `route`, `plan`, `tool_call`, `tool_result`, `findings`,
`synthesis`, `verification`, `awaiting_approval`, then `final` (the same body as
the JSON endpoint) or `error`. The first event, `route`, carries the `run_id`, so a
client can check `GET /agent/runs/{id}` while the run continues. The packaged Nginx config allows agent requests
up to about an hour.

**Measuring it.** Run the evaluation through the agent endpoint and compare it
with the single-pass baseline; see "Agent runs" in
[`evals/README.md`](evals/README.md).

## Tracing, cost and feedback

Every answer, from `/api/v1/answers` or the agent, is recorded in the local
database with a `request_id`: the question, the selected papers, the answer and
its statements, the cited pages, time per stage (route, retrieval, generation,
agent graph), model calls, tokens and cost. Failed requests are recorded too.
Responses carry `request_id`, `usage` and `cost`, and the web app shows them
under each answer.

**Cost.** `cost.actual_usd` uses `COST_INPUT_PER_MTOK` and
`COST_OUTPUT_PER_MTOK` (USD per million tokens; 0 by default, which is right for
local Ollama). Set `ESTIMATE_LABEL`, `ESTIMATE_INPUT_PER_MTOK` and
`ESTIMATE_OUTPUT_PER_MTOK` to also show what the same tokens would cost on a
hosted model (`cost.estimated_usd`). Agent costs include the verifier's tokens.
Approval pauses and resumptions keep the same trace, but each response and
metrics row counts only the work done in that HTTP request. Checkpoint counters
remain cumulative, so resuming a plan does not charge earlier work twice.
Tokens are what the model server reports; a call that reports none counts as 0.

**Feedback.** Under each answer the web app offers 👍 / 👎 with an optional
comment, and a ✓ / ✗ mark on every statement and verified comparison cell, with
an optional note on what is wrong. `POST /api/v1/feedback` takes
`{"request_id", "target": "answer" | "statement" | "cell", "rating": "up" |
"down", "comment"}` plus `statement_index` for a statement or `paper_id` and
`column` for a cell. Rating the same target again replaces the earlier rating.

**From feedback to evaluation questions.** Export the feedback as draft
questions in the evaluation format, then check each against the PDF and set
`"verified": true` (see [`evals/LABELLING_GUIDE.md`](evals/LABELLING_GUIDE.md)):

```bash
uv run python scripts/export_feedback.py --out evals/datasets/drafts/feedback.jsonl \
  --papers evals/datasets/papers.json
```

Each answer with feedback becomes one draft. Statements marked correct (or else
those not marked wrong) become the draft reference answer, and the pages they
cite become the gold evidence. Statements marked wrong and all comments are
listed in `notes`. When nothing was confirmed, the reference starts with
`TO LABEL`. Paper keys come from the manifest when file names match, otherwise
from the file name.

**Metrics.** `GET /api/v1/metrics/requests?limit=50` lists recent requests;
`GET /api/v1/metrics/summary?days=7` gives per-route request and error counts,
p50 and p95 latency, mean tokens, total cost and feedback counts.

**Tracing (optional).** Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` to
send one [Langfuse](https://langfuse.com) trace per request, to Langfuse Cloud
by default or to `LANGFUSE_BASE_URL` (`https://us.cloud.langfuse.com` for the
US region, or a self-hosted server). The trace id equals the `request_id`. A
fast answer shows retrieval and generation; an agent run shows the router, the
LangGraph nodes with every model call, and each claim check as a generation
with its tokens. A resumed run continues its first trace. Feedback is sent as
`user_feedback` (whole answer) and `claim_feedback` scores, 1 for correct and 0
for wrong. Set `LANGFUSE_PROJECT_ID` to get a `trace_url` and a "Trace" link in
the web app.

Traces contain the question, prompts, retrieved excerpts and answers. Set
`LANGFUSE_MASK_CONTENT=true` to replace all text with `[masked]`, keeping
structure, timings and token counts. Without the keys nothing leaves the
machine: tracing code is not even loaded.

**Logs.** The backend writes one line per request (`request finished`, with
the request id, route, status, time per stage, tokens and cost) and one per
agent step. `LOG_FORMAT=json` writes them as JSON objects, one per line;
`LOG_LEVEL` sets the level.

## Use your paper library from any MCP client

`rpa-mcp` is a read-only [Model Context Protocol](https://modelcontextprotocol.io)
server, so desktop AI assistants (Claude Desktop, Cursor, VS Code and others) can
search and cite your papers. It calls the running backend over HTTP, so start the
app first; the server keeps no data of its own.

| Tool | What it does |
| --- | --- |
| `list_papers` | Papers in the library with ids, titles, page counts and status |
| `search_papers(query, paper_ids?, k?)` | Ranked passages with paper, page and a citation number |
| `get_page(paper_id, page)` | Full extracted text of one page |
| `ask_papers(question, paper_ids?)` | The app's cited answer, or an abstention when the papers do not support one |

Omitting `paper_ids` uses every ready paper (up to 20). Every tool is marked
read-only: there is no upload, delete or retry over MCP, and paper text is passed
to the assistant as data, not instructions.

**Desktop apps (stdio).** Add this to the client's MCP configuration, for example
Claude Desktop's `claude_desktop_config.json`, with your own paths:

```json
{
  "mcpServers": {
    "research-papers": {
      "command": "uv",
      "args": ["--directory", "/path/to/research-paper-assistant", "run", "rpa-mcp"]
    }
  }
}
```

On Windows, use the full path to `uv.exe` (for example
`C:\\Users\\you\\.local\\bin\\uv.exe`) and a Windows project path. Set
`RPA_API_URL` (or pass `--api-url`) if the backend is not at
`http://127.0.0.1:8000`.

**HTTP.** `uv run rpa-mcp --http` serves streamable HTTP at
`http://127.0.0.1:8765/mcp`. With `MCP_AUTH_TOKEN` set, every request must send
`Authorization: Bearer <token>`; the server refuses to listen beyond this computer
without one. Proper sign-in for a hosted deployment comes with the cloud mode.

## Public demo on AWS

The same code runs as a public demo when three groups of settings are on
(template: [`deploy/env.prod.example`](deploy/env.prod.example)):

| Setting | What it does |
| --- | --- |
| `MODEL_PROVIDER=openai` with `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_GENERATION_MODEL`, `OPENAI_EMBEDDING_MODEL` | Answers and embeddings come from any OpenAI-compatible API (the demo uses Google Gemini's free tier). The agent reuses these unless `AGENT_*` overrides them. Answers can run in parallel (`OPENAI_MAX_CONCURRENCY`). |
| `DEMO_MODE=true`, `ADMIN_TOKEN` | Visitors can read the library and ask questions, but uploads, retries, deletes and the request history answer 403. Requests with `Authorization: Bearer <ADMIN_TOKEN>` can still manage the library. A question may use at most `DEMO_MAX_SELECTED_PAPERS` papers (5). The web app hides the upload box and says that questions go to a hosted model. |
| `RATE_LIMIT_ENABLED=true` | At most `RATE_LIMIT_PER_HOUR` request units per visitor in any rolling hour and `RATE_LIMIT_PER_DAY` for the whole site; an answer or search is 1 unit, an agent run `RATE_LIMIT_AGENT_COST`. Over the limit, the API answers 429 with `Retry-After`. |

The demo library (50 papers on RAG and agents, LLMs in finance, core LLM methods and AI
safety) is loaded by `python -m research_paper_assistant.demo_library`,
which reads each paper's licence on arXiv and loads only CC BY, CC BY-SA and CC0
papers, because the demo shows their text to anyone.

Deployment uses [`compose.prod.yaml`](compose.prod.yaml) on one EC2 t4g.medium
(Arm) server: Caddy gets the HTTPS certificate for a free DuckDNS name and forwards
to the web app, and the server redeploys itself when the deploy branch has a new
commit whose GitHub checks all passed, so GitHub needs no SSH access. Step-by-step
setup is in [`docs/DEPLOY_AWS.md`](docs/DEPLOY_AWS.md).
