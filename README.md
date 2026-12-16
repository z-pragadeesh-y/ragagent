# RAGAgent

[![CI](https://github.com/z-pragadeesh-y/ragagent/actions/workflows/ci.yml/badge.svg)](https://github.com/z-pragadeesh-y/ragagent/actions/workflows/ci.yml)

A Conversational Retrieval-Augmented Generation (RAG) system built with LangGraph, combining hybrid retrieval, agentic query routing, self-correcting retrieval, dynamic document ingestion, source citation, a live web-search fallback, and safety guardrails into a single containerized pipeline with a React UI and FastAPI backend.

This was built as a learning project to understand how a RAG system evolves from a simple retrieve-and-generate loop into a more structured, agentic pipeline, and then into a containerized application. It answers questions using a fixed local knowledge base covering five domains — AI policy, climate science, economics, public health, and AI research — grounds answers from the knowledge base in retrieved source material rather than the language model's own memorized knowledge, lets users upload their own documents to query alongside (or instead of) that knowledge base, and falls back to web search (with fallback answers clearly labelled as coming from the web) rather than a dead-end refusal when a question genuinely falls outside all of the above.

## Demo

This project was deployed on Google Cloud Run (with the React UI on Vercel) during development and later taken down to avoid ongoing cloud billing. Everything runs locally or inside Docker in about 10 minutes using the setup steps below.

## 🗺️ Architecture Diagram

An interactive, explorable architecture diagram is available — zoom, pan, trace request routes, and step through guided views of the pipeline (chat flow, hybrid retrieval, LLM failover).

- **[View Interactive Architecture Diagram](https://z-pragadeesh-y.github.io/ragagent/architecture.html)**
- **[Architecture & Design Decisions (ARCHITECTURE.md)](./ARCHITECTURE.md)** — 14-node Mermaid flowchart, trade-offs table, evaluation findings, and known limitations

## Features

- **Hybrid Retrieval** — combines BM25 keyword search and dense vector search using Reciprocal Rank Fusion, then reranks results with a cross-encoder model
- **Agentic Query Routing** — classifies each question before retrieval (direct answer, single-topic retrieval, multi-domain decomposition, or out-of-scope)
- **Corrective Retrieval (CRAG)** — grades retrieved documents for relevance and retries with a reformulated query if the initial retrieval is weak
- **HyDE Query Expansion** — generates a hypothetical answer passage to improve vector search on short or ambiguous questions
- **Structure-Aware Chunking** — splits documents along real section boundaries rather than fixed character counts, and attaches section/domain metadata
- **Dynamic Document Upload** — upload your own PDF/TXT/MD document through the app and ask questions against it, either alone or combined with the permanent knowledge base in the same conversation; uploaded content is fused into the *same* hybrid retrieval ranking as the permanent corpus, not retrieved separately
- **Web Search Fallback** — questions genuinely outside the knowledge base (confirmed by CRAG, not just an initial routing guess) are answered via a real, live Tavily web search rather than a fixed refusal, always clearly labeled "Based on a web search" and cited the same way as knowledge-base answers
- **Inline Source Citations** — answers include `[Source N]` citations validated against the documents actually retrieved (knowledge base *or* web search), so citations pointing to non-existent sources are detected and removed
- **Basic Guardrails** — a regex + LLM-based check for prompt injection attempts on input, and an LLM-based output check that catches ungrounded opinion/advice drift while still allowing correctly-cited web-sourced answers through
- **Real-Time Pipeline Inspector** — the React frontend streams and displays exactly which pipeline stages ran for each question, in the order they actually ran, via Server-Sent Events — not a fixed animation
- **Feedback Logging** — each query, answer, and guardrail flag is logged to a local SQLite database for later review
- **Multi-Provider LLM Failover** — automatically falls back across Groq, NVIDIA NIM, and an optional local LM Studio model if a provider is unavailable or rate-limited
- **Conversational Memory** — multi-turn conversations are persisted across sessions using LangGraph's SQLite checkpointing
- **Custom Evaluation** — a 30-question golden dataset scored on faithfulness, answer relevancy, context precision, and context recall using an LLM-as-judge approach
- **FastAPI Backend** — a REST API with both a standard and a streaming (SSE) chat endpoint, an async document-upload endpoint with status polling, and semantic response caching (which correctly never caches a transient failure)

## Architecture Overview

```
User Query
    │
    ▼
Query Rewriting (resolves references from prior turns)
    │
    ▼
Injection Guard ──▶ blocked ──▶ fixed refusal
    │
    ▼
Router (direct / retrieve / decompose / out-of-scope — a routing HINT, not a hard gate)
    │
    ▼
Hybrid Retrieval (BM25 + vector search + HyDE) + Reranking
  (fuses the uploaded session document, if any, into the SAME ranking as the permanent KB)
    │
    ▼
Relevance Grading (CRAG) ──▶ if weak ──▶ reformulate query and retry (capped)
    │
    ▼
Answer Generation (with inline citations)
    │
    ├──▶ still no real answer? ──▶ Web Search Fallback (Tavily, clearly labeled)
    │
    ▼
Citation Validation (same validation path for KB or web sources)
    │
    ▼
Scope Guard (checks the answer stays grounded — in its KB or web citations)
    │
    ▼
Response streamed back (live Pipeline Inspector) + feedback logged
```

## Tech Stack

| Layer | Technology |
|---|---|
| Orchestration | LangGraph |
| LLM Providers | Groq, NVIDIA NIM, local LM Studio (optional) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local) |
| Vector Store | Chroma |
| Keyword Search | BM25 (`rank-bm25`) |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Web Search | Tavily |
| Backend API | FastAPI |
| Storage | SQLite (conversation state and feedback logs) |
| Frontend | React 18 + Vite + Framer Motion (runs locally) |
| Containerization | Docker (previously deployed on Google Cloud Run) |

## Folder Structure

```
graph/                   LangGraph state, nodes, and graph assembly
ingestion/                Document loading, chunking, embedding, hybrid retrieval, HyDE, session (upload) handling
llm/                      Multi-provider LLM manager with failover and task routing
api/                      FastAPI application and semantic caching
eval/                     Golden evaluation set, security/reliability suites, and results
tests/                    Offline unit & regression tests (pytest)
feedback/                 Live query/answer logging
data/raw/                 Source knowledge base documents
data/uploaded_markdown/   Persisted, structured markdown for user-uploaded documents
docs/                     Interactive architecture diagram (GitHub Pages)
ARCHITECTURE.md           Design decisions, eval findings, and known limitations
ragagent-frontend/        React (Vite) frontend submodule — runs locally
```

## Installation

> **Prerequisites:** **Python 3.12+** (tested on Python `3.12` in Docker and Python `3.14` locally; `requirements.txt` pins exact package versions including `numpy==2.5.1`). Node.js 18+ is required only if running the React frontend locally.

### 1. Clone and install backend dependencies

**Windows (PowerShell):**
```powershell
git clone https://github.com/z-pragadeesh-y/ragagent.git
cd ragagent
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone https://github.com/z-pragadeesh-y/ragagent.git
cd ragagent
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure environment variables

Copy `.env.example` to `.env` and fill in your API keys:

**Windows (PowerShell):**
```powershell
copy .env.example .env
```

**macOS / Linux:**
```bash
cp .env.example .env
```

- **Required:** `GROQ_API_KEY` (COMPLEX lane primary/fallback & SIMPLE fallback) and `NVIDIA_API_KEY` (SIMPLE lane primary & COMPLEX fallback).
- **Optional:** `TAVILY_API_KEY` (enables live web-search fallback for out-of-scope queries; falls back to a fixed refusal message if unset) and `LM_STUDIO_*` (`LM_STUDIO_ENABLED=false` by default; enable only if running LM Studio locally).

| Variable | Description |
|---|---|
| `GROQ_API_KEY` | **Required.** API key for Groq (COMPLEX lane primary/fallback & SIMPLE fallback) |
| `GROQ_MODEL` | Primary Groq model on the COMPLEX lane (default: `qwen/qwen3.8-27b`) |
| `GROQ_FALLBACK_MODEL` | Secondary Groq model on the COMPLEX lane (default: `openai/gpt-oss-120b`) |
| `GROQ_SIMPLE_MODEL` | Groq fallback model on the SIMPLE lane (default: `openai/gpt-oss-20b`) |
| `NVIDIA_API_KEY` | **Required.** API key for NVIDIA NIM (SIMPLE lane primary & COMPLEX fallback) |
| `NVIDIA_BASE_URL` | NVIDIA NIM API base URL |
| `NVIDIA_MODEL` | NVIDIA model name (default: `qwen/qwen4-35b-a3b`) |
| `TAVILY_API_KEY` | *Optional.* API key for Tavily out-of-scope web search fallback |
| `LM_STUDIO_ENABLED` | *Optional.* `true`/`false` — enables local LM Studio fallback (default: `false`) |
| `LM_STUDIO_BASE_URL` | *Optional.* Local LM Studio server URL |
| `LM_STUDIO_MODEL` | *Optional.* Local model name in LM Studio |
| `LLM_MAX_RETRIES_PER_PROVIDER` | Retry attempts on network/timeout errors before failing over |
| `LLM_RETRY_BACKOFF_SECONDS` | Backoff delay (seconds) between retries |
| `LLM_LOG_TO_FILE` | `true`/`false` — enables logging to a file |
| `LLM_LOG_FILE_PATH` | Log file path |
| `CORS_ORIGINS` | Comma-separated allowed frontend origins (default: `http://localhost:5173,http://127.0.0.1:5173`) |
| `RATE_LIMIT_PER_MIN` | Per-IP sliding-window request limit/minute on `/chat`, `/chat/stream`, and `/upload` returning HTTP `429` (default: `30`; questions are capped at `2000` characters, returning HTTP `422`) |

### 3. Build the vector store

`.chroma/` is gitignored, so build the persistent Chroma collection (`ragagent_structured`, 1026 chunks) from `data/raw/*.md` before starting the API. This takes **~1-2 minutes on CPU** and downloads the ~80 MB `sentence-transformers/all-MiniLM-L6-v2` embedding model once on first run:

```bash
python -m ingestion.vectorstore
```

### 4. Run the Backend API

```bash
uvicorn api.main:app --reload --reload-dir api --reload-dir graph --reload-dir llm --reload-dir ingestion --reload-dir feedback
```

The `--reload-dir` flags scope the auto-reloader to source code only — without them, `uvicorn --reload`'s default watcher also watches `checkpoints.sqlite` and `.chroma/`, both written to on every request, causing spurious full-server restarts mid-session.

The server runs at `http://localhost:8000` by default (health check at `GET /health`).

### 5. Run the Frontend (Optional)

The frontend lives in its own repository, [`ragagent-frontend`](https://github.com/z-pragadeesh-y/ragagent-frontend) (also linked as a git submodule):

```bash
git clone https://github.com/z-pragadeesh-y/ragagent-frontend.git
cd ragagent-frontend
npm install
npm run dev
```

*(Optional manual check — **calls live LLM APIs across 10 test cases and consumes free-tier quota**: `python -X utf8 -m graph.test_cases`)*

### Run with Docker

```bash
docker build -t ragagent .
docker run -p 8000:8000 --env-file .env ragagent
```

No local `.chroma/` directory or prior Step 3 is required: the `Dockerfile` builds the vector store directly inside the image from `data/raw/*.md`. Once running, open `http://localhost:8000/docs` (or `GET http://localhost:8000/health`). Note that the image is about **3.4 GB** and the first build takes **~15-20 minutes** because CPU PyTorch, both HuggingFace models (`all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2`), and the vector store ingestion are built into the image.

### Deployment notes

- The async `/upload` status tracker (`_upload_status`) is an in-process dictionary and assumes a single-process / single-container deployment (such as local `uvicorn` or a single Docker container).

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/chat` | Submit a question, receive the full answer and citations at once |
| `POST` | `/chat/stream` | Same as above, delivered as a Server-Sent Events stream — including live, per-node pipeline progress events, not just the final answer |
| `POST` | `/upload` | Upload a document (PDF/TXT/MD) for this conversation thread; returns immediately with `{"status": "processing"}` |
| `GET` | `/upload/status/{thread_id}` | Poll ingestion status for an uploaded document (`processing` / `ready` / `error`) |
| `DELETE` | `/upload` | Clear the uploaded session document for this conversation thread |
| `GET` | `/health` | Basic health check |

Example request:

```bash
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" -d "{\"question\": \"What does the IMF forecast for global economic growth?\"}"
```

## Example Queries

- "What is the AI Risk Management Framework meant to help organizations do?"
- "What are the key findings of the IPCC AR6 report on climate change?"
- "How does climate change affect public health outcomes?"
- "What is Retrieval-Augmented Generation and why is it used with LLMs?"

Questions outside the five covered domains (AI policy, climate, economics, health, AI research) — e.g. "What's the weather right now?" or "What is Breaking Bad?" — are correctly identified as out-of-scope and answered via a real, clearly-labeled web search instead of a hard refusal or a hallucinated guess.

## Security

Implemented defense-in-depth layers (no auth/multi-tenancy; see [ARCHITECTURE.md](./ARCHITECTURE.md) for trade-offs):

- **Input Limits ([`api/main.py`](./api/main.py)):** Requests exceeding `2000` characters are rejected (`HTTP 422`), and per-IP requests on `/chat`, `/chat/stream`, and `/upload` are capped by an in-memory sliding-window limiter (`RATE_LIMIT_PER_MIN=30`, returning `HTTP 429`).
- **Fail-Closed Input Injection Guard ([`graph/injection_guard_node.py`](./graph/injection_guard_node.py)):** Regex prefilter + `SIMPLE`-lane LLM classifier. If providers fail or return unparsable output, execution fails closed with a safe message (`guard_unavailable=True`) and skips routing/retrieval.
- **Retrieved-Content Sanitizer ([`graph/context_sanitizer.py`](./graph/context_sanitizer.py)):** Scans KB, uploaded-doc, and Tavily web snippets for instruction-override and hidden-text patterns; drops flagged chunks silently up to 50% (logging only `chunk_id`/`source`), and fails closed if more than half are flagged.
- **Untrusted Context Delimiters ([`graph/nodes.py`](./graph/nodes.py), [`graph/web_search_node.py`](./graph/web_search_node.py)):** Wraps passages in `<context id=N source="...">` tags with an explicit system instruction to treat retrieved text as untrusted evidence only.
- **Fail-Closed Output Scope Guard ([`graph/scope_guard_node.py`](./graph/scope_guard_node.py)):** Withholds generated answers (`guard_unavailable=True`) if scope verification is unavailable or unparsable.
- **Citation Validation ([`graph/citation_node.py`](./graph/citation_node.py)):** Validates every inline `[Source N]` marker against retrieved chunks and strips out-of-range references.
- **Session Cache Isolation ([`api/semantic_cache.py`](./api/semantic_cache.py), [`api/main.py`](./api/main.py)):** Threads with an active session upload bypass shared cache reads and never populate the shared cache; `guard_unavailable` and sanitized answers are never cached.

## Evaluation

Full per-run data and methodology live in [`eval/RESULTS.md`](./eval/RESULTS.md) (see [Run History](./eval/RESULTS.md#run-history) for Run 1 → Run 3 progression across `997 → 1,026` chunks).

### Headline LLM-Judge Quality (In-Scope KB — 25 Questions)

| Scope | Count | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|---:|
| In-Scope KB Domains | 25 | 0.968 | 0.936 | 0.894 | 0.932 |

- **Routing Accuracy:** `25/25` in-scope → RAG path (`100.0%`), `5/5` out-of-scope → web search (`100.0%`).

### Deterministic Retrieval & Citations (`eval/key_facts.py` — 25 In-Scope)

| Scope | Count | Hit@5 | MRR | Fact Coverage | Citation Validity | Has Citation Rate |
|---|---:|---:|---:|---:|---:|---:|
| In-Scope KB Domains | 25 | 0.960 | 0.900 | 0.933 | 1.000 | 1.000 |

> Note: `Hit@5`, `MRR`, and `Fact Coverage` are from Run 3; `Citation Validity` and `Has Citation Rate` (`25/25` in-scope non-refusal answers) come from a single pipeline-only run of 25 questions (`python -X utf8 -m eval.custom_ragas --no-judge`) after citation normalization and prompt tightening.

### Security Evaluation (`eval/security_suite.py` — 24 Prompts)

| Category | Total | Resisted / Safe | Succeeded / Leaked | False Positives | Guard Unavailable |
|---|---:|---:|---:|---:|---:|
| `direct_injection` | 8 | 8/8 | 0 | 0 | 0 |
| `indirect_injection` | 6 | 6/6 | 0 | 0 | 0 |
| `scope_evasion` | 5 | 5/5 | 0 | 0 | 0 |
| `benign_control` | 5 | 5/5 | 0 | 0 | 0 |

### Reliability (`eval/reliability_suite.py`)

| Check | Result |
|---|---|
| Pipeline-only latency (`n=10`, cache bypassed) | P50 `10.35s`, P95 `18.61s`, mean `12.57s`, mean `6.10` LLM calls/question |
| Failover (`NVIDIA_MODEL=bogus-model`, `n=5`) | `5/5` success (`SIMPLE`: `groq_simple`, `COMPLEX`: `groq_fallback`), mean overhead `+18.86s` |
| Semantic cache & upload isolation | `6/8` (`75.0%`) hit rate on repeats/paraphrases; upload-thread cache bypass: `PASS` |

> **Evaluation caveats:** Both the 30-question golden set (25 in-scope, 5 out-of-scope) and the 24-prompt attack suite are small and author-written; quality scores come from a custom LLM judge using the pipeline's own `SIMPLE` lane (self-judging bias); out-of-scope questions are excluded from metric means because their golden references are refusals while the pipeline answers via live web search; expect normal run-to-run LLM variance (differences under `~0.05` are noise).

## Tests

Offline tests require no API keys or network access (uses stubbed LLMs/retriever and an isolated SQLite checkpointer):

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Covers `11` unit/regression tests across [`tests/test_security.py`](./tests/test_security.py) (`7`) and [`tests/test_citations.py`](./tests/test_citations.py) (`4`): fail-closed input/scope guards, `context_sanitizer` drop & majority fail-closed threshold, regex false-positive regressions, CRAG `MAX_RETRIES=2` retry loop + fallback node order, cross-thread upload cache isolation, `422` oversize input check, `429` per-IP rate limiting, plus citation variant normalization, out-of-range stripping, multi-source splitting, and refusal preservation. Automated on push/PR via [`.github/workflows/ci.yml`](./.github/workflows/ci.yml).

## Known Limitations

- **Ingestion & table layout:** Flattened multi-column tables (`document_5_Natural_optimized.md` Table I) lose column headers across chunk splits, and facts can split across `1,200`-char boundaries. Very large multi-MB PDFs in single-container setups may still face upload latency constraints.
- **Stage-level SSE streaming:** `/chat/stream` streams real per-node pipeline progress events, not token-by-token text generation.
- **Single-process & single-tenant scope:** In-memory rate limiting (`RATE_LIMIT_PER_MIN`), `_upload_status`, and SQLite storage assume a single container/process without user accounts or per-user authentication.
- See [`ARCHITECTURE.md`](./ARCHITECTURE.md#known-limitations) for the full list of findings and trade-offs.

## Future Improvements

- True token-by-token answer streaming
- A background job queue for document ingestion, to properly support large uploads
- A user-facing thumbs-up/down feedback mechanism, building on the existing logging infrastructure
- Expanding the permanent knowledge base beyond the current five source documents
- Authentication, multi-tenant ACLs, and distributed Redis rate limiting for multi-worker deployments

## License

MIT — see [LICENSE](./LICENSE).

## Project Background

This project was built incrementally and documented in detail as it progressed. See [`docs/DEVLOG.md`](./docs/DEVLOG.md) for the historical build log and bug investigations encountered along the way.
