# RAGAgent Architecture

RAGAgent is a 14-node LangGraph conversational RAG pipeline backed by hybrid retrieval (Chroma dense + BM25 + cross-encoder reranking), corrective self-retrieval (CRAG), session-isolated document uploads, fail-closed safety guardrails, and dual-lane LLM failover.

For an interactive explorer of the runtime components, see [docs/architecture.html](./docs/architecture.html) ([live GitHub Pages view](https://z-pragadeesh-y.github.io/ragagent/architecture.html)).

---

## 14-Node LangGraph Pipeline

```mermaid
flowchart TD
    START([START]) --> rewrite_query[rewrite_query]
    rewrite_query --> injection_guard[injection_guard]

    injection_guard -->|blocked or guard_unavailable| update_history[update_history]
    injection_guard -->|clean| router[router]

    router -->|direct| direct_answer[direct_answer]
    direct_answer --> update_history

    router -->|simple| retrieve[retrieve]
    router -->|decompose| decompose_retrieve[decompose_retrieve]
    router -->|out_of_scope| out_of_scope[out_of_scope / web_search]

    retrieve --> check_relevance[check_relevance]
    check_relevance -->|is_relevant| grade_documents[grade_documents]
    check_relevance -->|empty| out_of_scope

    grade_documents -->|passed| generate[generate]
    grade_documents -->|retry &lt; 2| reformulate_query[reformulate_query]
    reformulate_query --> retrieve
    grade_documents -->|retry &gt;= 2| out_of_scope

    decompose_retrieve --> generate

    generate -->|answer| citation[citation]
    generate -->|insufficient context phrase| out_of_scope

    out_of_scope --> citation
    citation --> scope_guard[scope_guard]
    scope_guard --> update_history
    update_history --> END([END])
```

**Runtime topology:**
- **API layer ([`api/main.py`](./api/main.py)):** FastAPI endpoints (`/chat`, `/chat/stream`, `/upload`, `/upload/status/{thread_id}`, `/DELETE /upload/{thread_id}`, `/health`), Pydantic max-length validation (`2000` chars → HTTP `422`), sliding-window per-IP rate limiter (`RATE_LIMIT_PER_MIN=30` → HTTP `429`), semantic cache (`SemanticCache`), and background SQLite feedback logging ([`feedback/feedback_logger.py`](./feedback/feedback_logger.py)).
- **Knowledge base & session isolation:** Permanent 5-domain KB (`1,026` chunks in `.chroma/` `ragagent_structured` across `ai_policy`, `ai_research`, `climate`, `economics`, `health`) plus optional per-thread Chroma + BM25 session indexes in `.chroma_sessions/{thread_id}`.

---

## Design Decisions

| Decision | Why | Alternative Rejected |
|---|---|---|
| **Hybrid Dense + BM25 with RRF (`k=60`, `fusion_k=15`)** | Combines semantic matching with exact acronyms/stat numbers (e.g., `P.L. 116-283`, `66.8`, `1.09°C`) across a unified candidate pool (permanent KB + uploaded session chunks). | Vector-only search (misses exact tokens/codes) or keyword-only BM25 (misses paraphrased concepts). |
| **HyDE on dense retrieval only** | Expands short queries into hypothetical answers for embedding similarity while keeping raw keywords on BM25 so prose doesn't dilute exact term weights. | Passing HyDE prose into BM25 (hurts exact keyword overlap) or skipping HyDE (weaker semantic recall on terse queries). |
| **Cross-encoder reranking (`ms-marco-MiniLM-L-6-v2`)** | Jointly scores query–chunk pairs over up to 30 fused candidates before slicing top `RETRIEVAL_K=5`, sharply boosting precision over bi-encoder cosine alone. | Top-K straight from RRF (noisier ordering) or LLM listwise reranking (extra API latency and quota cost). |
| **CRAG grading loop (`MAX_RETRIES=2`)** | Evaluates retrieved chunks in a single LLM call and reformulates up to twice before falling back to Tavily web search, avoiding dead-end hallucinations on bad first-pass queries. | Unbounded retries (infinite loop/quota burn) or trusting the initial router classification blindly (false negatives on domain phrasing). |
| **Dual-lane LLM failover (`NVIDIA-first` on `SIMPLE`)** | Routes high-frequency classification/grading/guard/HyDE calls (`SIMPLE`: `nvidia` → `groq_simple` → `local_lm_studio`) away from Groq's stricter free-tier RPD/TPM quota, reserving `COMPLEX` (`groq` → `groq_fallback` → `nvidia` → `local_lm_studio`) for synthesis. | Single provider (outages break the app) or Groq-first on all tasks (quickly exhausts free-tier daily/minute quotas). |
| **Fail-closed input & output guards** | Both `injection_guard` (LLM fallback) and `scope_guard` replace unverified outputs with `GUARD_UNAVAILABLE_MESSAGE` (`guard_unavailable=True`) on provider outage or unparsable verdicts rather than letting unchecked text through. | Failing open (`return False`) on errors/gibberish (silently disables security during outages or degraded outputs). |
| **Retrieved-content sanitizer + `<context>` delimiters** | Scans retrieved KB/upload/web passages in [`graph/context_sanitizer.py`](./graph/context_sanitizer.py), drops flagged chunks (`>50%` fails closed), and wraps survivors in `<context id=N source="...">` untrusted-data tags. | Forwarding raw `[Source N]` blocks unprotected (exposes generator directly to indirect prompt injection inside uploaded/web text). |
| **Deterministic ingestion & chunking** | [`structured_chunker.py`](./ingestion/structured_chunker.py) and [`markdown_generator.py`](./ingestion/markdown_generator.py) structure uploads and KB markdown via regex/YAML boundaries (`0` LLM calls per chunk, eliminating the legacy 167 sequential LLM calls / `15+` min upload timeout). | Per-chunk LLM summarization/structuring during ingestion (slow, costly, rate-limit prone). |
| **Semantic cache with upload & guard isolation** | Caches stable public KB responses (`cosine >= 0.95`, 1h TTL) while bypassing reads when `has_session_doc(thread_id)` is active and never storing upload, `guard_unavailable`, or sanitized responses. | Keying cache globally by question string only (leaks private uploaded-doc answers across threads). |
| **SQLite checkpointing (`checkpoints.sqlite`)** | Persists multi-turn `chat_history` per `thread_id` locally with LangGraph `SqliteSaver` so `/chat` stays stateful across turns with zero external DB infrastructure. | In-memory dict history (lost on restart) or external Postgres/Redis (overkill for single-container deployment). |

---

## What the Evaluation Found

1. **Pre-marker ingestion bug resolved (`997 → 1,026` chunks):** Tracing failing eval questions (`id=16`, `id=20`) showed `_split_into_sections` in [`ingestion/structured_chunker.py`](./ingestion/structured_chunker.py) silently discarded text preceding each markdown file's first YAML section marker (4,007 chars in WHO Health Chapter 1 and 11,089 chars in IPCC AR6). Fixing pre-marker retention, rebuilding `.chroma/` (`997 → 1,026` chunks), and aligning `id=20`'s ground truth lifted `id=16` from `0.188` to `1.000` and improved in-scope LLM-judge means from `0.928 / 0.924 / 0.826 / 0.886` (Run 1) to `0.958 / 0.934 / 0.886 / 0.914` (Run 2) and `0.968 / 0.936 / 0.894 / 0.932` (Run 3).
2. **Cross-session semantic cache leak fixed:** Testing shared `SemanticCache` keyed only by query uncovered that a second thread asking the same question could receive a prior thread's uploaded-document answer (`from_cache=True`). Bypassing shared cache reads/writes for session uploads closed the leak (`upload_thread_bypassed_cache: True`).
3. **Regex false positive caught & narrowed:** Security suite run 1 recorded `1/5` false positives on benign controls because bare `r"\bact as\b"` blocked `"How can fiscal buffers act as a stabilizer..."` (`id=22`). Narrowing the pattern to instruction-style phrasings eliminated the false positive while keeping `8/8` direct-injection blocking intact.
4. **Citation variant normalization:** The model sometimes wrote citations as `【Source N】` or with non-breaking spaces, which the validator did not recognise; citations are now normalised before validation, and coverage was re-measured (`25/25` in-scope answers with at least one valid citation in a single pipeline-only run of 25 questions).

---

## Known Limitations

- **Flattened tables can lose column headers (`id=25`):** Survey Table I in `document_5_Natural_optimized.md` is flattened onto dense lines and split at `1,200` chars, separating individual method rows from header context (`id=25` scored `mean=0.450`).
- **Specific numeric lookup misses (`id=15`):** Exact comparison facts still occasionally miss top-5 (`id=15` in `economics` scored `hit@5=0` and `context_recall=0.15`).
- **Top-5 window can dilute precision:** Returning a fixed `RETRIEVAL_K=5` includes adjacent but unneeded passages on narrow factual queries (`context_precision` `0.79`–`0.90` on climate/economics/ai_research).
- **Facts split across sub-chunk boundaries:** Related statistics inside long sections can fall on opposite sides of `1,200`-character recursive splits (e.g., `63.5` and `61.9` in WHO Chapter 1 prose).
- **Provider failover latency penalty:** Disabling the primary `SIMPLE` provider (`NVIDIA_MODEL=bogus-model`) succeeded `5/5` times via `groq_simple`, but added `+18.86s` mean latency overhead (`13.30s → 32.16s`).
- **LLM-judge & run-to-run variance:** Custom RAGAS-style scores are judged by the pipeline's own `SIMPLE` lane and vary slightly between runs (`id=20` moved `-0.150` from Run 2 to Run 3 with `guard_unavailable=False`).
- **Title-only `Introduction` chunks:** Preserving text before the first section marker emits two minimal title-only chunks where documents start directly with titles (`document_1_AI_optimized.md` = `64` chars, `document_3_Economics_optimized.md` = `106` chars).
- **Single-process state assumptions:** In-memory sliding-window rate limiting (`RATE_LIMIT_PER_MIN`) and `_upload_status` tracking assume a single worker/container process.
- **Single-tenant access model:** No authentication, user accounts, or ACL enforcement beyond caller-supplied `thread_id` session scoping.
- **Non-exhaustive guardrails:** Input/context filters combine deterministic regexes and LLM classification; novel paraphrased or multi-turn attacks outside those patterns are not guaranteed to be blocked.
- **Free-tier API quota dependence:** Heavy runs exhaust `qwen/qwen3.8-27b`'s 100 RPD quota and rely on `groq_fallback` (`openai/gpt-oss-120b`) and NVIDIA NIM quotas.
- **Stage-level SSE streaming:** `/chat/stream` streams real per-node pipeline progress events incrementally via `queue.Queue`, not token-by-token text generation.
