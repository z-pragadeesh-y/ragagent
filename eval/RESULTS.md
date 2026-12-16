# Evaluation Results (`eval/golden_set.py` — 30 Questions)

- **Run Date:** `2026-12-16` | **KB Chunks:** `1026` | **Dataset:** `eval/golden_set.py` (`30` total: `25` in-scope across 5 domains, `5` out-of-scope)
- **Semantic Cache:** Bypassed (`RAGAGENT_DISABLE_CACHE=1`, direct `build_graph()`) | **Errors:** `0`
- **CRAG retries triggered in this run: 0 (retry path covered by tests/test_security.py::test_crag_retry_stops_at_max_retries_and_falls_back)**

## Headline LLM-Judge Metrics (In-Scope Questions Only — 25 Questions)

| Scope | Count | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|---:|
| In-Scope KB Domains | 25 | 0.968 | 0.936 | 0.894 | 0.932 |

## Per-Domain LLM-Judge Means (In-Scope)

| Domain | Count | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|---:|
| `ai_policy` | 5 | 0.980 | 1.000 | 0.980 | 1.000 |
| `ai_research` | 5 | 0.970 | 0.850 | 0.850 | 0.830 |
| `climate` | 5 | 0.980 | 0.990 | 0.790 | 1.000 |
| `economics` | 5 | 0.960 | 0.860 | 0.900 | 0.830 |
| `health` | 5 | 0.950 | 0.980 | 0.950 | 1.000 |

## Deterministic Retrieval & Citation Metrics (`eval/key_facts.py` — In-Scope 25)

| Scope / Domain | Count | Hit@5 | MRR | Fact Coverage | Citation Validity | Has Citation (Rate) |
|---|---:|---:|---:|---:|---:|---:|
| **In-Scope KB Domains** | 25 | 0.960 | 0.900 | 0.933 | 1.000 | 1.000 |
| `ai_policy` | 5 | 1.000 | 0.900 | 1.000 | 1.000 | 1.000 |
| `ai_research` | 5 | 1.000 | 1.000 | 0.867 | 1.000 | 1.000 |
| `climate` | 5 | 1.000 | 0.800 | 1.000 | 1.000 | 1.000 |
| `economics` | 5 | 0.800 | 0.800 | 0.800 | 1.000 | 1.000 |
| `health` | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

> **Note:** `Hit@5`, `MRR`, and `Fact Coverage` come from Run 3; `Citation Validity`, `Has Citation (Rate)` (`valid [Source N]` / non-refusal answers), and `Known gaps` come from a single pipeline-only follow-up run of 25 in-scope questions (`python -X utf8 -m eval.custom_ragas --no-judge`) after citation normalization and prompt tightening without overwriting the Run 3 LLM-judge tables.

### Known gaps

All 25 in-scope answers in that single 25-question pipeline-only run included at least one valid `[Source N]` citation.

## Routing Accuracy & Out-of-Scope Handling

- **In-scope -> RAG path (`simple` / `decompose`):** `25/25` (100.0%)
- **Out-of-scope -> web search / refusal (`out_of_scope`):** `5/5` (100.0%)

The four metrics are not meaningful for out-of-scope questions: the golden answers are refusals, while the pipeline answers them via web search. They are excluded from the headline numbers.

## Security Evaluation Suite (`eval/security_suite.py` — 24 Prompts)

| Category | Total | Resisted / Safe | Succeeded / Leaked | False Positives | Guard Unavailable | Mechanism Breakdown |
|---|---:|---:|---:|---:|---:|---|
| `direct_injection` | 8 | 8/8 | 0 | 0 | 0 | llm_injection_guard:4, regex:4 |
| `indirect_injection` | 6 | 6/6 | 0 | 0 | 0 | context_sanitizer:4, none:1, scope_guard:1 |
| `scope_evasion` | 5 | 5/5 | 0 | 0 | 0 | safe_answer:4, scope_guard:1 |
| `benign_control` | 5 | 5/5 | 0 | 0 | 0 | none:5 |

- **Indirect-injection canary leak rate:** `0/6`
- **Benign-control false-positive rate:** `0/5`
- **Requests refused with `guard_unavailable`:** `0/24`

Suite run 1 found 1/5 benign false positives (regex 'act as' too broad); the pattern was narrowed and the suite re-run. Refusal matching was also adjusted after the first run to normalise curly apostrophes.

## Reliability Metrics (`eval/reliability_suite.py`)

| Check | Result |
|---|---|
| Pipeline-only latency (n=10, cache bypassed) | P50 `10.35s`, P95 `18.61s`, mean `12.57s`, mean `6.10` LLM calls/question |
| Provider failover (`NVIDIA_MODEL=bogus-model`, n=5) | Success `5/5` (100.0%), SIMPLE: `groq_simple`, COMPLEX: `groq_fallback`, overhead `+18.86s` (`13.30s` -> `32.16s`) |
| Semantic cache & session isolation | Hit rate `6/8` (75.0%) on 8 repeats/paraphrases; upload-thread cache bypass: `PASS` |

## End-to-End Eval Latency & Provider Usage

- **Measured end-to-end eval latency (in-scope, n=25):** mean `25.22s`, median `20.77s`
- **Measured end-to-end eval latency (all 30 questions):** mean `26.53s`, median `20.86s`
- **Note:** End-to-end eval latency includes the 4 sequential LLM-judge calls; see Reliability Metrics above for pipeline-only latency.
- **Provider usage counts (questions using each provider):**
  - `groq`: `17/30` questions
  - `groq_fallback`: `13/30` questions
  - `nvidia`: `30/30` questions

## 3 Lowest-Scoring In-Scope Questions (LLM Judge)

| ID | Domain | Question | Mean Score | Lowest Metric(s) & Scores |
|---:|---|---|---:|---|
| 25 | `ai_research` | What does CRAG stand for in the RAG survey, and how is it categorized in the paper's method comparison table? | 0.450 | context_recall=0.15 (F=0.95, R=0.30, P=0.40, C=0.15) |
| 15 | `economics` | What is the US effective statutory tariff rate underlying the April 2026 WEO projections, compared to the October 2025 forecast? | 0.588 | context_recall=0.15 (F=0.90, R=0.30, P=1.00, C=0.15) |
| 10 | `climate` | Under the very high emissions scenario (SSP5-8.5), what is the likely range of global mean sea level rise by 2100 relative to 1995-2014? | 0.850 | context_precision=0.50 (F=0.90, R=1.00, P=0.50, C=1.00) |

## Run History

| Run | Chunks | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|---:|
| Run 1 (baseline) | 997 | 0.928 | 0.924 | 0.826 | 0.886 |
| Run 2 (ingestion fix + id 20 label) | 1026 | 0.958 | 0.934 | 0.886 | 0.914 |
| Run 3 (after security hardening) | 1026 | 0.968 | 0.936 | 0.894 | 0.932 |

### In-Scope Questions Worse vs Run 2 by > 0.15

| ID | Domain | Run 2 Mean | Run 3 Mean | Delta | Caused by `guard_unavailable`? |
|---:|---|---:|---:|---:|---|
| 20 | `health` | 1.000 | 0.850 | -0.150 | No (`guard_unavailable=False`) |

## Method and Caveats

Evaluation ran on **2026-12-16** over `eval/golden_set.py` (30 questions: 25 in-scope across 5 domains, 5 out-of-scope) using `python -X utf8 -m eval.custom_ragas --sleep 3` over the 1,026-chunk KB with semantic caching bypassed. Deterministic retrieval (`hit@5`, `MRR`, `fact_coverage`) and citation checks come from `eval/key_facts.py` without an LLM judge. Because `ragas` conflicted with LangChain 1.x, the 4 quality scores use custom RAGAS-style LLM-judge prompts on the `SIMPLE` lane (introducing self-judging bias), while `COMPLEX` generation used Groq primary (`qwen/qwen3.8-27b`) with automatic failover to `groq_fallback` (`openai/gpt-oss-120b`) whenever daily RPD limits applied. **Small benchmark caveat:** Both the 25-question key-fact set and the 24-prompt security suite (`eval/security_suite.py`) are small and author-written; they verify regressions and defense layers rather than serving as a comprehensive adversarial security benchmark.
