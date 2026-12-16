# Evaluation Results (`eval/golden_set.py` — 30 Questions)

- **Run Date:** `2026-12-16` | **KB Chunks:** `1026` | **Dataset:** `eval/golden_set.py` (`30` total: `25` in-scope across 5 domains, `5` out-of-scope)
- **Semantic Cache:** Bypassed (`RAGAGENT_DISABLE_CACHE=1`, direct `build_graph()`) | **Errors:** `0`
- **CRAG retries triggered in this run: 1 (id=25)**

## Headline Metrics (In-Scope Questions Only — 25 Questions)

| Scope | Count | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|---:|
| In-Scope KB Domains | 25 | 0.958 | 0.934 | 0.886 | 0.914 |

## Per-Domain Means (In-Scope)

| Domain | Count | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|---:|
| `ai_policy` | 5 | 0.970 | 1.000 | 0.980 | 1.000 |
| `ai_research` | 5 | 0.940 | 0.800 | 0.890 | 0.810 |
| `climate` | 5 | 0.960 | 0.990 | 0.830 | 1.000 |
| `economics` | 5 | 0.920 | 0.880 | 0.780 | 0.760 |
| `health` | 5 | 1.000 | 1.000 | 0.950 | 1.000 |

## Routing Accuracy & Out-of-Scope Handling

- **In-scope -> RAG path (`simple` / `decompose`):** `25/25` (100.0%)
- **Out-of-scope -> web search / refusal (`out_of_scope`):** `5/5` (100.0%)

The four metrics are not meaningful for out-of-scope questions: the golden answers are refusals, while the pipeline answers them via web search. They are excluded from the headline numbers.

## Latency & Provider Usage

- **Measured end-to-end eval latency (in-scope, n=25):** mean `18.55s`, median `15.54s`
- **Measured end-to-end eval latency (all 30 questions):** mean `18.14s`, median `15.59s`
- **Pipeline-only note:** Recorded `latency_seconds` **includes the 4 sequential LLM-judge calls** (`_judge`) in addition to the RAG pipeline run; standalone pipeline-only latency was not timed separately in this CSV.
- **Provider usage counts (questions using each provider):**
  - `groq`: `20/30` questions
  - `groq_fallback`: `10/30` questions
  - `nvidia`: `30/30` questions

## 3 Lowest-Scoring In-Scope Questions

| ID | Domain | Question | Mean Score | Lowest Metric(s) & Scores |
|---:|---|---|---:|---|
| 25 | `ai_research` | What does CRAG stand for in the RAG survey, and how is it categorized in the paper's method comparison table? | 0.375 | context_recall=0.05 (F=0.85, R=0.10, P=0.50, C=0.05) |
| 15 | `economics` | What is the US effective statutory tariff rate underlying the April 2026 WEO projections, compared to the October 2025 forecast? | 0.588 | context_recall=0.10 (F=0.85, R=0.40, P=1.00, C=0.10) |
| 11 | `economics` | What was global growth in the fourth quarter of 2025, on an annualized basis, per the April 2026 WEO? | 0.712 | context_precision=0.40 (F=0.75, R=1.00, P=0.40, C=0.70) |

## Run History

| Run | Chunks | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|---:|
| Run 1 (baseline) | 997 | 0.928 | 0.924 | 0.826 | 0.886 |
| Run 2 (current) | 1026 | 0.958 | 0.934 | 0.886 | 0.914 |

Run 2 improved across all four metrics after fixing `ingestion/structured_chunker.py` so pre-section-marker text (e.g., WHO Chapter 1 intro stats) is indexed instead of dropped (997 to 1,026 chunks) and updating the `id=20` label to reflect Section 1.2's exact 1.54-year breakdown.

### Per-Question Changes (`id=16`, `id=20`, and Mean Delta > 0.15)

| ID | Domain | Run 1 (F / R / P / C; Mean) | Run 2 (F / R / P / C; Mean) | Mean Delta |
|---:|---|---|---|---:|
| 15 | `economics` | 0.90 / 1.00 / 0.50 / 0.90 (mean 0.825) | 0.85 / 0.40 / 1.00 / 0.10 (mean 0.588) | -0.237 |
| 16 | `health` | 0.35 / 0.20 / 0.20 / 0.00 (mean 0.188) | 1.00 / 1.00 / 1.00 / 1.00 (mean 1.000) | +0.812 |
| 20 | `health` | 0.80 / 0.90 / 1.00 / 0.40 (mean 0.775) | 1.00 / 1.00 / 1.00 / 1.00 (mean 1.000) | +0.225 |

## Method and Caveats

Evaluation ran on **2026-12-16** over the **30-question** `eval/golden_set.py` benchmark (5 questions per KB domain plus 5 out-of-scope questions) using `python -X utf8 -m eval.custom_ragas --sleep 3` over the 1,026-chunk KB with the semantic cache bypassed (`build_graph()` directly). Because `ragas` conflicted with LangChain 1.x, these are **custom RAGAS-style LLM-judge metrics** scored by the pipeline's own `SIMPLE` lane (**NVIDIA NIM `qwen/qwen4-35b-a3b`** for routing/HyDE/grading/guardrails/judging), while `COMPLEX` generation used **Groq `qwen/qwen3.8-27b`** (questions 1–20) with automatic failover to **`groq_fallback` `openai/gpt-oss-120b`** (questions 21–30 after `qwen/qwen3.8-27b` reached its 100 RPD limit), which introduces self-judging bias. A 30-question golden set is small (25 in-scope questions) and intended as a regression signal rather than a statistical benchmark; the 5 out-of-scope rows remain preserved in `eval/results/ragas_results.csv` for routing verification but are excluded from the headline metric means.
