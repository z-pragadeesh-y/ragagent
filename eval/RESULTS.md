# Evaluation Results (`eval/golden_set.py` — 30 Questions)

- **Run Date:** `2026-12-16` | **Dataset:** `eval/golden_set.py` (`30` total: `25` in-scope across 5 domains, `5` out-of-scope)
- **Semantic Cache:** Bypassed (`RAGAGENT_DISABLE_CACHE=1`, direct `build_graph()`) | **Errors:** `0`
- **CRAG retries triggered in this run: 0 (retry path not exercised by this golden set)**

## Headline Metrics (In-Scope Questions Only — 25 Questions)

| Scope | Count | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|---:|
| In-Scope KB Domains | 25 | 0.928 | 0.924 | 0.826 | 0.886 |

## Per-Domain Means (In-Scope)

| Domain | Count | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---:|---:|---:|---:|---:|
| `ai_policy` | 5 | 0.980 | 1.000 | 1.000 | 1.000 |
| `ai_research` | 5 | 0.930 | 0.810 | 0.810 | 0.830 |
| `climate` | 5 | 0.960 | 0.990 | 0.800 | 1.000 |
| `economics` | 5 | 0.940 | 1.000 | 0.680 | 0.920 |
| `health` | 5 | 0.830 | 0.820 | 0.840 | 0.680 |

## Routing Accuracy & Out-of-Scope Handling

- **In-scope -> RAG path (`simple` / `decompose`):** `25/25` (100.0%)
- **Out-of-scope -> web search / refusal (`out_of_scope`):** `5/5` (100.0%)

The four metrics are not meaningful for out-of-scope questions: the golden answers are refusals, while the pipeline answers them via web search. They are excluded from the headline numbers.

## Latency & Provider Usage

- **Measured end-to-end eval latency (in-scope, n=25):** mean `18.45s`, median `16.50s`
- **Measured end-to-end eval latency (all 30 questions):** mean `17.75s`, median `15.65s`
- **Pipeline-only note:** Recorded `latency_seconds` **includes the 4 sequential LLM-judge calls** (`_judge`) in addition to the RAG pipeline run; standalone pipeline-only latency was not timed separately in this CSV.
- **Provider usage counts (questions using each provider):**
  - `groq`: `30/30` questions
  - `nvidia`: `30/30` questions

## 3 Lowest-Scoring In-Scope Questions

| ID | Domain | Question | Mean Score | Lowest Metric(s) & Scores |
|---:|---|---|---:|---|
| 16 | `health` | By how many years did global life expectancy at birth increase between 2000 and 2019? | 0.188 | context_recall=0.00 (F=0.35, R=0.20, P=0.20, C=0.00) |
| 25 | `ai_research` | What does CRAG stand for in the RAG survey, and how is it categorized in the paper's method comparison table? | 0.350 | answer_relevancy=0.15, context_recall=0.15 (F=0.90, R=0.15, P=0.20, C=0.15) |
| 11 | `economics` | What was global growth in the fourth quarter of 2025, on an annualized basis, per the April 2026 WEO? | 0.725 | context_precision=0.40 (F=0.80, R=1.00, P=0.40, C=0.70) |

## Method and Caveats

Evaluation ran on **2026-12-16** over the **30-question** `eval/golden_set.py` benchmark (5 questions per KB domain plus 5 out-of-scope questions) using `eval/custom_ragas.py` with `sleep=3.0s` (questions 1–3 dry-run at `sleep=2.0s`, resumed for 4–30) and the semantic cache bypassed (`build_graph()` directly). Because `ragas` conflicted with LangChain 1.x, these are **custom RAGAS-style LLM-judge metrics** scored by the pipeline's own `SIMPLE` lane (**NVIDIA NIM `qwen/qwen4-35b-a3b`** for routing/HyDE/grading/guardrails/judging, and **Groq `qwen/qwen3.8-27b`** on `COMPLEX` for answer generation/web synthesis), which introduces self-judging bias. A 30-question golden set is small (25 in-scope questions) and intended as a regression signal rather than a statistical benchmark; the 5 out-of-scope rows remain preserved in `eval/results/ragas_results.csv` for routing verification but are excluded from the headline metric means.
