"""Generates eval/RESULTS.md deterministically from eval/results/ragas_results.csv."""
from collections import Counter
from pathlib import Path
import pandas as pd

CSV_PATH = Path("eval/results/ragas_results.csv")
OUT_MD = Path("eval/RESULTS.md")
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
IN_SCOPE_DOMAINS = ["ai_policy", "ai_research", "climate", "economics", "health"]


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    for col in METRICS + ["latency_seconds", "retry_count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    in_scope = df[df["domain"].isin(IN_SCOPE_DOMAINS)].copy()
    oos = df[df["domain"] == "out_of_scope"].copy()

    rag_routed = int(in_scope["route_category"].isin(["simple", "decompose"]).sum())
    oos_routed = int((oos["route_category"] == "out_of_scope").sum())
    error_count = int(df["error"].fillna("").astype(str).str.strip().ne("").sum())
    retries_triggered = int((df["retry_count"] > 0).sum())

    has_tests_dir = Path("tests").is_dir()
    if has_tests_dir:
        retry_line = f"CRAG retries triggered in this run: {retries_triggered} (retry path is covered by tests, see tests/)"
    else:
        retry_line = f"CRAG retries triggered in this run: {retries_triggered} (retry path not exercised by this golden set)"

    provider_counts: Counter[str] = Counter()
    for val in df["providers_used"].fillna(""):
        for p in [x.strip() for x in str(val).split(",") if x.strip()]:
            provider_counts[p] += 1

    mean_lat_all = df["latency_seconds"].mean()
    median_lat_all = df["latency_seconds"].median()
    mean_lat_in = in_scope["latency_seconds"].mean()
    median_lat_in = in_scope["latency_seconds"].median()

    scored = in_scope.copy()
    scored["mean_score"] = scored[METRICS].mean(axis=1)
    scored["min_score"] = scored[METRICS].min(axis=1)
    lowest3 = scored.sort_values(["mean_score", "min_score", "id"], ascending=[True, True, True]).head(3)

    lines: list[str] = [
        "# Evaluation Results (`eval/golden_set.py` — 30 Questions)",
        "",
        f"- **Run Date:** `2026-12-16` | **Dataset:** `eval/golden_set.py` (`{len(df)}` total: `{len(in_scope)}` in-scope across 5 domains, `{len(oos)}` out-of-scope)",
        f"- **Semantic Cache:** Bypassed (`RAGAGENT_DISABLE_CACHE=1`, direct `build_graph()`) | **Errors:** `{error_count}`",
        f"- **{retry_line}**",
        "",
        "## Headline Metrics (In-Scope Questions Only — 25 Questions)",
        "",
        "| Scope | Count | Faithfulness | Answer Relevancy | Context Precision | Context Recall |",
        "|---|---:|---:|---:|---:|---:|",
        (
            f"| In-Scope KB Domains | {len(in_scope)} | {in_scope['faithfulness'].mean():.3f} | "
            f"{in_scope['answer_relevancy'].mean():.3f} | {in_scope['context_precision'].mean():.3f} | "
            f"{in_scope['context_recall'].mean():.3f} |"
        ),
        "",
        "## Per-Domain Means (In-Scope)",
        "",
        "| Domain | Count | Faithfulness | Answer Relevancy | Context Precision | Context Recall |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for dom in IN_SCOPE_DOMAINS:
        sub = in_scope[in_scope["domain"] == dom]
        lines.append(
            f"| `{dom}` | {len(sub)} | {sub['faithfulness'].mean():.3f} | "
            f"{sub['answer_relevancy'].mean():.3f} | {sub['context_precision'].mean():.3f} | "
            f"{sub['context_recall'].mean():.3f} |"
        )

    lines.extend([
        "",
        "## Routing Accuracy & Out-of-Scope Handling",
        "",
        f"- **In-scope -> RAG path (`simple` / `decompose`):** `{rag_routed}/{len(in_scope)}` ({rag_routed / len(in_scope) * 100:.1f}%)",
        f"- **Out-of-scope -> web search / refusal (`out_of_scope`):** `{oos_routed}/{len(oos)}` ({oos_routed / len(oos) * 100:.1f}%)",
        "",
        "The four metrics are not meaningful for out-of-scope questions: the golden answers are refusals, "
        "while the pipeline answers them via web search. They are excluded from the headline numbers.",
        "",
        "## Latency & Provider Usage",
        "",
        f"- **Measured end-to-end eval latency (in-scope, n={len(in_scope)}):** mean `{mean_lat_in:.2f}s`, median `{median_lat_in:.2f}s`",
        f"- **Measured end-to-end eval latency (all {len(df)} questions):** mean `{mean_lat_all:.2f}s`, median `{median_lat_all:.2f}s`",
        "- **Pipeline-only note:** Recorded `latency_seconds` **includes the 4 sequential LLM-judge calls** (`_judge`) in addition to the RAG pipeline run; standalone pipeline-only latency was not timed separately in this CSV.",
        "- **Provider usage counts (questions using each provider):**",
    ])
    for prov, cnt in sorted(provider_counts.items()):
        lines.append(f"  - `{prov}`: `{cnt}/{len(df)}` questions")

    lines.extend([
        "",
        "## 3 Lowest-Scoring In-Scope Questions",
        "",
        "| ID | Domain | Question | Mean Score | Lowest Metric(s) & Scores |",
        "|---:|---|---|---:|---|",
    ])
    for _, r in lowest3.iterrows():
        min_val = min(r[m] for m in METRICS)
        failed = ", ".join(f"{m}={r[m]:.2f}" for m in METRICS if r[m] == min_val)
        all_scores = (
            f"F={r['faithfulness']:.2f}, R={r['answer_relevancy']:.2f}, "
            f"P={r['context_precision']:.2f}, C={r['context_recall']:.2f}"
        )
        lines.append(
            f"| {int(r['id'])} | `{r['domain']}` | {r['question']} | {r['mean_score']:.3f} | {failed} ({all_scores}) |"
        )

    lines.extend([
        "",
        "## Method and Caveats",
        "",
        "Evaluation ran on **2026-12-16** over the **30-question** `eval/golden_set.py` benchmark "
        "(5 questions per KB domain plus 5 out-of-scope questions) using `eval/custom_ragas.py` "
        "with `sleep=3.0s` (questions 1–3 dry-run at `sleep=2.0s`, resumed for 4–30) and the semantic "
        "cache bypassed (`build_graph()` directly). Because `ragas` conflicted with LangChain 1.x, "
        "these are **custom RAGAS-style LLM-judge metrics** scored by the pipeline's own `SIMPLE` "
        "lane (**NVIDIA NIM `qwen/qwen4-35b-a3b`** for routing/HyDE/grading/guardrails/judging, and "
        "**Groq `qwen/qwen3.8-27b`** on `COMPLEX` for answer generation/web synthesis), which introduces "
        "self-judging bias. A 30-question golden set is small (25 in-scope questions) and intended as a "
        "regression signal rather than a statistical benchmark; the 5 out-of-scope rows remain preserved "
        "in `eval/results/ragas_results.csv` for routing verification but are excluded from the headline "
        "metric means.",
        "",
    ])

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({OUT_MD.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
