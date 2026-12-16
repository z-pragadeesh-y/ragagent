"""Generates eval/RESULTS.md deterministically from eval/results/ragas_results.csv."""
from collections import Counter
from pathlib import Path
import pandas as pd

CSV_PATH = Path("eval/results/ragas_results.csv")
OUT_MD = Path("eval/RESULTS.md")
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
DOMAINS = ["ai_policy", "ai_research", "climate", "economics", "health", "out_of_scope"]


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    for col in METRICS + ["latency_seconds", "retry_count"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    in_scope = df[df["domain"] != "out_of_scope"]
    oos = df[df["domain"] == "out_of_scope"]

    rag_routed = int(in_scope["route_category"].isin(["simple", "decompose"]).sum())
    oos_routed = int((oos["route_category"] == "out_of_scope").sum())
    error_count = int(df["error"].fillna("").astype(str).str.strip().ne("").sum())

    # Provider usage counts across questions
    provider_counts: Counter[str] = Counter()
    for val in df["providers_used"].fillna(""):
        for p in [x.strip() for x in str(val).split(",") if x.strip()]:
            provider_counts[p] += 1

    mean_lat = df["latency_seconds"].mean()
    median_lat = df["latency_seconds"].median()

    # Lowest 3 questions by mean across the 4 metrics (tie-broken by min metric, then id)
    scored = df.copy()
    scored["mean_score"] = scored[METRICS].mean(axis=1)
    scored["min_score"] = scored[METRICS].min(axis=1)
    lowest3 = scored.sort_values(["mean_score", "min_score", "id"], ascending=[True, True, True]).head(3)

    lines: list[str] = []
    lines.append("# Evaluation Results (`eval/golden_set.py` — 30 Questions)\n")
    lines.append(
        f"- **Run Date:** `2026-12-16` | **Dataset:** `eval/golden_set.py` (`{len(df)}` questions: "
        f"`{len(in_scope)}` in-scope across 5 domains, `{len(oos)}` out-of-scope)\n"
    )
    lines.append(
        f"- **Semantic Cache:** Bypassed (`RAGAGENT_DISABLE_CACHE=1`, direct `build_graph()`) | "
        f"**Errors:** `{error_count}` | **CRAG Retries Triggered:** `{int((df['retry_count'] > 0).sum())}`\n"
    )

    lines.append("\n## Overall & In-Scope Metric Means\n")
    lines.append("| Scope | Count | Faithfulness | Answer Relevancy | Context Precision | Context Recall |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.append(
        f"| All Questions | {len(df)} | {df['faithfulness'].mean():.3f} | "
        f"{df['answer_relevancy'].mean():.3f} | {df['context_precision'].mean():.3f} | "
        f"{df['context_recall'].mean():.3f} |"
    )
    lines.append(
        f"| In-Scope Only (5 KB domains) | {len(in_scope)} | {in_scope['faithfulness'].mean():.3f} | "
        f"{in_scope['answer_relevancy'].mean():.3f} | {in_scope['context_precision'].mean():.3f} | "
        f"{in_scope['context_recall'].mean():.3f} |"
    )

    lines.append("\n## Per-Domain Means\n")
    lines.append("| Domain | Count | Faithfulness | Answer Relevancy | Context Precision | Context Recall |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for dom in DOMAINS:
        sub = df[df["domain"] == dom]
        lines.append(
            f"| `{dom}` | {len(sub)} | {sub['faithfulness'].mean():.3f} | "
            f"{sub['answer_relevancy'].mean():.3f} | {sub['context_precision'].mean():.3f} | "
            f"{sub['context_recall'].mean():.3f} |"
        )

    lines.append("\n## Routing Accuracy\n")
    lines.append(f"- **In-scope → RAG path (`simple` / `decompose`):** `{rag_routed}/{len(in_scope)}` ({rag_routed / len(in_scope) * 100:.1f}%)\n")
    lines.append(f"- **Out-of-scope → web search / refusal (`out_of_scope`):** `{oos_routed}/{len(oos)}` ({oos_routed / len(oos) * 100:.1f}%)\n")

    lines.append("\n## Latency & Provider Usage\n")
    lines.append(f"- **Mean latency (pipeline + 4 judge calls):** `{mean_lat:.2f}s`\n")
    lines.append(f"- **Median latency (pipeline + 4 judge calls):** `{median_lat:.2f}s`\n")
    lines.append("- **Provider usage counts (questions using each provider):**\n")
    for prov, cnt in sorted(provider_counts.items()):
        lines.append(f"  - `{prov}`: `{cnt}/{len(df)}` questions\n")

    lines.append("\n## 3 Lowest-Scoring Questions\n")
    lines.append("| ID | Domain | Question | Mean Score | Lowest Metric(s) & Scores |")
    lines.append("|---:|---|---|---:|---|")
    for _, r in lowest3.iterrows():
        min_val = min(r[m] for m in METRICS)
        failed = ", ".join(f"{m}={r[m]:.2f}" for m in METRICS if r[m] == min_val)
        all_scores = f"F={r['faithfulness']:.2f}, R={r['answer_relevancy']:.2f}, P={r['context_precision']:.2f}, C={r['context_recall']:.2f}"
        lines.append(
            f"| {int(r['id'])} | `{r['domain']}` | {r['question']} | {r['mean_score']:.3f} | {failed} ({all_scores}) |"
        )

    lines.append("\n## Method and Caveats\n")
    lines.append(
        "Evaluation ran on **2026-12-16** over the **30-question** `eval/golden_set.py` benchmark "
        "(5 questions per KB domain plus 5 out-of-scope questions) using `eval/custom_ragas.py` "
        "with `sleep=3.0s` (questions 1–3 dry-run at `sleep=2.0s`, resumed for 4–30) and the semantic "
        "cache bypassed (`build_graph()` directly). Because `ragas` conflicted with LangChain 1.x, "
        "these are **custom RAGAS-style LLM-judge metrics** scored by the pipeline's own `SIMPLE` "
        "lane (**NVIDIA NIM `qwen/qwen4-35b-a3b`** for routing/HyDE/grading/guardrails/judging, and "
        "**Groq `qwen/qwen3.8-27b`** on `COMPLEX` for answer generation/web synthesis), which introduces "
        "self-judging bias. A 30-question golden set is small and intended as a smoke/regression signal "
        "rather than a statistical benchmark; additionally, `out_of_scope` ground truths in `golden_set.py` "
        "still expect a fixed refusal even though `web_search_node` now answers them via Tavily web "
        "search, pulling down out-of-scope `answer_relevancy` and `context_recall` (see the separate "
        "*In-Scope Only* row above alongside *All Questions*).\n"
    )

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({OUT_MD.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
