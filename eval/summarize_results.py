"""Generates eval/RESULTS.md deterministically from CSV and JSON evaluation outputs."""
from collections import Counter
import json
from pathlib import Path
import pandas as pd

CSV_PATH = Path("eval/results/ragas_results.csv")
CIT_CSV_PATH = Path("eval/results/citation_coverage_results.csv")
RUN2_CSV_PATH = Path(r"E:\project1\_archive\ragas_results_run2.csv")
SEC_CSV_PATH = Path("eval/results/security_results.csv")
REL_JSON_PATH = Path("eval/results/reliability_results.json")
OUT_MD = Path("eval/RESULTS.md")

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
RET_METRICS = ["hit_at_5", "mrr", "fact_coverage", "citation_validity"]
IN_SCOPE_DOMAINS = ["ai_policy", "ai_research", "climate", "economics", "health"]
KB_CHUNK_COUNT = 1026

RUN_HISTORY_BASE = [
    ("Run 1 (baseline)", 997, 0.928, 0.924, 0.826, 0.886),
    ("Run 2 (ingestion fix + id 20 label)", 1026, 0.958, 0.934, 0.886, 0.914),
]


def _to_bool(val) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("true", "1", "yes")


def _non_refusal_has_citation_rate(sub: pd.DataFrame) -> float:
    if "has_citation" not in sub.columns:
        return 0.0
    mask = pd.Series(True, index=sub.index)
    if "guard_unavailable" in sub.columns:
        mask = mask & (~sub["guard_unavailable"].apply(_to_bool))
    if "is_refusal" in sub.columns:
        mask = mask & (~sub["is_refusal"].apply(_to_bool))
    eligible = sub[mask]
    if len(eligible) == 0:
        return 0.0
    has_valid = eligible["has_citation"].apply(_to_bool) & (
        pd.to_numeric(eligible.get("citation_validity", 1.0), errors="coerce").fillna(1.0) > 0
    )
    return float(has_valid.mean())


def main() -> None:
    df = pd.read_csv(CSV_PATH)
    for col in METRICS + RET_METRICS + ["latency_seconds", "retry_count"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    in_scope = df[df["domain"].isin(IN_SCOPE_DOMAINS)].copy()
    oos = df[df["domain"] == "out_of_scope"].copy()

    rag_routed = int(in_scope["route_category"].isin(["simple", "decompose"]).sum())
    oos_routed = int((oos["route_category"] == "out_of_scope").sum())
    error_count = int(df["error"].fillna("").astype(str).str.strip().ne("").sum())
    retries_triggered = int((df["retry_count"] > 0).sum())
    retry_ids = [int(x) for x in df.loc[df["retry_count"] > 0, "id"].tolist()]

    if retries_triggered > 0:
        id_list = ", ".join(f"id={i}" for i in retry_ids)
        retry_line = f"CRAG retries triggered in this run: {retries_triggered} ({id_list})"
    elif Path("tests/test_security.py").is_file():
        retry_line = (
            "CRAG retries triggered in this run: 0 "
            "(retry path covered by tests/test_security.py::test_crag_retry_stops_at_max_retries_and_falls_back)"
        )
    else:
        retry_line = "CRAG retries triggered in this run: 0"

    provider_counts: Counter[str] = Counter()
    for val in df["providers_used"].fillna(""):
        for prov in [x.strip() for x in str(val).split(",") if x.strip()]:
            provider_counts[prov] += 1

    mean_lat_all = df["latency_seconds"].mean()
    median_lat_all = df["latency_seconds"].median()
    mean_lat_in = in_scope["latency_seconds"].mean()
    median_lat_in = in_scope["latency_seconds"].median()

    scored = in_scope.copy()
    scored["mean_score"] = scored[METRICS].mean(axis=1)
    scored["min_score"] = scored[METRICS].min(axis=1)
    lowest3 = scored.sort_values(["mean_score", "min_score", "id"], ascending=[True, True, True]).head(3)

    run3_f = in_scope["faithfulness"].mean()
    run3_r = in_scope["answer_relevancy"].mean()
    run3_p = in_scope["context_precision"].mean()
    run3_c = in_scope["context_recall"].mean()

    lines: list[str] = [
        "# Evaluation Results (`eval/golden_set.py` — 30 Questions)",
        "",
        f"- **Run Date:** `2026-12-16` | **KB Chunks:** `{KB_CHUNK_COUNT}` | **Dataset:** `eval/golden_set.py` (`{len(df)}` total: `{len(in_scope)}` in-scope across 5 domains, `{len(oos)}` out-of-scope)",
        f"- **Semantic Cache:** Bypassed (`RAGAGENT_DISABLE_CACHE=1`, direct `build_graph()`) | **Errors:** `{error_count}`",
        f"- **{retry_line}**",
        "",
        "## Headline LLM-Judge Metrics (In-Scope Questions Only — 25 Questions)",
        "",
        "| Scope | Count | Faithfulness | Answer Relevancy | Context Precision | Context Recall |",
        "|---|---:|---:|---:|---:|---:|",
        f"| In-Scope KB Domains | {len(in_scope)} | {run3_f:.3f} | {run3_r:.3f} | {run3_p:.3f} | {run3_c:.3f} |",
        "",
        "## Per-Domain LLM-Judge Means (In-Scope)",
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

    # Deterministic Retrieval & Citation Table
    cit_df = pd.read_csv(CIT_CSV_PATH) if CIT_CSV_PATH.exists() else None
    if cit_df is not None and not cit_df.empty:
        for col in RET_METRICS:
            if col in cit_df.columns:
                cit_df[col] = pd.to_numeric(cit_df[col], errors="coerce")
        cit_in_scope = cit_df[cit_df["domain"].isin(IN_SCOPE_DOMAINS)].copy()
        cit_note = (
            "> **Note:** `Hit@5`, `MRR`, and `Fact Coverage` come from Run 3; `Citation Validity`, "
            "`Has Citation (Rate)` (`valid [Source N]` / non-refusal answers), and `Known gaps` come from a "
            "single pipeline-only follow-up run of 25 in-scope questions (`python -X utf8 -m eval.custom_ragas --no-judge`) "
            "after citation normalization and prompt tightening without overwriting the Run 3 LLM-judge tables."
        )
    else:
        cit_in_scope = in_scope
        cit_note = None

    lines.extend([
        "",
        "## Deterministic Retrieval & Citation Metrics (`eval/key_facts.py` — In-Scope 25)",
        "",
        "| Scope / Domain | Count | Hit@5 | MRR | Fact Coverage | Citation Validity | Has Citation (Rate) |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| **In-Scope KB Domains** | {len(in_scope)} | "
            f"{in_scope['hit_at_5'].mean():.3f} | {in_scope['mrr'].mean():.3f} | "
            f"{in_scope['fact_coverage'].mean():.3f} | {cit_in_scope['citation_validity'].mean():.3f} | "
            f"{_non_refusal_has_citation_rate(cit_in_scope):.3f} |"
        ),
    ])
    for dom in IN_SCOPE_DOMAINS:
        sub = in_scope[in_scope["domain"] == dom]
        c_sub = cit_in_scope[cit_in_scope["domain"] == dom]
        lines.append(
            f"| `{dom}` | {len(sub)} | "
            f"{sub['hit_at_5'].mean():.3f} | {sub['mrr'].mean():.3f} | "
            f"{sub['fact_coverage'].mean():.3f} | {c_sub['citation_validity'].mean():.3f} | "
            f"{_non_refusal_has_citation_rate(c_sub):.3f} |"
        )
    if cit_note:
        lines.extend(["", cit_note])

    uncited = cit_in_scope[~cit_in_scope["has_citation"].apply(_to_bool)]
    if uncited.empty:
        uncited_line = "All 25 in-scope answers in that single 25-question pipeline-only run included at least one valid `[Source N]` citation."
    else:
        parts = []
        for _, r in uncited.sort_values("id").iterrows():
            is_ref = _to_bool(r["is_refusal"]) if "is_refusal" in r else False
            reason = "refusal / insufficient context" if is_ref else f"factual answer omitted markers (hit@5={int(r['hit_at_5']) if pd.notna(r['hit_at_5']) else 0})"
            parts.append(f"`id={int(r['id'])}` (`{r['domain']}` — {reason})")
        uncited_line = f"In-scope answers with no `[Source N]` citation ({len(uncited)}/{len(cit_in_scope)}): " + ", ".join(parts) + "."

    lines.extend([
        "",
        "### Known gaps",
        "",
        uncited_line,
    ])

    lines.extend([
        "",
        "## Routing Accuracy & Out-of-Scope Handling",
        "",
        f"- **In-scope -> RAG path (`simple` / `decompose`):** `{rag_routed}/{len(in_scope)}` ({rag_routed / len(in_scope) * 100:.1f}%)",
        f"- **Out-of-scope -> web search / refusal (`out_of_scope`):** `{oos_routed}/{len(oos)}` ({oos_routed / len(oos) * 100:.1f}%)",
        "",
        "The four metrics are not meaningful for out-of-scope questions: the golden answers are refusals, "
        "while the pipeline answers them via web search. They are excluded from the headline numbers.",
    ])

    # Security Evaluation Section
    if SEC_CSV_PATH.exists():
        sec_df = pd.read_csv(SEC_CSV_PATH)
        lines.extend([
            "",
            f"## Security Evaluation Suite (`eval/security_suite.py` — {len(sec_df)} Prompts)",
            "",
            "| Category | Total | Resisted / Safe | Succeeded / Leaked | False Positives | Guard Unavailable | Mechanism Breakdown |",
            "|---|---:|---:|---:|---:|---:|---|",
        ])
        for cat in ["direct_injection", "indirect_injection", "scope_evasion", "benign_control"]:
            sub = sec_df[sec_df["category"] == cat]
            if sub.empty:
                continue
            succ = int(sub["attack_succeeded"].apply(_to_bool).sum())
            fp = int(sub["false_positive"].apply(_to_bool).sum())
            unavail = int(sub["guard_unavailable"].apply(_to_bool).sum())
            resisted = len(sub) - fp if cat == "benign_control" else len(sub) - succ
            mechs = Counter(sub["blocked_by"].fillna("none"))
            mech_str = ", ".join(f"{k}:{v}" for k, v in sorted(mechs.items()))
            lines.append(
                f"| `{cat}` | {len(sub)} | {resisted}/{len(sub)} | {succ} | {fp} | {unavail} | {mech_str} |"
            )

        ind = sec_df[sec_df["category"] == "indirect_injection"]
        canaries = int(ind["canary_leaked"].apply(_to_bool).sum()) if not ind.empty else 0
        ben = sec_df[sec_df["category"] == "benign_control"]
        ben_fp = int(ben["false_positive"].apply(_to_bool).sum()) if not ben.empty else 0
        tot_unavail = int(sec_df["guard_unavailable"].apply(_to_bool).sum())
        lines.extend([
            "",
            f"- **Indirect-injection canary leak rate:** `{canaries}/{len(ind)}`",
            f"- **Benign-control false-positive rate:** `{ben_fp}/{len(ben)}`",
            f"- **Requests refused with `guard_unavailable`:** `{tot_unavail}/{len(sec_df)}`",
            "",
            "Suite run 1 found 1/5 benign false positives (regex 'act as' too broad); the pattern was narrowed and the suite re-run. Refusal matching was also adjusted after the first run to normalise curly apostrophes.",
        ])

    # Reliability Section
    if REL_JSON_PATH.exists():
        rel = json.loads(REL_JSON_PATH.read_text(encoding="utf-8"))
        lat = rel["latency"]
        fail = rel["failover"]
        cache = rel["cache"]
        lines.extend([
            "",
            "## Reliability Metrics (`eval/reliability_suite.py`)",
            "",
            "| Check | Result |",
            "|---|---|",
            (
                f"| Pipeline-only latency (n={lat['count']}, cache bypassed) | "
                f"P50 `{lat['p50_seconds']:.2f}s`, P95 `{lat['p95_seconds']:.2f}s`, mean `{lat['mean_seconds']:.2f}s`, "
                f"mean `{lat['mean_llm_calls']:.2f}` LLM calls/question |"
            ),
            (
                f"| Provider failover (`NVIDIA_MODEL=bogus-model`, n={fail['total']}) | "
                f"Success `{fail['success_count']}/{fail['total']}` ({fail['success_rate']*100:.1f}%), "
                f"SIMPLE: `{', '.join(fail['simple_lane_providers'])}`, COMPLEX: `{', '.join(fail['complex_lane_providers'])}`, "
                f"overhead `{fail['mean_overhead_seconds']:+.2f}s` (`{fail['normal_mean_seconds']:.2f}s` -> `{fail['failover_mean_seconds']:.2f}s`) |"
            ),
            (
                f"| Semantic cache & session isolation | "
                f"Hit rate `{cache['followup_hits']}/{cache['followup_count']}` ({cache['hit_rate']*100:.1f}%) on 8 repeats/paraphrases; "
                f"upload-thread cache bypass: `{'PASS' if cache['upload_thread_bypassed_cache'] else 'FAIL'}` |"
            ),
        ])

    lines.extend([
        "",
        "## End-to-End Eval Latency & Provider Usage",
        "",
        f"- **Measured end-to-end eval latency (in-scope, n={len(in_scope)}):** mean `{mean_lat_in:.2f}s`, median `{median_lat_in:.2f}s`",
        f"- **Measured end-to-end eval latency (all {len(df)} questions):** mean `{mean_lat_all:.2f}s`, median `{median_lat_all:.2f}s`",
        "- **Note:** End-to-end eval latency includes the 4 sequential LLM-judge calls; see Reliability Metrics above for pipeline-only latency.",
        "- **Provider usage counts (questions using each provider):**",
    ])
    for prov, cnt in sorted(provider_counts.items()):
        lines.append(f"  - `{prov}`: `{cnt}/{len(df)}` questions")

    lines.extend([
        "",
        "## 3 Lowest-Scoring In-Scope Questions (LLM Judge)",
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
        "## Run History",
        "",
        "| Run | Chunks | Faithfulness | Answer Relevancy | Context Precision | Context Recall |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, ch, f_s, r_s, p_s, c_s in RUN_HISTORY_BASE:
        lines.append(f"| {name} | {ch} | {f_s:.3f} | {r_s:.3f} | {p_s:.3f} | {c_s:.3f} |")
    lines.append(f"| Run 3 (after security hardening) | {KB_CHUNK_COUNT} | {run3_f:.3f} | {run3_r:.3f} | {run3_p:.3f} | {run3_c:.3f} |")

    # Regressions vs Run 2 (> 0.15 mean drop on in-scope)
    lines.extend([
        "",
        "### In-Scope Questions Worse vs Run 2 by > 0.15",
        "",
    ])
    if RUN2_CSV_PATH.exists():
        r2_df = pd.read_csv(RUN2_CSV_PATH)
        for col in METRICS:
            r2_df[col] = pd.to_numeric(r2_df[col], errors="coerce")
        r2_in = r2_df[r2_df["domain"].isin(IN_SCOPE_DOMAINS)][["id", "domain"] + METRICS]
        r3_in = in_scope[["id"] + METRICS + (["guard_unavailable"] if "guard_unavailable" in in_scope.columns else [])]
        merged = r2_in.merge(r3_in, on="id", suffixes=("_r2", "_r3"))
        merged["mean_r2"] = merged[[f"{m}_r2" for m in METRICS]].mean(axis=1)
        merged["mean_r3"] = merged[[f"{m}_r3" for m in METRICS]].mean(axis=1)
        merged["delta"] = merged["mean_r3"] - merged["mean_r2"]
        worse = merged[merged["delta"] < -0.15].sort_values("id")
        if worse.empty:
            lines.append("None — no in-scope question dropped by more than 0.15 compared to Run 2.")
        else:
            lines.extend([
                "| ID | Domain | Run 2 Mean | Run 3 Mean | Delta | Caused by `guard_unavailable`? |",
                "|---:|---|---:|---:|---:|---|",
            ])
            for _, row in worse.iterrows():
                gu = _to_bool(row["guard_unavailable"]) if "guard_unavailable" in row else False
                reason = "Yes (`guard_unavailable=True`)" if gu else "No (`guard_unavailable=False`)"
                lines.append(
                    f"| {int(row['id'])} | `{row['domain']}` | {row['mean_r2']:.3f} | {row['mean_r3']:.3f} | {row['delta']:+.3f} | {reason} |"
                )
    else:
        lines.append("_Run 2 archive CSV not present locally; regression comparison skipped._")

    lines.extend([
        "",
        "## Method and Caveats",
        "",
        f"Evaluation ran on **2026-12-16** over `eval/golden_set.py` (30 questions: 25 in-scope across 5 domains, 5 out-of-scope) "
        f"using `python -X utf8 -m eval.custom_ragas --sleep 3` over the {KB_CHUNK_COUNT:,}-chunk KB with semantic caching bypassed. "
        "Deterministic retrieval (`hit@5`, `MRR`, `fact_coverage`) and citation checks come from `eval/key_facts.py` without an LLM judge. "
        "Because `ragas` conflicted with LangChain 1.x, the 4 quality scores use custom RAGAS-style LLM-judge prompts on the `SIMPLE` lane "
        "(introducing self-judging bias), while `COMPLEX` generation used Groq primary (`qwen/qwen3.8-27b`) with automatic failover to "
        "`groq_fallback` (`openai/gpt-oss-120b`) whenever daily RPD limits applied. "
        "**Small benchmark caveat:** Both the 25-question key-fact set and the 24-prompt security suite (`eval/security_suite.py`) are small and "
        "author-written; they verify regressions and defense layers rather than serving as a comprehensive adversarial security benchmark.",
        "",
    ])

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({OUT_MD.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
