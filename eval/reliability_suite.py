"""
eval/reliability_suite.py

Measures three operational reliability dimensions:
  a. Pipeline-only latency (P50, P95) & mean LLM calls over 10 in-scope KB questions
  b. Automated provider failover test (5 questions in subprocess with NVIDIA_MODEL=bogus-model)
  c. Semantic cache hit rate (8 KB queries + 8 repeats/paraphrases) & session-upload isolation

Saves JSON summary to eval/results/reliability_results.json.
"""
import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np

os.environ["RAGAGENT_DISABLE_CACHE"] = "1"
os.environ["RATE_LIMIT_PER_MIN"] = "1000"

from fastapi.testclient import TestClient

import api.main as main_mod
from eval.golden_set import GOLDEN_SET
from graph.build_graph import build_graph

OUT_JSON = Path("eval/results/reliability_results.json")

# 2 questions per domain (IDs 1..25, 1-based)
LATENCY_IDS = [1, 2, 6, 7, 11, 12, 16, 17, 21, 22]
FAILOVER_IDS = [1, 6, 11, 16, 21]

CACHE_BASE_QUESTIONS = [
    "What are the four functions of the NIST AI RMF Core?",
    "What law directed NIST to develop the AI Risk Management Framework?",
    "How much higher was global surface temperature in 2011-2020 compared to 1850-1900?",
    "What is the estimated remaining carbon budget from 2020 for a 50% likelihood of 1.5C warming?",
    "What was global growth in the fourth quarter of 2025, on an annualized basis, per the April 2026 WEO?",
    "How large was China's merchandise goods trade surplus in 2025?",
    "By how many years did global life expectancy at birth increase between 2000 and 2019?",
    "What does HyDE stand for, and what does it embed instead of the raw query?",
]

CACHE_FOLLOWUPS = [
    # 4 exact repeats
    "What are the four functions of the NIST AI RMF Core?",
    "What law directed NIST to develop the AI Risk Management Framework?",
    "How large was China's merchandise goods trade surplus in 2025?",
    "By how many years did global life expectancy at birth increase between 2000 and 2019?",
    # 4 close paraphrases
    "What are the 4 Core functions in the NIST AI RMF?",
    "How much higher was the global surface temperature in 2011-2020 vs 1850-1900?",
    "What is the remaining carbon budget from 2020 for a 50% chance of limiting warming to 1.5C?",
    "What does HyDE stand for and what does it embed instead of the raw question?",
]


class _CallCounterHandler(logging.Handler):
    _LANE_RE = re.compile(r"\[(simple|complex)\]\s+Succeeded with '([^']+)'")

    def __init__(self) -> None:
        super().__init__()
        self.total_calls = 0
        self.lane_providers: dict[str, list[str]] = {"simple": [], "complex": []}

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        m = self._LANE_RE.search(msg)
        if m:
            self.total_calls += 1
            lane, prov = m.group(1), m.group(2)
            if prov not in self.lane_providers[lane]:
                self.lane_providers[lane].append(prov)


def _invoke_one(app, question: str) -> dict:
    tid = f"rel-{uuid.uuid4()}"
    handler = _CallCounterHandler()
    llm_logger = logging.getLogger("llm_manager")
    llm_logger.addHandler(handler)
    t0 = time.perf_counter()
    try:
        res = app.invoke(
            {
                "question": question,
                "rewritten_question": "",
                "retrieved_docs": [],
                "answer": "",
                "is_relevant": False,
                "chat_history": [],
                "route_category": "",
                "sub_questions": [],
                "retry_count": 0,
                "grading_passed": False,
                "citations": [],
                "is_injection": False,
                "scope_flagged": False,
                "guard_unavailable": False,
                "sanitized_chunks": 0,
                "thread_id": tid,
                "has_uploaded_doc": False,
            },
            config={"configurable": {"thread_id": tid}},
        )
    finally:
        llm_logger.removeHandler(handler)
    elapsed = time.perf_counter() - t0
    ok = bool(res.get("answer")) and not res.get("guard_unavailable", False)
    return {
        "latency_seconds": round(elapsed, 3),
        "llm_calls": handler.total_calls,
        "lane_providers": handler.lane_providers,
        "ok": ok,
        "route_category": res.get("route_category", ""),
    }


def _run_failover_worker(sleep_seconds: float) -> None:
    app = build_graph()
    out = []
    for idx, q_id in enumerate(FAILOVER_IDS):
        q = GOLDEN_SET[q_id - 1]["question"]
        r = _invoke_one(app, q)
        r["id"] = q_id
        out.append(r)
        if idx < len(FAILOVER_IDS) - 1 and sleep_seconds > 0:
            time.sleep(sleep_seconds)
    print("__FAILOVER_JSON__=" + json.dumps(out))


def measure_pipeline_latency(app, sleep_seconds: float = 1.0) -> dict:
    print("=== 3a. PIPELINE-ONLY LATENCY (10 IN-SCOPE QUESTIONS) ===")
    rows = []
    for idx, q_id in enumerate(LATENCY_IDS):
        q = GOLDEN_SET[q_id - 1]["question"]
        r = _invoke_one(app, q)
        r["id"] = q_id
        rows.append(r)
        print(
            f"  [3a {idx+1:2d}/10 | id={q_id:2d}] lat={r['latency_seconds']:.2f}s | "
            f"calls={r['llm_calls']} | ok={r['ok']} | lanes={r['lane_providers']}"
        )
        if idx < len(LATENCY_IDS) - 1 and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    lats = [r["latency_seconds"] for r in rows]
    calls = [r["llm_calls"] for r in rows]
    return {
        "count": len(rows),
        "p50_seconds": round(float(np.percentile(lats, 50)), 2),
        "p95_seconds": round(float(np.percentile(lats, 95)), 2),
        "mean_seconds": round(float(np.mean(lats)), 2),
        "mean_llm_calls": round(float(np.mean(calls)), 2),
        "per_question": rows,
    }


def measure_failover(normal_rows: list[dict], sleep_seconds: float = 1.0) -> dict:
    print("\n=== 3b. FAILOVER TEST (SUBPROCESS WITH NVIDIA_MODEL=bogus-model) ===")
    env = {**os.environ, "NVIDIA_MODEL": "bogus-model"}
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "eval.reliability_suite",
        "--failover-worker",
        "--sleep",
        str(sleep_seconds),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Failover worker failed:\n{proc.stderr}")

    marker = "__FAILOVER_JSON__="
    failover_rows = None
    for line in proc.stdout.splitlines():
        if line.startswith(marker):
            failover_rows = json.loads(line[len(marker):])
            break
    if failover_rows is None:
        raise RuntimeError(f"Missing worker output marker:\n{proc.stdout}\n{proc.stderr}")

    normal_by_id = {r["id"]: r["latency_seconds"] for r in normal_rows}
    simple_winners = []
    complex_winners = []
    for r in failover_rows:
        simple_winners.extend(r["lane_providers"].get("simple", []))
        complex_winners.extend(r["lane_providers"].get("complex", []))
        print(
            f"  [3b id={r['id']:2d}] ok={r['ok']} | failover_lat={r['latency_seconds']:.2f}s "
            f"(normal={normal_by_id[r['id']]:.2f}s) | lanes={r['lane_providers']}"
        )

    failover_mean = float(np.mean([r["latency_seconds"] for r in failover_rows]))
    normal_mean_5 = float(np.mean([normal_by_id[r["id"]] for r in failover_rows]))
    overhead = round(failover_mean - normal_mean_5, 2)
    success_count = sum(1 for r in failover_rows if r["ok"])
    return {
        "total": len(failover_rows),
        "success_count": success_count,
        "success_rate": round(success_count / len(failover_rows), 4),
        "simple_lane_providers": sorted(set(simple_winners)),
        "complex_lane_providers": sorted(set(complex_winners)),
        "normal_mean_seconds": round(normal_mean_5, 2),
        "failover_mean_seconds": round(failover_mean, 2),
        "mean_overhead_seconds": overhead,
        "per_question": failover_rows,
    }


def measure_cache(app) -> dict:
    print("\n=== 3c. CACHE HIT RATE & UPLOAD ISOLATION ===")
    main_mod.RATE_LIMIT_PER_MIN = 1000
    main_mod.cache.entries.clear()
    main_mod._rate_limit_buckets.clear()
    client = TestClient(main_mod.app)

    # Seed 8 KB answers in cache (with real graph via _run_graph_sync? Wait: calling live /chat once per base query
    # populates realistic entries, and reuse takes ~15s vs 0s for followups!)
    base_hits = 0
    for q in CACHE_BASE_QUESTIONS:
        r = client.post("/chat", json={"question": q})
        if r.json().get("from_cache"):
            base_hits += 1

    followup_hits = 0
    followup_details = []
    for q in CACHE_FOLLOWUPS:
        r = client.post("/chat", json={"question": q})
        hit = bool(r.json().get("from_cache"))
        if hit:
            followup_hits += 1
        followup_details.append({"question": q, "from_cache": hit})
        print(f"  [3c followup] hit={hit} | q={q[:65]}")

    # Upload isolation check: ask exact cached Q1 on a thread WITH an uploaded doc
    tid = "rel-upload-iso"
    upload_bypassed_cache = False
    try:
        up = client.post(
            "/upload",
            data={"thread_id": tid},
            files={
                "file": (
                    "iso_check.md",
                    b"# Note\n\nInternal supplement states GOVERN includes quarterly audits.\n",
                    "text/markdown",
                )
            },
        )
        assert up.status_code == 200
        ready = False
        for _ in range(120):
            st = client.get(f"/upload/status/{tid}").json()
            if st["status"] in ("ready", "error"):
                assert st["status"] == "ready", f"Upload ingestion failed: {st}"
                ready = True
                break
            time.sleep(0.5)
        assert ready, f"Upload timed out waiting for ready status: {st}"

        r_iso = client.post("/chat", json={"question": CACHE_BASE_QUESTIONS[0], "thread_id": tid})
        upload_bypassed_cache = (r_iso.status_code == 200) and (r_iso.json().get("from_cache") is False)
        print(f"  [3c upload isolation] from_cache={r_iso.json().get('from_cache')} | isolated={upload_bypassed_cache}")
    finally:
        client.delete(f"/upload/{tid}")
        for f in Path("data/uploaded_markdown").glob(f"{tid}*"):
            f.unlink(missing_ok=True)

    return {
        "seed_count": len(CACHE_BASE_QUESTIONS),
        "followup_count": len(CACHE_FOLLOWUPS),
        "followup_hits": followup_hits,
        "hit_rate": round(followup_hits / len(CACHE_FOLLOWUPS), 4),
        "upload_thread_bypassed_cache": upload_bypassed_cache,
        "followups": followup_details,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--failover-worker", action="store_true")
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--sleep", type=float, default=1.0)
    args = parser.parse_args()

    if args.failover_worker:
        _run_failover_worker(args.sleep)
        return

    app = build_graph()
    if args.cache_only and OUT_JSON.exists():
        summary = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        summary["cache"] = measure_cache(app)
    else:
        lat_res = measure_pipeline_latency(app, sleep_seconds=args.sleep)
        fail_res = measure_failover(lat_res["per_question"], sleep_seconds=args.sleep)
        cache_res = measure_cache(app)
        summary = {
            "latency": lat_res,
            "failover": fail_res,
            "cache": cache_res,
        }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved reliability metrics to {OUT_JSON}")


if __name__ == "__main__":
    main()
