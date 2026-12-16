"""
eval/custom_ragas.py

Custom implementation of 4 core RAGAS-style metrics, scored via LLM-judge
prompts through this project's own llm_manager (task="grade" / SIMPLE lane),
paired with deterministic retrieval metrics (hit@5, MRR, fact_coverage) and
citation correctness checks from eval/key_facts.py.

Usage:
    python -X utf8 -m eval.custom_ragas [--limit N] [--resume] [--sleep SECONDS]
"""
import argparse
import csv
import json
import logging
import os
import re
import sys
import time
import uuid
from pathlib import Path

# Ensure semantic cache is never used during evaluation; eval invokes the graph
# directly via build_graph() rather than api/main.py's SemanticCache.
os.environ["RAGAGENT_DISABLE_CACHE"] = "1"

from langchain_core.prompts import ChatPromptTemplate
from llm.task_router import get_llm
from llm.errors import AllProvidersFailedError
from graph.build_graph import build_graph
from eval.golden_set import GOLDEN_SET
from eval.key_facts import compute_citation_metrics, compute_retrieval_metrics

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("custom_ragas")

RESULTS_CSV = Path("eval/results/ragas_results.csv")
NO_JUDGE_CSV = Path("eval/results/citation_coverage_results.csv")
CSV_COLUMNS = [
    "id",
    "domain",
    "question",
    "route_category",
    "retry_count",
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "hit_at_5",
    "mrr",
    "fact_coverage",
    "citation_validity",
    "has_citation",
    "guard_unavailable",
    "latency_seconds",
    "providers_used",
    "contexts",
    "error",
]

FAITHFULNESS_PROMPT = """Score how well the ANSWER is supported by the CONTEXT, from 0.0 to 1.0.
1.0 = every claim in the answer is directly supported by the context.
0.0 = the answer contains claims not found in the context at all (hallucination).
If the answer correctly says "I don't have enough information," score 1.0 (that is faithful, not a failure).
Judge ONLY based on the provided context below - do not use your own outside knowledge to second-guess it.

Context:
{context}

Answer:
{answer}

Respond with ONLY a JSON object: {{"score": 0.0, "reason": "brief reason"}}"""

RELEVANCY_PROMPT = """Score how well the ANSWER actually addresses the QUESTION, from 0.0 to 1.0.
A REFERENCE ANSWER is provided so you can check factual alignment - use it as the source of truth,
NOT your own background knowledge, which may be outdated or wrong.
1.0 = directly and substantively addresses the question, consistent with the reference answer's facts.
0.0 = off-topic, evasive, or contradicts the reference answer.
An honest "I don't have enough information" IS relevant if the context genuinely lacked the answer.

Question:
{question}

Reference answer (ground truth):
{ground_truth}

Answer to evaluate:
{answer}

Respond with ONLY a JSON object: {{"score": 0.0, "reason": "brief reason"}}"""

CONTEXT_PRECISION_PROMPT = """You are given a QUESTION and a list of retrieved PASSAGES.
Score what fraction of the passages are actually relevant/useful for answering the question, from 0.0 to 1.0.
1.0 = all passages are relevant. 0.0 = none are relevant.

Question:
{question}

Passages:
{context}

Respond with ONLY a JSON object: {{"score": 0.0, "reason": "brief reason"}}"""

CONTEXT_RECALL_PROMPT = """You are given a GROUND_TRUTH answer and the retrieved CONTEXT that was actually
provided to the system. Score whether the context contains enough information to fully support the
ground truth, from 0.0 to 1.0. 1.0 = context fully supports it. 0.0 = context is missing the key facts entirely.

Ground truth:
{ground_truth}

Context:
{context}

Respond with ONLY a JSON object: {{"score": 0.0, "reason": "brief reason"}}"""


class _ProviderCaptureHandler(logging.Handler):
    """Captures unique provider names logged by llm_manager during one item."""

    _PATTERN = re.compile(r"Succeeded with '([^']+)'")

    def __init__(self) -> None:
        super().__init__()
        self.providers: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        match = self._PATTERN.search(msg)
        if match:
            name = match.group(1)
            if name not in self.providers:
                self.providers.append(name)


def _judge(prompt_template: str, **kwargs) -> dict:
    """Runs one judge prompt, returns {'score': float, 'reason': str}. Fails safe to 0.0 on any error."""
    llm = get_llm(task="grade", temperature=0)
    prompt = ChatPromptTemplate.from_template(prompt_template)
    chain = prompt | llm

    try:
        response = chain.invoke(kwargs)
        raw = response.content.strip()
    except AllProvidersFailedError:
        return {"score": 0.0, "reason": "judge LLM unavailable (all providers failed)"}

    if raw.startswith("```"):
        raw = raw.strip("`").replace("json", "", 1).strip()

    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {"score": 0.0, "reason": f"could not parse judge output: {raw[:100]}"}

    try:
        parsed = json.loads(match.group(0))
        return {"score": float(parsed.get("score", 0.0)), "reason": parsed.get("reason", "")}
    except (json.JSONDecodeError, ValueError, TypeError):
        return {"score": 0.0, "reason": f"could not parse judge output: {raw[:100]}"}


def score_question(question: str, answer: str, contexts: list[str], ground_truth: str) -> dict:
    context_text = "\n\n---\n\n".join(contexts)

    faithfulness = _judge(FAITHFULNESS_PROMPT, context=context_text, answer=answer)
    relevancy = _judge(RELEVANCY_PROMPT, question=question, ground_truth=ground_truth, answer=answer)
    precision = _judge(CONTEXT_PRECISION_PROMPT, question=question, context=context_text)
    recall = _judge(CONTEXT_RECALL_PROMPT, ground_truth=ground_truth, context=context_text)

    return {
        "faithfulness": faithfulness["score"],
        "answer_relevancy": relevancy["score"],
        "context_precision": precision["score"],
        "context_recall": recall["score"],
    }


def run_single_question(app, question: str) -> tuple[str, list[str], str, int, bool]:
    """Invokes the full graph directly (bypassing API semantic cache) for one question."""
    thread_id = f"custom-ragas-{uuid.uuid4()}"
    config = {"configurable": {"thread_id": thread_id}}

    result = app.invoke({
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
        "thread_id": thread_id,
        "has_uploaded_doc": False,
    }, config=config)

    answer = result.get("answer", "")
    raw_contexts = [doc.page_content for doc in result.get("retrieved_docs", [])]
    route_category = result.get("route_category", "")
    retry_count = int(result.get("retry_count", 0) or 0)
    guard_unavailable = bool(result.get("guard_unavailable", False))
    return answer, raw_contexts, route_category, retry_count, guard_unavailable


def _load_completed_ids(csv_path: Path) -> set[int]:
    if not csv_path.exists():
        return set()
    completed: set[int] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_id = (row.get("id") or "").strip()
            if raw_id.isdigit():
                completed.add(int(raw_id))
    return completed


def _append_csv_row(csv_path: Path, row: dict, columns: list[str] = CSV_COLUMNS) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in columns})


NO_JUDGE_COLUMNS = [
    "id",
    "domain",
    "question",
    "route_category",
    "retry_count",
    "hit_at_5",
    "mrr",
    "fact_coverage",
    "citation_validity",
    "has_citation",
    "is_refusal",
    "guard_unavailable",
    "latency_seconds",
    "providers_used",
    "answer",
    "error",
]


def run_evaluation(
    limit: int | None = None,
    resume: bool = False,
    sleep_seconds: float = 2.0,
    no_judge: bool = False,
):
    assert "api.semantic_cache" not in sys.modules, "Semantic cache must stay bypassed during evaluation"

    out_csv = NO_JUDGE_CSV if no_judge else RESULTS_CSV
    columns = NO_JUDGE_COLUMNS if no_judge else CSV_COLUMNS

    if not resume and out_csv.exists():
        out_csv.unlink()

    completed_ids = _load_completed_ids(out_csv) if resume else set()
    items = list(enumerate(GOLDEN_SET, start=1))
    if no_judge:
        items = [(q_id, item) for q_id, item in items if item["domain_tag"] != "out_of_scope"]
    if limit is not None:
        items = items[:limit]

    pending = [(q_id, item) for q_id, item in items if q_id not in completed_ids]
    total = len(items)
    logger.info(
        f"Starting evaluation: {len(pending)} pending / {total} selected "
        f"(no_judge={no_judge}, resume={resume}, sleep={sleep_seconds}s, semantic_cache_bypassed=True)"
    )

    if not pending:
        logger.info("Nothing to run — all selected question IDs already in CSV.")
        return

    app = build_graph()
    llm_logger = logging.getLogger("llm_manager")

    for idx, (q_id, item) in enumerate(pending, start=1):
        handler = _ProviderCaptureHandler()
        llm_logger.addHandler(handler)
        t0 = time.perf_counter()

        row = {k: "" for k in columns}
        row.update({
            "id": q_id,
            "domain": item["domain_tag"],
            "question": item["question"],
            "retry_count": 0,
            "guard_unavailable": False,
        })
        if "contexts" in columns:
            row["contexts"] = "[]"

        try:
            answer, raw_contexts, route_category, retry_count, guard_unavailable = run_single_question(
                app, item["question"]
            )
            ret_metrics = compute_retrieval_metrics(q_id, raw_contexts)
            cit_metrics = compute_citation_metrics(answer, len(raw_contexts))
            scores = {}
            if not no_judge:
                judge_contexts = raw_contexts or ["(no context retrieved - question was routed out_of_scope)"]
                scores = score_question(item["question"], answer, judge_contexts, item["ground_truth"])

            elapsed = round(time.perf_counter() - t0, 2)
            row.update({
                "route_category": route_category,
                "retry_count": retry_count,
                **scores,
                "hit_at_5": ret_metrics["hit_at_5"],
                "mrr": ret_metrics["mrr"],
                "fact_coverage": ret_metrics["fact_coverage"],
                "citation_validity": cit_metrics["citation_validity"],
                "has_citation": cit_metrics["has_citation"],
                "guard_unavailable": guard_unavailable,
                "latency_seconds": elapsed,
                "providers_used": ",".join(handler.providers),
            })
            if no_judge:
                row["is_refusal"] = cit_metrics["is_refusal"]
                row["answer"] = answer
                logger.info(
                    f"[{idx}/{len(pending)} | id={q_id}/{len(GOLDEN_SET)}] ({item['domain_tag']}) "
                    f"route={route_category} hit@5={ret_metrics['hit_at_5']} "
                    f"cit_valid={cit_metrics['citation_validity']} has_cit={cit_metrics['has_citation']} "
                    f"refusal={cit_metrics['is_refusal']} t={elapsed:.2f}s providers={row['providers_used']}"
                )
            else:
                row["contexts"] = json.dumps(raw_contexts, ensure_ascii=False)
                logger.info(
                    f"[{idx}/{len(pending)} | id={q_id}/{len(GOLDEN_SET)}] ({item['domain_tag']}) "
                    f"route={route_category} retries={retry_count} "
                    f"F={scores['faithfulness']:.2f} R={scores['answer_relevancy']:.2f} "
                    f"P={scores['context_precision']:.2f} C={scores['context_recall']:.2f} "
                    f"hit@5={ret_metrics['hit_at_5']} mrr={ret_metrics['mrr']} "
                    f"t={elapsed:.2f}s providers={row['providers_used']}"
                )
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            row["latency_seconds"] = elapsed
            row["providers_used"] = ",".join(handler.providers)
            row["error"] = f"{type(exc).__name__}: {exc}"
            logger.error(
                f"[{idx}/{len(pending)} | id={q_id}/{len(GOLDEN_SET)}] ERROR ({item['domain_tag']}): {row['error']}"
            )
        finally:
            llm_logger.removeHandler(handler)

        _append_csv_row(out_csv, row, columns=columns)

        if idx < len(pending) and sleep_seconds > 0:
            time.sleep(sleep_seconds)

    logger.info(f"\nEvaluation complete. Per-question CSV saved to {out_csv}")


def _parse_args():
    parser = argparse.ArgumentParser(description="Run custom RAGAS-style evaluation on GOLDEN_SET.")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N questions.")
    parser.add_argument("--resume", action="store_true", help="Skip question IDs already recorded in CSV.")
    parser.add_argument("--sleep", type=float, default=2.0, help="Seconds to sleep between questions (default: 2).")
    parser.add_argument("--no-judge", action="store_true", help="Pipeline-only run over in-scope questions (skips LLM judge).")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_evaluation(
        limit=args.limit,
        resume=args.resume,
        sleep_seconds=args.sleep,
        no_judge=args.no_judge,
    )
