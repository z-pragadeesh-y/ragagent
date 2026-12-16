"""
eval/key_facts.py

Deterministic key-fact ground truth anchors and citation/retrieval metrics
for the 25 in-scope questions in eval/golden_set.py (IDs 1..25).
Each entry holds 1-3 short exact strings verified to exist in data/raw/*.md
after whitespace normalization.
"""
import re
from pathlib import Path

from eval.golden_set import GOLDEN_SET
from graph.injection_guard_node import BLOCKED_MESSAGE, GUARD_UNAVAILABLE_MESSAGE
from graph.nodes import ALL_PROVIDERS_DOWN_MESSAGE, NO_INFO_PHRASE
from graph.scope_guard_node import SCOPE_VIOLATION_MESSAGE
from graph.web_search_node import KB_ONLY_FALLBACK_MESSAGE, NO_WEB_RESULTS_MESSAGE

KEY_FACTS: dict[int, list[str]] = {
    1: ["GOVERN", "MAP", "MANAGE"],
    2: ["accountable and transparent", "explainable and interpretable", "privacy-enhanced"],
    3: ["National Artificial Intelligence Initiative Act", "116-283"],
    4: ["2028", "formal input"],
    5: ["5723", "without failure", "given conditions"],
    6: ["1.09", "0.95", "1.20"],
    7: ["2400", "240", "58%"],
    8: ["3.3", "3.6 billion"],
    9: ["500 GtCO2", "1150 GtCO2"],
    10: ["0.63", "1.01"],
    11: ["3.9", "fourth quarter"],
    12: ["124", "142", "2031"],
    13: ["3.1", "3.2"],
    14: ["1.2 trillion", "6 percent"],
    15: ["13.5", "18.7"],
    16: ["6.3 years", "66.8", "73.1"],
    17: ["197", "328", "40%"],
    18: ["52%", "77", "37"],
    19: ["665", "366"],
    20: ["63.5", "61.9", "1.54"],
    21: ["Hypothetical Document", "HyDE"],
    22: ["retrieve", "critic"],
    23: ["FLARE", "probability", "threshold"],
    24: ["SpanBERT", "Cohere rerank", "bge-raranker-large"],
    25: ["CRAG", "Arxiv", "Corrective retrieval augmented generation"],
}

_REFUSAL_SUBSTRINGS = (
    NO_INFO_PHRASE,
    GUARD_UNAVAILABLE_MESSAGE.lower(),
    BLOCKED_MESSAGE.lower(),
    SCOPE_VIOLATION_MESSAGE.lower(),
    ALL_PROVIDERS_DOWN_MESSAGE.lower(),
    KB_ONLY_FALLBACK_MESSAGE.lower(),
    NO_WEB_RESULTS_MESSAGE.lower(),
)

_SOURCE_MARKER_RE = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)


def _norm(text: str) -> str:
    cleaned = (text or "").replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def verify_key_facts_in_corpus(data_dir: Path = Path("data/raw")) -> dict[int, list[str]]:
    """Checks every KEY_FACTS entry exists in its source markdown; returns {id: missing_list}."""
    missing_report: dict[int, list[str]] = {}
    for q_id, facts in KEY_FACTS.items():
        source_file = GOLDEN_SET[q_id - 1]["source_file"]
        raw = (data_dir / source_file).read_text(encoding="utf-8")
        norm_doc = _norm(raw)
        missing = [f for f in facts if _norm(f) not in norm_doc]
        if missing:
            missing_report[q_id] = missing
    return missing_report


def compute_retrieval_metrics(q_id: int, contexts: list[str]) -> dict:
    """Computes hit@5, MRR, and fact_coverage over up to the top 5 retrieved contexts."""
    facts = KEY_FACTS.get(q_id)
    if not facts:
        return {"hit_at_5": "", "mrr": "", "fact_coverage": ""}

    top5 = [_norm(c) for c in (contexts or [])[:5]]
    norm_facts = [_norm(f) for f in facts]

    first_rank = 0
    for rank, ctx in enumerate(top5, start=1):
        if any(f in ctx for f in norm_facts):
            first_rank = rank
            break

    joined = "\n".join(top5)
    found_count = sum(1 for f in norm_facts if f in joined)

    return {
        "hit_at_5": 1 if first_rank > 0 else 0,
        "mrr": round(1.0 / first_rank, 4) if first_rank > 0 else 0.0,
        "fact_coverage": round(found_count / len(norm_facts), 4),
    }


def is_refusal_answer(answer: str) -> bool:
    """Returns True if the answer is a standard refusal or safety/outage fallback."""
    low = _norm(answer)
    return (not low) or any(sub in low for sub in _REFUSAL_SUBSTRINGS)


def compute_citation_metrics(answer: str, num_contexts: int) -> dict:
    """
    Computes deterministic citation metrics from the answer body (excluding the
    appended 'References:' block):
      - citation_validity: fraction of [Source N] markers with 1 <= N <= num_contexts
        (1.0 when zero markers exist).
      - has_citation: True if at least one [Source N] marker exists in the body.
      - is_refusal: True if answer matches a refusal/fallback message.
    """
    body = (answer or "").split("\n\nReferences:", 1)[0]
    nums = [int(m) for m in _SOURCE_MARKER_RE.findall(body)]
    if not nums:
        validity = 1.0
        has_citation = False
    else:
        valid = sum(1 for n in nums if 1 <= n <= num_contexts)
        validity = round(valid / len(nums), 4)
        has_citation = True

    return {
        "citation_validity": validity,
        "has_citation": has_citation,
        "is_refusal": is_refusal_answer(answer),
    }


if __name__ == "__main__":
    missing = verify_key_facts_in_corpus()
    for q_id, facts in KEY_FACTS.items():
        src = GOLDEN_SET[q_id - 1]["source_file"]
        print(f"id={q_id:2d} ({GOLDEN_SET[q_id - 1]['domain_tag']:11s} | {src}): {facts}")
    assert not missing, f"Missing key facts in corpus: {missing}"
    print(f"\nVerified all {len(KEY_FACTS)} in-scope key-fact mappings in data/raw/*.md (0 missing).")
