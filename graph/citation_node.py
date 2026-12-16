"""
Plan 2 Step 3: Citation & Attribution node.

Sits immediately after `generate` / `out_of_scope`, before `scope_guard`.
Normalises LLM citation variants (full-width 【Source N】, parentheses
(Source N) / （Source N）, non-breaking spaces, and multi-source lists like
[Source 1, 2]) into standard ASCII [Source N] markers BEFORE validating them
against the real retrieved_docs and appending a References list from real
metadata.
"""
import logging
import re

logger = logging.getLogger("llm_manager")

CITATION_PATTERN = re.compile(r"\[Source (\d+)\]")
_VARIANT_CITATION_PATTERN = re.compile(
    r"(?:\[|\u3010|\(|\uff08)\s*Source\s+(\d+(?:\s*,\s*(?:Source\s*)?\d+)*)\s*(?:\]|\u3011|\)|\uff09)",
    re.IGNORECASE,
)


def _normalize_citations(text: str) -> str:
    """Normalises bracket/spacing/multi-source citation variants to canonical ASCII [Source N]."""
    if not text:
        return text

    def _replace(match: re.Match) -> str:
        nums = re.findall(r"\d+", match.group(1))
        return " ".join(f"[Source {n}]" for n in nums)

    return _VARIANT_CITATION_PATTERN.sub(_replace, text)


def _build_references(docs) -> tuple[list[dict], str]:
    """
    Builds structured citation records (for API consumers / logging) and a
    matching human-readable References block, both purely from real chunk
    metadata attached during Plan 2 Step 1 (structure-aware chunking).
    Returns (citations, references_text).
    """
    citations = []
    reference_lines = []

    for i, doc in enumerate(docs, start=1):
        source_file = doc.metadata.get("source", "unknown")
        section = doc.metadata.get("section_title", "")
        doc_title = doc.metadata.get("document_title", "")
        domain_tag = doc.metadata.get("domain_tag", "")

        citations.append({
            "index": i,
            "source": source_file,
            "document_title": doc_title,
            "section_title": section,
            "domain_tag": domain_tag,
        })

        label_bits = [b for b in [doc_title or source_file, section] if b]
        label = " — ".join(label_bits)
        if domain_tag:
            label = f"{label} [{domain_tag}]" if label else f"[{domain_tag}]"
        reference_lines.append(f"[Source {i}] {label} ({source_file})")

    references_text = "\n".join(reference_lines)
    return citations, references_text


def _strip_invalid_citations(answer: str, valid_count: int) -> tuple[str, list[int]]:
    """
    Normalises citation variants first, then checks every [Source N] marker; any N
    outside 1..valid_count is a hallucinated citation and is removed.
    Returns (cleaned_answer, invalid_numbers).
    """
    normalized = _normalize_citations(answer)
    invalid_found = []

    def _check(match):
        n = int(match.group(1))
        if n < 1 or n > valid_count:
            invalid_found.append(n)
            return ""  # drop the hallucinated marker entirely
        return match.group(0)

    cleaned = CITATION_PATTERN.sub(_check, normalized)
    if invalid_found:
        cleaned = re.sub(r" {2,}", " ", cleaned)
        cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    return cleaned, invalid_found


def citation_node(state: dict) -> dict:
    """
    Validates inline [Source N] citations against the real retrieved_docs,
    strips any hallucinated ones, and appends a References list built from
    real chunk metadata.
    """
    docs = state.get("retrieved_docs", [])
    raw_answer = state.get("answer", "")

    if not docs:
        # direct_answer / empty-docs refusal paths have nothing to cite - pass through untouched.
        return {"answer": raw_answer, "citations": []}

    citations, references_text = _build_references(docs)
    cleaned_answer, invalid_numbers = _strip_invalid_citations(raw_answer, len(docs))

    if invalid_numbers:
        logger.warning(
            "citation_node: stripped %d hallucinated citation marker(s) %s — "
            "only %d source(s) were actually retrieved",
            len(invalid_numbers), invalid_numbers, len(docs),
        )

    final_answer = cleaned_answer
    if references_text:
        final_answer = f"{cleaned_answer}\n\nReferences:\n{references_text}"

    return {"answer": final_answer, "citations": citations}
