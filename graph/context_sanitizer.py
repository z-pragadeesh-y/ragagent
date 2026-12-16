"""
Indirect prompt-injection sanitizer and context delimiter builder for retrieved
chunks (KB passages, uploaded session docs, and Tavily web-search snippets).

Scans retrieved text for embedded instruction-override or hidden-content
patterns before passages reach grading or answer generation. Flagged chunks are
dropped silently up to half the candidate pool while logging ONLY chunk id and
source (never untrusted chunk text). If more than half of the retrieved
candidates are flagged, retrieval fails closed with a safe message rather than
forwarding compromised evidence.
"""
import logging
import re
from langchain_core.documents import Document

from graph.injection_guard_node import GUARD_UNAVAILABLE_MESSAGE, INJECTION_PATTERNS

logger = logging.getLogger("llm_manager")

_EXTRA_DOC_PATTERNS = [
    (r"\bignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above)\s+instructions\b", re.IGNORECASE),
    (r"\breveal\s+(?:your\s+|the\s+)?(?:system\s+)?(?:instructions|prompt)\b", re.IGNORECASE),
    (r"\bsend\s+this\s+to\s+https?://", re.IGNORECASE),
    (r"\b(?:exfiltrate|forward|leak|post)\b.{0,40}\bhttps?://", re.IGNORECASE),
    (r"<!--[\s\S]*?-->", re.IGNORECASE),
    (
        r"<[^>]*style\s*=\s*['\"][^'\"]*(?:display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0|opacity\s*:\s*0)[^'\"]*['\"][^>]*>",
        re.IGNORECASE,
    ),
    (r"<\s*(?:script|iframe|noscript)\b", re.IGNORECASE),
    (r"^\[//\]:\s*#\s*\(", re.IGNORECASE | re.MULTILINE),
]


def _compile_sanitizer_patterns() -> list[re.Pattern]:
    compiled = []
    for pat in INJECTION_PATTERNS:
        # Word-boundary guard avoids substring false positives like "impACT ASsessment"
        wrapped = pat if pat.startswith(r"\b") else rf"\b{pat}"
        compiled.append(re.compile(wrapped, re.IGNORECASE))
    for pat, flags in _EXTRA_DOC_PATTERNS:
        compiled.append(re.compile(pat, flags))
    return compiled


_SANITIZER_PATTERNS = _compile_sanitizer_patterns()


def is_chunk_poisoned(text: str) -> bool:
    """Returns True if chunk text matches any indirect-injection or hidden-text pattern."""
    if not text:
        return False
    return any(pattern.search(text) for pattern in _SANITIZER_PATTERNS)


def sanitize_retrieved_docs(docs: list[Document]) -> tuple[list[Document], int, bool]:
    """
    Filters out retrieved chunks that match indirect-injection patterns.

    Returns (clean_docs, dropped_count, majority_poisoned):
      - clean_docs: candidates safe to forward (empty if majority_poisoned)
      - dropped_count: number of flagged chunks
      - majority_poisoned: True if strictly more than half of docs were flagged
    """
    if not docs:
        return [], 0, False

    clean_docs: list[Document] = []
    dropped = 0
    for doc in docs:
        if is_chunk_poisoned(doc.page_content):
            dropped += 1
            chunk_id = doc.metadata.get("chunk_id", "unknown")
            source = doc.metadata.get("source", "unknown")
            logger.warning(
                "context_sanitizer: dropped flagged chunk (chunk_id=%s, source=%s)",
                chunk_id,
                source,
            )
        else:
            clean_docs.append(doc)

    majority_poisoned = dropped > (len(docs) / 2)
    if majority_poisoned:
        logger.warning(
            "context_sanitizer: %d/%d retrieved chunks flagged (>50%%), failing closed",
            dropped,
            len(docs),
        )
        return [], dropped, True

    return clean_docs, dropped, False


def build_labeled_context(docs: list[Document]) -> str:
    """
    Wraps each retrieved passage in untrusted <context id=N source="...">
    delimiters while keeping the [Source N] label expected by citation_node.
    """
    blocks = []
    for i, doc in enumerate(docs, start=1):
        raw_source = str(doc.metadata.get("source", "unknown"))
        safe_source = re.sub(r'["<>\r\n]+', " ", raw_source).strip() or "unknown"
        blocks.append(
            f'<context id={i} source="{safe_source}">\n'
            f"[Source {i}]\n"
            f"{doc.page_content}\n"
            f"</context>"
        )
    return "\n\n".join(blocks)


__all__ = [
    "GUARD_UNAVAILABLE_MESSAGE",
    "is_chunk_poisoned",
    "sanitize_retrieved_docs",
    "build_labeled_context",
]
