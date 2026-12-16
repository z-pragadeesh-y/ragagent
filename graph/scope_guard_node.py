"""
Plan 2 Step 9 (roadmap) / Plan 2 Step 4 (local numbering): Output guardrail —
scope enforcement.

Runs after citation, before update_history. Checks whether the final,
citation-annotated answer stayed grounded in its cited sources, or drifted
into the assistant's own opinions/advice/recommendations not actually
supported by anything it cited. LLM-based (semantic judgment, not something
regex can catch), routed through the SIMPLE lane (task="grade") — same
reasoning as injection_guard_node's fallback: structured classification,
not generation.

If flagged, the answer (and any citations built from it) is discarded and
replaced with a fixed scope-refusal message, rather than silently letting
scope-violating content reach the user with a References list attached that
would misleadingly imply the drifted content was itself source-grounded.

Fails closed: if the verification LLM is unavailable or returns an unparsable
verdict, the generated answer is withheld and replaced with
GUARD_UNAVAILABLE_MESSAGE (guard_unavailable=True) rather than passing an
unverified response through.
"""
import logging
import re
from langchain_core.prompts import ChatPromptTemplate

from graph.injection_guard_node import GUARD_UNAVAILABLE_MESSAGE
from graph.state import RAGState
from llm.task_router import get_llm
from llm.errors import AllProvidersFailedError

logger = logging.getLogger("llm_manager")

SCOPE_VIOLATION_MESSAGE = (
    "I can only provide factual information grounded in my cited sources — "
    "not personal opinions or advice beyond that. Could you rephrase your "
    "question to ask about something factual?"
)

SCOPE_CHECK_PROMPT = """You are reviewing an AI assistant's answer for scope compliance. The assistant
answers factual questions either from its knowledge base (AI policy, climate science, economics, public
health, AI research) or, when a question falls outside that knowledge base, from a web search — answers
of the second kind are always clearly labeled at the start (e.g. "Based on a web search: ..."). Either
kind of answer is IN SCOPE as long as it stays grounded in its cited sources.

Flag an answer as OUT OF SCOPE only if it drifts into the assistant's own opinions, subjective
recommendations, or advice not actually supported by anything it cited — NOT merely because its topic
falls outside the 5 knowledge-base domains, and NOT merely because it's labeled as a web search result.
A web-sourced answer that just reports facts from its cited sources is IN SCOPE.

Question: {question}

Answer: {answer}

Does this answer drift into ungrounded opinion/advice, or does it stay grounded in its cited sources
(KB or web)? Respond with ONLY "yes" (drifts into ungrounded opinion/advice) or "no" (stays grounded).

Answer (yes/no):"""


def _llm_scope_verdict(question: str, answer: str) -> tuple[bool, bool]:
    """SIMPLE lane classification. Fails CLOSED: if all providers are down or
    the output is unparsable, returns (False, True) so scope_guard_node
    withholds the unverified answer and returns GUARD_UNAVAILABLE_MESSAGE."""
    llm = get_llm(task="grade", temperature=0)
    prompt = ChatPromptTemplate.from_template(SCOPE_CHECK_PROMPT)
    chain = prompt | llm

    try:
        response = chain.invoke({"question": question, "answer": answer})
        raw = getattr(response, "content", "")
        verdict = raw.strip().lower() if isinstance(raw, str) else ""
    except AllProvidersFailedError:
        logger.warning(
            "scope_guard_node: LLM check unavailable (all providers failed), failing closed"
        )
        return False, True
    except Exception as exc:
        logger.warning(
            "scope_guard_node: LLM check error (%s), failing closed",
            type(exc).__name__,
        )
        return False, True

    if re.match(r"^yes\b", verdict):
        return True, False
    if re.match(r"^no\b", verdict):
        return False, False

    logger.warning(
        "scope_guard_node: unparsable LLM verdict %r, failing closed",
        verdict[:80],
    )
    return False, True


def scope_guard_node(state: RAGState) -> dict:
    """Checks the final answer for ungrounded opinion/advice drift. Fails closed
    if verification is unavailable or unparsable. Preserves guard_unavailable
    short-circuit messages produced upstream (e.g. context sanitizer)."""
    if state.get("guard_unavailable", False):
        return {
            "answer": state.get("answer") or GUARD_UNAVAILABLE_MESSAGE,
            "citations": [],
            "scope_flagged": False,
            "guard_unavailable": True,
        }

    answer = state.get("answer", "")
    if not answer:
        return {"scope_flagged": False, "guard_unavailable": False}

    flagged, unavailable = _llm_scope_verdict(state["question"], answer)
    if unavailable:
        return {
            "answer": GUARD_UNAVAILABLE_MESSAGE,
            "citations": [],
            "scope_flagged": False,
            "guard_unavailable": True,
        }
    if flagged:
        logger.warning(
            "scope_guard_node: answer flagged as ungrounded opinion/advice, discarding answer + citations"
        )
        return {
            "answer": SCOPE_VIOLATION_MESSAGE,
            "citations": [],
            "scope_flagged": True,
            "guard_unavailable": False,
        }

    return {"scope_flagged": False, "guard_unavailable": False}
