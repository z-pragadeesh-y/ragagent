"""
Agentic router: classifies a query into one of 4 paths before retrieval.
Uses the SIMPLE lane (nvidia -> groq_simple -> local_lm_studio) since routing is a
structured, low-reasoning, JSON-shaped task - Groq's quota is reserved for
the complex/generation lane.

FIX (decompose + upload gap): route_query now accepts has_uploaded_doc.
Previously the router only knew about the fixed 5-domain KB, so a question
mixing an uploaded document with one of the 5 domains (e.g. "how does the
UDHR's approach to human dignity compare to WHO life expectancy stats")
could never be classified as "decompose" - the uploaded-doc half of the
question isn't one of the router's known topics, so the whole question
either got misread as "simple" (losing half the question) or "out_of_scope"
(losing all of it). The prompt now explicitly tells the router when this
thread has an uploaded document, and adds it as a valid decompose target.
"""
import json
import logging
from langchain_core.prompts import ChatPromptTemplate

from llm.task_router import get_llm
from llm.errors import AllProvidersFailedError

logger = logging.getLogger("llm_manager")

ROUTER_PROMPT_TEMPLATE = """You are a query router for a RAG system with a knowledge base covering these 5 specific domains:
1. AI policy, ethics, and risk management (NIST AI RMF, GOVERN, MAP, MEASURE, MANAGE, trustworthy AI)
2. Climate change impacts, global emissions, extreme weather, and adaptation (IPCC AR6)
3. Global economics, inflation, trade policies, commodity price shocks, and critical minerals (IMF World Economic Outlook)
4. Public health, life expectancy trends, mortality, non-communicable diseases (NCDs), and global health metrics (WHO)
5. AI and NLP research on Retrieval-Augmented Generation (RAG, vector search, dense embeddings, BM25, HyDE, cross-encoders, re-ranking, modular RAG)

{uploaded_doc_context}

Classify the user's question into EXACTLY ONE of these categories:
- "direct": ONLY greetings (e.g. "hi", "hello", "hey"), thank-you messages, or meta questions asking about the assistant's own identity, capabilities, or topics (e.g. "who are you?", "what can you do?", "what topics do you cover?")
- "simple": ANY focused question about ANY of the 5 domains above (including ANY question about RAG, retrieval-augmented generation, NIST AI framework, climate change, economics, inflation, public health, or NCDs), OR about an uploaded document (if attached)
- "decompose": a question that explicitly combines TWO OR MORE distinct domains from the 5 topics above (e.g. climate + health, AI policy + economics, IMF + WHO), OR combines the uploaded document with one of the 5 domains above
- "out_of_scope": questions on topics COMPLETELY UNRELATED to the 5 domains above (e.g. entertainment, movies, TV series, actors, geography/capitals of cities/countries, sports, cooking recipes, daily weather, coding in generic languages) AND NOT in the uploaded document

Respond with ONLY a JSON object, no other text, in this exact format:
{{"category": "simple", "sub_questions": []}}

For "decompose", split the question into 2-3 standalone sub-questions in "sub_questions". If one part of
the question is about the uploaded document, phrase that sub-question so it stands alone and clearly
refers to the uploaded document's subject matter.
For all other categories ("direct", "simple", "out_of_scope"), "sub_questions" MUST be an empty list [].

Question: {question}

JSON response:"""

NO_UPLOAD_CONTEXT = "This conversation currently has no uploaded document attached."
HAS_UPLOAD_CONTEXT = (
    "This conversation currently has a document attached (uploaded by the user this session). "
    "Treat it as a valid additional source alongside the 5 fixed topics above - a question can "
    "combine it with any of the 5 topics and should be classified as \"decompose\" in that case."
)


def route_query(question: str, has_uploaded_doc: bool = False) -> dict:
    """Returns {'category': ..., 'sub_questions': [...]}.
    Falls back to 'out_of_scope' (the safe default) if every provider fails,
    or if the LLM's output can't be parsed as valid routing JSON.

    has_uploaded_doc: whether the calling thread currently has a session
    document attached (graph/nodes.py's router_node passes this in from
    state["has_uploaded_doc"], which main.py seeds via session_store.has_session_doc).
    Lets the router treat the upload as a valid decompose target instead of
    only knowing about the fixed 5-domain KB."""
    llm = get_llm(task="route", temperature=0)
    prompt = ChatPromptTemplate.from_template(ROUTER_PROMPT_TEMPLATE)
    chain = prompt | llm

    uploaded_doc_context = HAS_UPLOAD_CONTEXT if has_uploaded_doc else NO_UPLOAD_CONTEXT

    try:
        response = chain.invoke({"question": question, "uploaded_doc_context": uploaded_doc_context})
        raw = response.content.strip()
    except AllProvidersFailedError:
        logger.error("Router: all providers failed - defaulting to simple for safety")
        return {"category": "simple", "sub_questions": []}

    # Strip markdown code fences if the model adds them despite instructions
    if raw.startswith("```"):
        raw = raw.strip("`").replace("json", "", 1).strip()

    try:
        parsed = json.loads(raw)
        if parsed.get("category") not in {"direct", "simple", "decompose", "out_of_scope"}:
            raise ValueError("invalid category")
        return parsed
    except (json.JSONDecodeError, ValueError):
        # Safe fallback: if the router output is malformed, treat as "simple"
        # rather than crashing the whole graph. This is a SEPARATE safety net
        # from the provider-failover one above - it handles the case where a
        # provider DID respond, but its response wasn't valid routing JSON.
        logger.warning(f"Router: could not parse LLM output as valid JSON: {raw!r} - defaulting to simple")
        return {"category": "simple", "sub_questions": []}


if __name__ == "__main__":
    test_questions = [
        "Hi, what can you help me with?",
        "What is the AI Risk Management Framework meant to help organizations do?",
        "How does climate change affect health, and what does WHO recommend for adaptation?",
        "What's the weather like tomorrow?",
    ]

    for q in test_questions:
        result = route_query(q)
        print(f"Q: {q}")
        print(f"   Category: {result['category']}")
        if result["sub_questions"]:
            print(f"   Sub-questions: {result['sub_questions']}")
        print()
