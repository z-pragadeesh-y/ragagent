"""Offline unit tests for citation normalization, validation, and refusal handling."""
from langchain_core.documents import Document

from graph.citation_node import _normalize_citations, _strip_invalid_citations, citation_node


def test_fullwidth_and_parentheses_normalized_and_validated():
    docs = [
        Document(page_content="Fact 1", metadata={"source": "doc1.md", "section_title": "S1", "domain_tag": "ai_policy"}),
        Document(page_content="Fact 2", metadata={"source": "doc2.md", "section_title": "S2", "domain_tag": "health"}),
    ]
    raw = "Point A【Source\u202f1】. Point B（Source 2）. Point C(Source 1)."
    res = citation_node({"answer": raw, "retrieved_docs": docs})

    body = res["answer"].split("\n\nReferences:", 1)[0]
    assert body == "Point A[Source 1]. Point B[Source 2]. Point C[Source 1]."
    assert len(res["citations"]) == 2
    assert "[Source 1]" in res["answer"]
    assert "[Source 2]" in res["answer"]


def test_out_of_range_citations_stripped_even_with_fullwidth_brackets():
    docs = [
        Document(page_content="Only source", metadata={"source": "doc1.md", "section_title": "S1", "domain_tag": "climate"}),
    ]
    raw = "Supported claim [Source 1]. Hallucinated claim【Source 7】 and [Source\u202f0]."
    cleaned, invalid = _strip_invalid_citations(raw, len(docs))

    assert invalid == [7, 0]
    assert "[Source 1]" in cleaned
    assert "[Source 7]" not in cleaned
    assert "[Source 0]" not in cleaned
    assert "【Source" not in cleaned


def test_multi_source_markers_split_and_invalid_parts_stripped():
    docs = [
        Document(page_content="D1", metadata={"source": "d1.md", "section_title": "S1", "domain_tag": "economics"}),
        Document(page_content="D2", metadata={"source": "d2.md", "section_title": "S2", "domain_tag": "economics"}),
    ]
    assert _normalize_citations("Combined evidence [Source 1, 2].") == "Combined evidence [Source 1] [Source 2]."
    assert _normalize_citations("CJK list【Source 1, Source 2】.") == "CJK list[Source 1] [Source 2]."

    cleaned, invalid = _strip_invalid_citations("Partial [Source 1, 5].", len(docs))
    assert invalid == [5]
    assert cleaned == "Partial [Source 1]."


def test_refusal_with_no_markers_is_left_alone():
    refusal = "The context does not contain enough information to answer that question."
    res_empty = citation_node({"answer": refusal, "retrieved_docs": []})
    assert res_empty["answer"] == refusal
    assert res_empty["citations"] == []

    cleaned, invalid = _strip_invalid_citations(refusal, 3)
    assert cleaned == refusal
    assert invalid == []
