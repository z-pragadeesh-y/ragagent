"""
Builds (or loads) a persistent Chroma vector store from structured document chunks.
"""
from collections import Counter
from pathlib import Path
import chromadb
from langchain_chroma import Chroma
from ingestion.loader import load_documents
from ingestion.embedder import get_embedding_model
from ingestion.structured_chunker import chunk_documents_structured

PERSIST_DIR = str(Path(__file__).resolve().parent.parent / ".chroma")
STRUCTURED_COLLECTION_NAME = "ragagent_structured"

_cached_structured_vectorstore = None


def build_structured_vectorstore():
    """Embeds structured chunks (with domain_tag/section metadata) into Chroma.
    Idempotent: deletes and rebuilds the collection if it already exists."""
    global _cached_structured_vectorstore

    docs = load_documents()
    chunks = chunk_documents_structured(docs)
    embedder = get_embedding_model()

    client = chromadb.PersistentClient(path=PERSIST_DIR)
    existing = [c.name for c in client.list_collections()]
    if STRUCTURED_COLLECTION_NAME in existing:
        client.delete_collection(name=STRUCTURED_COLLECTION_NAME)
        _cached_structured_vectorstore = None

    print(f"Embedding and storing {len(chunks)} structured chunks...")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedder,
        collection_name=STRUCTURED_COLLECTION_NAME,
        persist_directory=PERSIST_DIR,
    )
    _cached_structured_vectorstore = vectorstore

    print(f"Structured vector store built and persisted to: {PERSIST_DIR}")
    return vectorstore


def load_structured_vectorstore():
    """Loads the structured Chroma collection (cached after first call)."""
    global _cached_structured_vectorstore
    if _cached_structured_vectorstore is None:
        embedder = get_embedding_model()
        _cached_structured_vectorstore = Chroma(
            collection_name=STRUCTURED_COLLECTION_NAME,
            embedding_function=embedder,
            persist_directory=PERSIST_DIR,
        )
    return _cached_structured_vectorstore


if __name__ == "__main__":
    vs = build_structured_vectorstore()
    data = vs._collection.get(include=["metadatas"])
    domain_counts = Counter(m.get("domain_tag", "unknown") for m in data["metadatas"])
    print(f"\nCollection '{STRUCTURED_COLLECTION_NAME}' vectors stored: {vs._collection.count()}")
    for domain, count in sorted(domain_counts.items()):
        print(f"- {domain}: {count} chunks")
