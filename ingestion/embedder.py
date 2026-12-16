"""
Loads a local (free) embedding model and provides a shared cache-aware HuggingFace
model loader so first-time local runs download missing models while offline
environments (e.g. Docker with HF_HUB_OFFLINE=1) stay strictly offline.
"""
import logging
import os
import torch
from langchain_huggingface import HuggingFaceEmbeddings

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

logger = logging.getLogger("llm_manager")


def _is_cache_miss(exc: Exception) -> bool:
    """Checks if an exception (or its cause chain) indicates a missing local HF cache."""
    seen = set()
    cur = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = type(cur).__name__.lower()
        msg = str(cur).lower()
        if isinstance(cur, (OSError, FileNotFoundError)) or "localentrynotfound" in name:
            return True
        if any(tok in msg for tok in ("local_files_only", "cannot find the requested files", "not found in cache", "snapshot")):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def load_hf_model_with_cache_fallback(loader_fn, model_name: str):
    """Tries loading a HuggingFace model strictly from local cache first.
    If not cached and HF_HUB_OFFLINE != '1', retries once allowing download.
    If HF_HUB_OFFLINE == '1', fails strictly with a clear error message."""
    try:
        return loader_fn(local_files_only=True)
    except Exception as exc:
        if not _is_cache_miss(exc):
            raise
        if os.getenv("HF_HUB_OFFLINE", "").strip() == "1":
            raise RuntimeError(
                f"Model '{model_name}' was not found in the local HuggingFace cache and "
                f"HF_HUB_OFFLINE=1 disables downloads. Pre-cache the model or unset HF_HUB_OFFLINE."
            ) from exc
        logger.info("Model '%s' not cached locally; downloading from HuggingFace Hub...", model_name)
        return loader_fn(local_files_only=False)


def get_embedding_model():
    """Returns a local HuggingFace embedding model, using GPU if available."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_hf_model_with_cache_fallback(
        lambda local_files_only: HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            model_kwargs={"device": device, "local_files_only": local_files_only},
            encode_kwargs={"normalize_embeddings": True},
        ),
        EMBEDDING_MODEL_NAME,
    )
