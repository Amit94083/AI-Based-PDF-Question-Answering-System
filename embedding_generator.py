"""
Embedding Model Loader & Batch Encoder:
- Lazy, thread-safe singleton loading via Streamlit `st.cache_resource` (with
  lock-guarded fallback singleton for CLI/non-Streamlit execution).
- Local-first loading avoids unnecessary Hugging Face hub network lookups when
  `sentence-transformers/all-MiniLM-L6-v2` is already cached locally.
"""

from __future__ import annotations

import threading
from typing import Any

from sentence_transformers import SentenceTransformer

from app_logging import get_logger, sanitize_error_message

logger = get_logger("embedding_generator")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

_MODEL_LOCK = threading.Lock()
_SINGLETON_HOLDER: dict[str, SentenceTransformer | None] = {"model": None}


def _load_sentence_transformer() -> SentenceTransformer:
    """Load SentenceTransformer local-first, falling back to download only if missing locally."""
    try:
        try:
            loaded = SentenceTransformer(MODEL_NAME, local_files_only=True)
            logger.info("Loaded embedding model from local cache (%s).", MODEL_NAME)
            return loaded
        except OSError:
            logger.info("Local cache miss for %s; resolving from Hugging Face.", MODEL_NAME)
            loaded = SentenceTransformer(MODEL_NAME)
            logger.info("Loaded embedding model (%s).", MODEL_NAME)
            return loaded
    except Exception as exc:
        safe_msg = sanitize_error_message(exc)
        logger.error("Failed to initialize embedding model %s: %s", MODEL_NAME, safe_msg)
        raise RuntimeError(
            f"Could not initialize embedding model '{MODEL_NAME}': {safe_msg}"
        ) from exc


try:
    import streamlit as st

    @st.cache_resource(show_spinner=False)
    def _st_cached_embedding_model() -> SentenceTransformer:
        with _MODEL_LOCK:
            if _SINGLETON_HOLDER["model"] is None:
                _SINGLETON_HOLDER["model"] = _load_sentence_transformer()
            return _SINGLETON_HOLDER["model"]

    _HAS_STREAMLIT = True
except Exception:
    st = None  # type: ignore[assignment]
    _st_cached_embedding_model = None  # type: ignore[assignment]
    _HAS_STREAMLIT = False


def _streamlit_runtime_active() -> bool:
    if not _HAS_STREAMLIT or st is None:
        return False
    try:
        from streamlit.runtime.scriptrunner_utils.script_run_context import get_script_run_ctx

        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        return False


def get_embedding_model() -> SentenceTransformer:
    """
    Return the shared SentenceTransformer instance (384-d all-MiniLM-L6-v2),
    initializing it lazily at most once per runtime/process.
    """
    # Fast path if tests injected an explicit module attribute or singleton already loaded
    injected = globals().get("model")
    if injected is not None:
        return injected

    cached = _SINGLETON_HOLDER["model"]
    if cached is not None:
        return cached

    if _streamlit_runtime_active() and _st_cached_embedding_model is not None:
        return _st_cached_embedding_model()

    with _MODEL_LOCK:
        if _SINGLETON_HOLDER["model"] is None:
            _SINGLETON_HOLDER["model"] = _load_sentence_transformer()
        return _SINGLETON_HOLDER["model"]


def clear_embedding_model_cache() -> None:
    """Reset cached model references (primarily for isolated tests)."""
    with _MODEL_LOCK:
        _SINGLETON_HOLDER["model"] = None
    if _st_cached_embedding_model is not None and hasattr(_st_cached_embedding_model, "clear"):
        _st_cached_embedding_model.clear()


def __getattr__(name: str) -> Any:
    """Preserve lazy backward compatibility for `embedding_generator.model`."""
    if name == "model":
        return get_embedding_model()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def generate_embeddings(chunks: list[dict[str, Any]]):
    """
    Generate numerical embeddings for PDF text chunks.

    Each chunk contains:
    - page: Original PDF page number
    - text: Extracted text
    """
    if not chunks:
        raise ValueError("No text chunks provided.")

    texts = [chunk["text"] for chunk in chunks]
    emb_model = get_embedding_model()

    embeddings = emb_model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
        batch_size=32,
    )

    return embeddings


if __name__ == "__main__":
    from pathlib import Path
    from text_processor import create_chunks

    file_path = Path("extracted_results/complete_extracted_text.txt")
    text = file_path.read_text(encoding="utf-8")
    chunks = create_chunks(text)

    print("\nGenerating embeddings...")
    embeddings = generate_embeddings(chunks)

    print("\nEMBEDDING RESULTS")
    print("-------------------------")
    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)
    print("Vector dimensions:", embeddings.shape[1])
    print("First chunk page:", chunks[0]["page"])
    print("First embedding:", embeddings[0][:5])

    assert embeddings.shape == (len(chunks), 384)
    print("\nSUCCESS: All embeddings generated!")
