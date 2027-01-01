
import os
import json
import math
import re
import threading
import uuid
from collections import OrderedDict
from datetime import datetime, timezone
import faiss
import numpy as np

from pathlib import Path
from typing import Any, Callable
from app_logging import get_logger
from text_processor import create_chunks
from embedding_generator import generate_embeddings, get_embedding_model

logger = get_logger("vector_database")

INDEX_MANIFEST_FILENAME = "index_manifest.json"
INDEX_MANIFEST_VERSION = 1
_GENERATION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# Thread-safe bounded LRU cache for loaded FAISS indexes, chunk metadata, and
# precomputed corpus lexical inverted indexes, keyed by
# (resolved_storage_dir, generation_id, manifest_mtime_ns, manifest_size,
# index_mtime_ns, index_size, chunks_mtime_ns, chunks_size).
_VDB_CACHE_MAX_ENTRIES = 16
_VDB_CACHE_LOCK = threading.Lock()
_VDB_CACHE: OrderedDict[
    tuple[str, str, int, int, int, int, int, int],
    tuple[Any, tuple[dict, ...]],
] = OrderedDict()
_LEX_CORPUS_CACHE: OrderedDict[
    tuple[str, str, int, int, int, int, int, int],
    dict[str, Any],
] = OrderedDict()


def invalidate_vector_database_cache(storage_dir: str | Path | None = None) -> None:
    """Evict cached FAISS index/chunks and lexical indexes for `storage_dir` (or all when None)."""
    with _VDB_CACHE_LOCK:
        if storage_dir is None:
            _VDB_CACHE.clear()
            _LEX_CORPUS_CACHE.clear()
            return
        resolved = str(Path(os.path.abspath(str(storage_dir))).resolve(strict=False))
        stale_keys = [k for k in _VDB_CACHE if k[0] == resolved]
        for k in stale_keys:
            _VDB_CACHE.pop(k, None)
            _LEX_CORPUS_CACHE.pop(k, None)
        stale_lex_keys = [k for k in _LEX_CORPUS_CACHE if k[0] == resolved]
        for k in stale_lex_keys:
            _LEX_CORPUS_CACHE.pop(k, None)


# ==========================================
# 1. DEFAULT DATABASE LOCATION & VALIDATION
# ==========================================

VECTOR_FOLDER = "vector_store"


def _new_generation_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    return f"{stamp}_{uuid.uuid4().hex[:12]}"


def _validate_storage_dir(storage_dir: str | Path, *, create_dir: bool) -> Path:
    import document_manager

    if storage_dir is None or not str(storage_dir).strip() or "\x00" in str(storage_dir):
        raise ValueError("Invalid vector storage directory.")

    storage_abs = Path(os.path.abspath(str(storage_dir)))
    if document_manager._has_symlink_component(storage_abs, storage_abs):
        raise document_manager.PDFValidationError(
            "Vector storage directory cannot contain symbolic links or junctions."
        )

    if create_dir:
        storage_abs.mkdir(parents=True, exist_ok=True)
    elif not storage_abs.exists():
        raise FileNotFoundError(f"Vector storage directory not found: {storage_abs}")

    if not storage_abs.is_dir() or document_manager._has_symlink_component(storage_abs, storage_abs):
        raise document_manager.PDFValidationError(
            "Vector storage path is not a valid link-free directory."
        )
    return storage_abs


def _validate_chunks(chunks: Any) -> list[dict[str, Any]]:
    """Validate chunk sequence and ensure each record has valid `page` and `text` fields."""
    if not isinstance(chunks, (list, tuple)) or len(chunks) == 0:
        raise ValueError("No text chunks provided.")

    validated: list[dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Chunk at index {idx} must be a dictionary.")
        if "page" not in chunk or "text" not in chunk:
            raise ValueError(f"Chunk at index {idx} must include 'page' and 'text' fields.")

        page = chunk["page"]
        if isinstance(page, bool) or not isinstance(page, int) or page < 0:
            raise ValueError(f"Chunk at index {idx} has an invalid 'page' value.")

        text = chunk["text"]
        if not isinstance(text, str) or not text:
            raise ValueError(f"Chunk at index {idx} must have a non-empty string 'text' field.")

        if "chunk_index" in chunk and chunk["chunk_index"] is not None:
            c_idx = chunk["chunk_index"]
            if isinstance(c_idx, bool) or not isinstance(c_idx, int) or c_idx < 0:
                raise ValueError(f"Chunk at index {idx} has an invalid 'chunk_index' value.")

        if "section_heading" in chunk and chunk["section_heading"] is not None:
            if not isinstance(chunk["section_heading"], str):
                raise ValueError(f"Chunk at index {idx} has an invalid 'section_heading' value.")

        if "content_type" in chunk and chunk["content_type"] is not None:
            if not isinstance(chunk["content_type"], str) or not chunk["content_type"]:
                raise ValueError(f"Chunk at index {idx} has an invalid 'content_type' value.")

        if "printed_page" in chunk and chunk["printed_page"] is not None:
            p_page = chunk["printed_page"]
            if isinstance(p_page, bool) or not isinstance(p_page, (int, str)):
                raise ValueError(f"Chunk at index {idx} has an invalid 'printed_page' value.")

        validated.append(dict(chunk))

    return validated


def _validate_and_normalize_embeddings(embeddings: Any, expected_count: int) -> np.ndarray:
    """Validate 2D finite float32 embeddings matching `expected_count` and L2-normalize."""
    if embeddings is None:
        raise ValueError("Embeddings cannot be None.")

    try:
        raw_arr = np.asarray(embeddings)
    except Exception as exc:
        raise ValueError("Embeddings could not be converted to a numeric array.") from exc

    if raw_arr.ndim != 2:
        raise ValueError("Embeddings must be a 2D array.")

    if raw_arr.dtype.kind not in ("f", "i", "u"):
        raise ValueError("Embeddings must contain numeric values.")

    if raw_arr.shape[0] != expected_count:
        raise ValueError("Number of chunks and embeddings must match.")

    if raw_arr.shape[1] <= 0:
        raise ValueError("Embedding vector dimension must be greater than zero.")

    arr_f32 = np.ascontiguousarray(raw_arr, dtype=np.float32).copy()
    if arr_f32.ndim != 2 or arr_f32.dtype != np.float32:
        raise ValueError("Embeddings must be convertible to a 2D float32 array.")

    if not np.isfinite(arr_f32).all():
        raise ValueError("Embeddings must contain only finite values (no NaN or Inf).")

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(arr_f32)
    if not np.isfinite(arr_f32).all():
        raise ValueError("Normalized embeddings contain non-finite values.")

    return arr_f32


def _validate_single_filename(raw_name: Any, expected_name: str, field_name: str) -> str:
    if not isinstance(raw_name, str) or not raw_name or raw_name != raw_name.strip():
        raise ValueError(f"Manifest field '{field_name}' must be a valid filename.")
    if "\x00" in raw_name or "/" in raw_name or "\\" in raw_name or ".." in raw_name:
        raise ValueError(f"Unsafe path characters detected in manifest field '{field_name}'.")
    if raw_name != expected_name:
        raise ValueError(
            f"Manifest field '{field_name}' does not match expected generation filename."
        )
    return raw_name


def _validate_manifest_payload(
    manifest: Any,
    storage_abs: Path,
) -> tuple[dict[str, Any], Path, Path]:
    """Strictly validate manifest schema, types, counts, dimensions, and generation paths."""
    import document_manager

    if not isinstance(manifest, dict):
        raise ValueError("Index manifest JSON root must be an object.")

    schema_version = manifest.get("schema_version")
    if isinstance(schema_version, bool) or schema_version != INDEX_MANIFEST_VERSION:
        raise ValueError("Unsupported or invalid index manifest schema_version.")

    gen_id = manifest.get("generation_id")
    if not isinstance(gen_id, str) or not _GENERATION_ID_RE.fullmatch(gen_id):
        raise ValueError("Invalid generation_id in index manifest.")

    expected_faiss = f"index.{gen_id}.faiss"
    expected_chunks = f"chunks.{gen_id}.json"

    faiss_file = _validate_single_filename(manifest.get("faiss_file"), expected_faiss, "faiss_file")
    chunks_file = _validate_single_filename(manifest.get("chunks_file"), expected_chunks, "chunks_file")

    vector_count = manifest.get("vector_count")
    if isinstance(vector_count, bool) or not isinstance(vector_count, int) or vector_count <= 0:
        raise ValueError("Manifest vector_count must be a positive integer.")

    chunk_count = manifest.get("chunk_count")
    if isinstance(chunk_count, bool) or not isinstance(chunk_count, int) or chunk_count != vector_count:
        raise ValueError("Manifest chunk_count must match vector_count.")

    vector_dim = manifest.get("vector_dim")
    if isinstance(vector_dim, bool) or not isinstance(vector_dim, int) or vector_dim <= 0:
        raise ValueError("Manifest vector_dim must be a positive integer.")

    created_at = manifest.get("created_at")
    if not isinstance(created_at, str) or not created_at.strip():
        raise ValueError("Manifest created_at must be a non-empty timestamp string.")

    index_path = document_manager.resolve_managed_path(
        storage_abs / faiss_file,
        storage_abs,
        require_prefix=faiss_file,
    )
    chunks_path = document_manager.resolve_managed_path(
        storage_abs / chunks_file,
        storage_abs,
        require_prefix=chunks_file,
    )
    if index_path.name != faiss_file or chunks_path.name != chunks_file:
        raise ValueError("Resolved generation filenames do not match manifest.")

    return dict(manifest), index_path, chunks_path


def _write_faiss_index_atomically(
    index: Any,
    dest_path: Path,
    storage_abs: Path,
    *,
    require_prefix: str,
) -> Path:
    """Write a FAISS index via temporary file + containment revalidation + `os.replace`."""
    import document_manager

    safe_dest = document_manager.resolve_managed_path(
        dest_path,
        storage_abs,
        require_prefix=require_prefix,
    )
    if document_manager._is_link_or_junction(safe_dest) or (safe_dest.exists() and safe_dest.is_dir()):
        raise document_manager.PDFValidationError(
            "Destination FAISS path cannot be a directory, symbolic link, or junction."
        )

    tmp_path = document_manager.resolve_managed_path(
        storage_abs / f".{safe_dest.name}.{uuid.uuid4().hex[:8]}.tmp",
        storage_abs,
    )
    try:
        faiss.write_index(index, str(tmp_path))

        # Revalidate immediately before atomic replacement
        safe_dest = document_manager.resolve_managed_path(
            safe_dest,
            storage_abs,
            require_prefix=require_prefix,
        )
        if document_manager._is_link_or_junction(tmp_path):
            raise document_manager.PDFValidationError(
                "Temporary FAISS file cannot be a symbolic link or junction."
            )
        os.replace(tmp_path, safe_dest)
        document_manager._fsync_directory(storage_abs)
        return safe_dest
    except Exception:
        if tmp_path.exists() or document_manager._is_link_or_junction(tmp_path):
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _reopen_and_validate_generation(
    index_path: Path,
    chunks_path: Path,
    *,
    expected_count: int,
    expected_dim: int,
) -> tuple[Any, list[dict[str, Any]]]:
    """Reopen FAISS index and chunk JSON from disk and validate full consistency."""
    try:
        reopened_index = faiss.read_index(str(index_path))
    except Exception as exc:
        raise ValueError(f"Generated FAISS index could not be read: {index_path.name}") from exc

    if int(reopened_index.ntotal) != expected_count:
        raise ValueError("FAISS index vector count does not match expected chunk count.")

    if int(reopened_index.d) <= 0 or int(reopened_index.d) != expected_dim:
        raise ValueError("FAISS index vector dimension does not match expected dimension.")

    try:
        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Generated chunks file is unreadable or invalid JSON: {chunks_path.name}") from exc

    validated_chunks = _validate_chunks(raw_chunks)
    if len(validated_chunks) != expected_count:
        raise ValueError("FAISS index and chunks file are inconsistent.")

    return reopened_index, validated_chunks


# ==========================================
# 2. SAVE VECTOR DATABASE (GENERATION-BASED)
# ==========================================

def save_vector_database(
    chunks,
    embeddings,
    storage_dir=VECTOR_FOLDER,
    *,
    lease_check: Callable[[], None] | None = None,
    create_dir: bool = True,
):
    """
    Build and atomically publish an immutable generation-based FAISS index and
    chunks JSON, leaving any existing published generation untouched until the
    new `index_manifest.json` is atomically published.
    """
    import document_manager

    validated_chunks = _validate_chunks(chunks)
    norm_embeddings = _validate_and_normalize_embeddings(
        embeddings,
        expected_count=len(validated_chunks),
    )

    expected_count = len(validated_chunks)
    dimension = int(norm_embeddings.shape[1])

    storage_abs = _validate_storage_dir(storage_dir, create_dir=create_dir)

    # 1. Build FAISS index in memory and verify counts/dimensions
    index = faiss.IndexFlatIP(dimension)
    index.add(norm_embeddings)
    if int(index.ntotal) != expected_count:
        raise ValueError("FAISS index ntotal does not match chunk count.")
    if int(index.d) != dimension:
        raise ValueError("FAISS index dimension does not match embedding dimension.")

    # Generate immutable filenames for this new generation
    generation_id = _new_generation_id()
    faiss_filename = f"index.{generation_id}.faiss"
    chunks_filename = f"chunks.{generation_id}.json"

    faiss_path = document_manager.resolve_managed_path(
        storage_abs / faiss_filename,
        storage_abs,
        require_prefix=faiss_filename,
    )
    chunks_path = document_manager.resolve_managed_path(
        storage_abs / chunks_filename,
        storage_abs,
        require_prefix=chunks_filename,
    )
    manifest_path = document_manager.resolve_managed_path(
        storage_abs / INDEX_MANIFEST_FILENAME,
        storage_abs,
        require_prefix=INDEX_MANIFEST_FILENAME,
    )

    chunks_payload = json.dumps(validated_chunks, ensure_ascii=False, indent=4)
    manifest_payload = json.dumps(
        {
            "schema_version": INDEX_MANIFEST_VERSION,
            "generation_id": generation_id,
            "faiss_file": faiss_filename,
            "chunks_file": chunks_filename,
            "vector_count": int(index.ntotal),
            "vector_dim": dimension,
            "chunk_count": expected_count,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        ensure_ascii=False,
        indent=2,
    )

    manifest_published = False
    try:
        # 2. Write generation-specific FAISS file
        _write_faiss_index_atomically(
            index,
            faiss_path,
            storage_abs,
            require_prefix=faiss_filename,
        )

        # 3. Write generation-specific chunks JSON atomically
        document_manager.atomic_write_text(
            chunks_path,
            chunks_payload,
            allowed_dir=storage_abs,
            require_prefix=chunks_filename,
            create_dir=False,
        )

        # 4. Reopen and validate both before manifest publication
        _reopen_and_validate_generation(
            faiss_path,
            chunks_path,
            expected_count=expected_count,
            expected_dim=dimension,
        )

        # 5. Fence active lease before atomically publishing index_manifest.json
        if lease_check is not None:
            lease_check()

        document_manager.atomic_write_text(
            manifest_path,
            manifest_payload,
            allowed_dir=storage_abs,
            require_prefix=INDEX_MANIFEST_FILENAME,
            create_dir=False,
        )
        manifest_published = True
    except Exception:
        # Clean up only incomplete unreferenced artifacts from this aborted generation
        if not manifest_published:
            for orphan_path in (chunks_path, faiss_path):
                if (
                    orphan_path.exists()
                    and not document_manager._is_link_or_junction(orphan_path)
                ):
                    try:
                        orphan_path.unlink(missing_ok=True)
                    except OSError:
                        pass
        raise

    # 6. Invalidate stale cache entries for this storage directory after publication.
    # Intentionally preserve prior published generation files (`index.<old_gen>.faiss`,
    # `chunks.<old_gen>.json`): concurrent cross-process readers without reader leases
    # may still be opening or reading the superseded generation; full directory cleanup
    # reclaims all generations upon document deletion.
    invalidate_vector_database_cache(storage_abs)

    logger.info(
        "Vector database generation %s published (%s vectors, %s dims).",
        generation_id,
        index.ntotal,
        dimension,
    )


# ==========================================
# 3. LOAD VECTOR DATABASE
# ==========================================

def _load_vector_database_with_key(storage_dir=VECTOR_FOLDER):
    """
    Internal loader returning `(index, chunks, cache_key)` so retrieval helpers can
    reuse cached pre-tokenized lexical indexes tied to the loaded snapshot version.
    """
    import document_manager

    try:
        storage_abs = _validate_storage_dir(storage_dir, create_dir=False)
        resolved_dir = str(storage_abs.resolve(strict=False))

        manifest_path = document_manager.resolve_managed_path(
            storage_abs / INDEX_MANIFEST_FILENAME,
            storage_abs,
            require_prefix=INDEX_MANIFEST_FILENAME,
        )
    except Exception:
        invalidate_vector_database_cache(storage_dir)
        raise

    if manifest_path.exists():
        if not manifest_path.is_file():
            invalidate_vector_database_cache(storage_dir)
            raise ValueError("Index manifest path is not a regular file.")

        try:
            manifest_stat = manifest_path.stat()
            raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest, index_path, chunks_path = _validate_manifest_payload(
                raw_manifest,
                storage_abs,
            )
        except Exception as exc:
            invalidate_vector_database_cache(storage_dir)
            if isinstance(exc, ValueError):
                raise
            raise ValueError("Index manifest could not be read or parsed.") from exc

        if not index_path.exists() or not index_path.is_file():
            invalidate_vector_database_cache(storage_dir)
            raise FileNotFoundError(f"Generation FAISS index not found: {index_path.name}")

        if not chunks_path.exists() or not chunks_path.is_file():
            invalidate_vector_database_cache(storage_dir)
            raise FileNotFoundError(f"Generation chunks file not found: {chunks_path.name}")

        idx_stat = index_path.stat()
        chk_stat = chunks_path.stat()
        generation_id = manifest["generation_id"]
        cache_key = (
            resolved_dir,
            generation_id,
            int(manifest_stat.st_mtime_ns),
            int(manifest_stat.st_size),
            int(idx_stat.st_mtime_ns),
            int(idx_stat.st_size),
            int(chk_stat.st_mtime_ns),
            int(chk_stat.st_size),
        )

        with _VDB_CACHE_LOCK:
            cached = _VDB_CACHE.get(cache_key)
            if cached is not None:
                _VDB_CACHE.move_to_end(cache_key)
                if cache_key in _LEX_CORPUS_CACHE:
                    _LEX_CORPUS_CACHE.move_to_end(cache_key)
                cached_index, cached_chunks = cached
                return cached_index, [dict(c) for c in cached_chunks], cache_key

        try:
            index, validated_chunks = _reopen_and_validate_generation(
                index_path,
                chunks_path,
                expected_count=int(manifest["vector_count"]),
                expected_dim=int(manifest["vector_dim"]),
            )
        except Exception:
            invalidate_vector_database_cache(storage_dir)
            raise

    else:
        # Backward compatibility: read legacy index.faiss + chunks.json when no manifest exists
        try:
            index_path = document_manager.resolve_managed_path(
                storage_abs / "index.faiss",
                storage_abs,
                require_prefix="index.faiss",
            )
            chunks_path = document_manager.resolve_managed_path(
                storage_abs / "chunks.json",
                storage_abs,
                require_prefix="chunks.json",
            )
        except Exception:
            invalidate_vector_database_cache(storage_dir)
            raise

        if not index_path.exists() or not index_path.is_file():
            invalidate_vector_database_cache(storage_dir)
            raise FileNotFoundError(f"FAISS index not found: {index_path}")

        if not chunks_path.exists() or not chunks_path.is_file():
            invalidate_vector_database_cache(storage_dir)
            raise FileNotFoundError(f"Chunks file not found: {chunks_path}")

        idx_stat = index_path.stat()
        chk_stat = chunks_path.stat()
        cache_key = (
            resolved_dir,
            "__legacy__",
            0,
            0,
            int(idx_stat.st_mtime_ns),
            int(idx_stat.st_size),
            int(chk_stat.st_mtime_ns),
            int(chk_stat.st_size),
        )

        with _VDB_CACHE_LOCK:
            cached = _VDB_CACHE.get(cache_key)
            if cached is not None:
                _VDB_CACHE.move_to_end(cache_key)
                if cache_key in _LEX_CORPUS_CACHE:
                    _LEX_CORPUS_CACHE.move_to_end(cache_key)
                cached_index, cached_chunks = cached
                return cached_index, [dict(c) for c in cached_chunks], cache_key

        try:
            index = faiss.read_index(str(index_path))
        except Exception as exc:
            invalidate_vector_database_cache(storage_dir)
            raise ValueError(f"FAISS index could not be read: {index_path.name}") from exc

        try:
            raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            invalidate_vector_database_cache(storage_dir)
            raise ValueError("Chunks file is unreadable or invalid JSON.") from exc

        try:
            validated_chunks = _validate_chunks(raw_chunks)
            if int(index.d) <= 0 or int(index.ntotal) != len(validated_chunks):
                raise ValueError("FAISS index and chunks file are inconsistent.")
        except Exception:
            invalidate_vector_database_cache(storage_dir)
            raise

    immutable_chunks = tuple(dict(c) for c in validated_chunks)

    with _VDB_CACHE_LOCK:
        # Remove older versions for this same storage_dir so rebuilt files don't linger
        for old_k in [k for k in _VDB_CACHE if k[0] == resolved_dir]:
            _VDB_CACHE.pop(old_k, None)
            _LEX_CORPUS_CACHE.pop(old_k, None)
        _VDB_CACHE[cache_key] = (index, immutable_chunks)
        while len(_VDB_CACHE) > _VDB_CACHE_MAX_ENTRIES:
            evicted_k, _ = _VDB_CACHE.popitem(last=False)
            _LEX_CORPUS_CACHE.pop(evicted_k, None)

    return index, [dict(c) for c in immutable_chunks], cache_key


def load_vector_database(storage_dir=VECTOR_FOLDER):
    """
    Load the saved FAISS index and chunks using read-only generation manifest verification
    (or legacy `index.faiss` + `chunks.json` fallback), returning `(index, chunks)`.
    """
    index, chunks, _ = _load_vector_database_with_key(storage_dir)
    return index, chunks


_DEFAULT_LOAD_VECTOR_DATABASE = load_vector_database


_LEXICAL_STOPWORDS = frozenset(
    {
        "a", "about", "above", "across", "after", "all", "along", "also", "an", "and",
        "any", "are", "as", "at", "be", "because", "been", "being", "between", "both",
        "but", "by", "can", "come", "connected", "could", "describe", "detail", "detailed",
        "did", "different", "discuss", "do", "document", "does", "done", "during", "each",
        "explain", "file", "find", "for", "from", "full", "further", "give", "had", "has",
        "have", "having", "he", "her", "here", "his", "how", "i", "if", "in", "include",
        "including", "into", "is", "it", "its", "just", "key", "list", "main", "major",
        "many", "me", "more", "most", "much", "my", "no", "not", "of", "on", "only", "or",
        "other", "our", "out", "outline", "over", "own", "page", "pages", "pdf", "please",
        "primary", "related", "report", "same", "section", "sections", "she", "should",
        "show", "so", "some", "such", "summarize", "summary", "tell", "than", "that",
        "the", "their", "them", "then", "there", "these", "they", "this", "those",
        "through", "to", "under", "until", "up", "use", "used", "using", "very", "was",
        "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why",
        "will", "with", "within", "without", "work", "works", "would", "you", "your",
    }
)


_PROSE_SINGLE_CHAR_STOPWORDS = frozenset({"a", "i"})
_MATH_SYMBOLS = frozenset("∑∫∏√≤≥≠≈∈∉∀∃∇∂±×÷∞παβγδεθλμστωΔΣΩΦΨ→⇒⇔")
_CONTRACTION_TAIL_RE = re.compile(
    r"(?<=[A-Za-z0-9])['’](?:s|t|m|d|re|ve|ll)\b",
    flags=re.IGNORECASE,
)
_LEX_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])--?[A-Za-z][A-Za-z0-9_-]*"
    r"|[A-Za-z0-9]+(?:(?:[._:/-]|::)[A-Za-z0-9]+)*"
    r"|[∑∫∏√≤≥≠≈∈∉∀∃∇∂±×÷∞παβγδεθλμστωΔΣΩΦΨ→⇒⇔]"
)
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_OPTIONAL_CHUNK_META_KEYS = ("chunk_index", "section_heading", "content_type", "printed_page")


def _singularize_token(token: str) -> str:
    if len(token) < 4 or not token.isalpha():
        return token
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("es") and not token.endswith(("ses", "xes", "zes", "ches", "shes")):
        return token[:-1]
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _split_camel_subterms(raw_token: str) -> list[str]:
    """Split camelCase / PascalCase identifiers without losing alphanumeric sequences."""
    if not _CAMEL_BOUNDARY_RE.search(raw_token):
        return []
    spaced = _CAMEL_BOUNDARY_RE.sub(" ", raw_token)
    parts: list[str] = []
    for p in spaced.split():
        low = p.lower()
        if low and low not in _LEXICAL_STOPWORDS and low not in _PROSE_SINGLE_CHAR_STOPWORDS:
            parts.append(low)
    return parts


def _is_technical_identifier(raw_tok: str, cleaned_low: str) -> bool:
    """Identify code/version/protocol/numeric-section identifiers needing high lexical precision."""
    if not cleaned_low:
        return False
    if cleaned_low.startswith("-"):
        return True
    if "_" in cleaned_low or "/" in cleaned_low or "::" in cleaned_low:
        return True
    if "." in cleaned_low and any(c.isdigit() for c in cleaned_low):
        return True
    if "." in cleaned_low:
        return True
    if _CAMEL_BOUNDARY_RE.search(raw_tok):
        return True
    if "-" in raw_tok:
        # Hyphenated technical identifiers (SHA-256, UTF-8, TCP-IP, x86-64), not ordinary English words
        if any(c.isdigit() for c in raw_tok):
            return True
        if any(len(seg) >= 2 and seg.isupper() for seg in raw_tok.split("-")):
            return True
    return False


def _expand_token_variants(raw_tok: str, *, include_singular: bool = True) -> tuple[str, list[str], bool]:
    """
    Normalize a raw lexical token into `(canonical_token, sub_variants, is_identifier)`.
    Handles CLI flags, snake_case, camelCase, dotted versions/sections, HTTP/2, SHA-256,
    math symbols, and meaningful single-character variables.
    """
    if len(raw_tok) == 1 and raw_tok in _MATH_SYMBOLS:
        return raw_tok, [raw_tok], False

    raw_stripped = raw_tok.strip("._:/")
    # Keep leading '-' / '--' for CLI flags while stripping trailing punctuation
    while raw_stripped.endswith("-"):
        raw_stripped = raw_stripped[:-1]
    if not raw_stripped:
        return "", [], False

    cleaned = raw_stripped.lower()
    if len(cleaned) == 1 and cleaned in _PROSE_SINGLE_CHAR_STOPWORDS:
        return "", [], False
    if cleaned in _LEXICAL_STOPWORDS:
        return "", [], False

    is_ident = _is_technical_identifier(raw_stripped, cleaned)
    variants: list[str] = [cleaned]

    if cleaned.startswith("-"):
        bare_flag = cleaned.lstrip("-")
        if bare_flag and bare_flag not in _LEXICAL_STOPWORDS:
            variants.append(bare_flag)
            for piece in re.split(r"[-_]+", bare_flag):
                if piece and piece not in _LEXICAL_STOPWORDS and not (len(piece) == 1 and piece in _PROSE_SINGLE_CHAR_STOPWORDS):
                    variants.append(piece)
        return cleaned, variants, True

    # Support version query "1.2.3" matching "v1.2.3" cleanly
    if re.match(r"^v\d+(?:\.\d+)+$", cleaned):
        variants.append(cleaned[1:])

    if any(sep in cleaned for sep in ("_", "-", ".", "/", "::")):
        raw_pieces = re.split(r"([._:/-]+)", raw_stripped)
        for piece in raw_pieces:
            if not piece or re.fullmatch(r"[._:/-]+", piece):
                continue
            p_low = piece.lower()
            if p_low in _LEXICAL_STOPWORDS or (len(p_low) == 1 and p_low in _PROSE_SINGLE_CHAR_STOPWORDS):
                continue
            variants.append(p_low)
            for camel_sub in _split_camel_subterms(piece):
                variants.append(camel_sub)
            if include_singular:
                stem = _singularize_token(p_low)
                if stem != p_low and stem not in _LEXICAL_STOPWORDS:
                    variants.append(stem)
    else:
        for camel_sub in _split_camel_subterms(raw_stripped):
            variants.append(camel_sub)
            if include_singular:
                stem = _singularize_token(camel_sub)
                if stem != camel_sub and stem not in _LEXICAL_STOPWORDS:
                    variants.append(stem)
        if include_singular and not is_ident:
            stem = _singularize_token(cleaned)
            if stem != cleaned and stem not in _LEXICAL_STOPWORDS:
                variants.append(stem)

    # Deduplicate variants preserving order
    dedup_variants: list[str] = []
    seen_v: set[str] = set()
    for v in variants:
        if v and v not in seen_v:
            seen_v.add(v)
            dedup_variants.append(v)

    return cleaned, dedup_variants, is_ident


def _tokenize_lexical(text: str, *, keep_identifiers: bool = True) -> list[str]:
    """
    Tokenize text cleanly for domain/identifier lexical matching:
    preserves snake_case, camelCase splits, SHA-256, v1.2.3, HTTP/2, 4.1, CLI flags,
    mathematical symbols, and meaningful single-character tokens.
    """
    preprocessed = _CONTRACTION_TAIL_RE.sub("", text or "")
    raw_tokens = _LEX_TOKEN_RE.findall(preprocessed)
    out: list[str] = []
    for raw in raw_tokens:
        cleaned, variants, _ = _expand_token_variants(raw, include_singular=True)
        if not cleaned:
            continue
        for v in variants:
            if not keep_identifiers and v == cleaned and len(variants) > 1:
                continue
            out.append(v)
    return out


_PAGE_LOCATOR_RE = re.compile(
    r"\b(?:(?:on|in|from|at|of)\s+)?(?:pages?|pp\.?|pg\.?|p\.)\s*\d+"
    r"(?:\s*(?:,\s*(?:and\s+)?|and|to|[–\-])\s*\d+)*\b",
    flags=re.IGNORECASE,
)
_TOC_DOT_LEADER_RE = re.compile(r"\.{5,}\s*\d+")


def _extract_query_terms(text: str) -> tuple[list[str], set[str], list[str]]:
    """
    Return `(unique_terms, exact_identifiers, bigrams)` for a query string.
    Strips explicit page-number locators (`page 20`, `pages 19 and 20`) so page
    references match chunk `page` metadata rather than TOC/test-case numbers in text.
    """
    cleaned_input = _PAGE_LOCATOR_RE.sub(" ", text or "")
    preprocessed = _CONTRACTION_TAIL_RE.sub("", cleaned_input)
    raw_tokens = _LEX_TOKEN_RE.findall(preprocessed)
    ordered_terms: list[str] = []
    seen_terms: set[str] = set()
    identifiers: set[str] = set()
    filtered_seq: list[str] = []

    for raw in raw_tokens:
        cleaned, variants, is_ident = _expand_token_variants(raw, include_singular=True)
        if not cleaned:
            continue
        filtered_seq.append(cleaned)
        if is_ident:
            identifiers.add(cleaned)
        for tok in variants:
            if tok and tok not in seen_terms:
                seen_terms.add(tok)
                ordered_terms.append(tok)

    bigrams: list[str] = []
    for i in range(len(filtered_seq) - 1):
        bg = f"{filtered_seq[i]} {filtered_seq[i + 1]}"
        if bg not in bigrams:
            bigrams.append(bg)

    return ordered_terms, identifiers, bigrams


def _is_toc_like_chunk(text: str) -> bool:
    """Detect Table-of-Contents / Chapter-listing index pages with dot leaders."""
    low = (text or "").lower()
    if "table of contents" in low or "details of chapters" in low or "list of figures" in low:
        return True
    return len(_TOC_DOT_LEADER_RE.findall(low)) >= 2


def _build_corpus_lexical_index(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Precompute lowercase text, token sets, inverted postings, and TOC flags for `chunks`."""
    chunk_token_sets: list[frozenset[str]] = []
    chunk_lower_texts: list[str] = []
    postings: dict[str, list[int]] = {}
    toc_flags: list[bool] = []

    for idx, chunk in enumerate(chunks):
        raw_text = str(chunk.get("text") or "")
        low = raw_text.lower()
        heading = str(chunk.get("section_heading") or "").strip()
        searchable = f"{heading}\n{raw_text}" if (heading and heading.lower() not in low) else raw_text
        tok_set = frozenset(_tokenize_lexical(searchable, keep_identifiers=True))
        chunk_lower_texts.append(low)
        chunk_token_sets.append(tok_set)
        toc_flags.append(_is_toc_like_chunk(low))
        for tok in tok_set:
            postings.setdefault(tok, []).append(idx)

    frozen_postings = {tok: tuple(idxs) for tok, idxs in postings.items()}
    return {
        "n_chunks": len(chunks),
        "chunk_token_sets": chunk_token_sets,
        "chunk_lower_texts": chunk_lower_texts,
        "postings": frozen_postings,
        "toc_flags": toc_flags,
    }


def _get_corpus_lexical_index(
    chunks: list[dict[str, Any]],
    cache_key: tuple[Any, ...] | None = None,
) -> dict[str, Any]:
    """Fetch precomputed lexical corpus index from cache for `cache_key`, or build it."""
    if cache_key is not None:
        with _VDB_CACHE_LOCK:
            cached = _LEX_CORPUS_CACHE.get(cache_key)
            if cached is not None and cached.get("n_chunks") == len(chunks):
                _LEX_CORPUS_CACHE.move_to_end(cache_key)
                return cached

    built = _build_corpus_lexical_index(chunks)
    if cache_key is not None:
        with _VDB_CACHE_LOCK:
            _LEX_CORPUS_CACHE[cache_key] = built
            _LEX_CORPUS_CACHE.move_to_end(cache_key)
            while len(_LEX_CORPUS_CACHE) > _VDB_CACHE_MAX_ENTRIES:
                _LEX_CORPUS_CACHE.popitem(last=False)
    return built


def _compute_query_idf_scores(
    chunks: list[dict[str, Any]],
    query_terms: list[str],
    identifiers: set[str],
    *,
    corpus_index: dict[str, Any] | None = None,
) -> tuple[dict[str, float], list[frozenset[str]], list[str]]:
    """
    Compute document-frequency-aware IDF weights using precomputed corpus postings.
    Exact technical identifiers get strong precision weight while split sub-parts
    carry reduced weight so generic subwords don't drown exact matches.
    """
    c_idx = corpus_index if corpus_index is not None else _build_corpus_lexical_index(chunks)
    n_chunks = max(1, int(c_idx["n_chunks"]))
    postings = c_idx["postings"]

    sub_parts: set[str] = set()
    for ident in identifiers:
        _, ident_variants, _ = _expand_token_variants(ident, include_singular=True)
        for v in ident_variants:
            if v != ident and v not in identifiers:
                sub_parts.add(v)

    idf_map: dict[str, float] = {}
    for t in query_terms:
        df_val = len(postings.get(t, ()))
        weight = math.log((n_chunks + 1.0) / (df_val + 1.0)) + 1.0
        if t in identifiers:
            weight *= 2.0
        elif t in _MATH_SYMBOLS:
            weight *= 1.5
        elif t in sub_parts and t not in identifiers:
            weight *= 0.35
        idf_map[t] = weight

    return idf_map, c_idx["chunk_token_sets"], c_idx["chunk_lower_texts"]


def _score_chunk_lexical(
    chunk_idx: int,
    query_terms: list[str],
    bigrams: list[str],
    idf_map: dict[str, float],
    chunk_token_sets: list[frozenset[str]] | list[set[str]],
    chunk_lower_texts: list[str],
    *,
    penalize_toc: bool = True,
    toc_flags: list[bool] | None = None,
) -> float:
    if not query_terms:
        return 0.0
    total_weight = sum(idf_map[t] for t in query_terms)
    if total_weight <= 0.0:
        return 0.0

    toks = chunk_token_sets[chunk_idx]
    matched_weight = sum(idf_map[t] for t in query_terms if t in toks)
    coverage = matched_weight / total_weight

    phrase_bonus = 0.0
    low = chunk_lower_texts[chunk_idx]
    if bigrams:
        phrase_hits = sum(1 for bg in bigrams if bg in low)
        if phrase_hits > 0:
            phrase_bonus = min(0.18, 0.08 * phrase_hits)

    score = min(1.0, coverage + phrase_bonus)
    is_toc = toc_flags[chunk_idx] if toc_flags is not None else _is_toc_like_chunk(low)
    if penalize_toc and is_toc:
        score *= 0.35
    return score


def _collect_lexical_candidate_indices(
    corpus_index: dict[str, Any],
    query_terms: list[str],
    identifiers: set[str],
    idf_map: dict[str, float],
    *,
    max_candidates: int = 120,
    penalize_toc: bool = True,
) -> set[int]:
    """
    Use cached inverted postings to pull top lexical and exact-identifier candidates
    from the entire corpus so rare matches beyond FAISS top-200 are never blind spots.
    """
    if not query_terms or max_candidates <= 0:
        return set()
    postings = corpus_index["postings"]
    toc_flags = corpus_index["toc_flags"]
    n_chunks = max(1, int(corpus_index["n_chunks"]))

    scores_by_idx: dict[int, float] = {}
    exact_ident_hits: set[int] = set()
    max_df_cutoff = max(250, int(n_chunks * 0.70))

    for t in query_terms:
        idxs = postings.get(t)
        if not idxs:
            continue
        is_exact = t in identifiers
        if not is_exact and len(idxs) > max_df_cutoff:
            continue
        w = float(idf_map.get(t, 1.0))
        for idx in idxs:
            if is_exact:
                exact_ident_hits.add(idx)
            scores_by_idx[idx] = scores_by_idx.get(idx, 0.0) + w

    if not scores_by_idx:
        return set()

    if penalize_toc:
        for idx in list(scores_by_idx):
            if toc_flags[idx]:
                scores_by_idx[idx] *= 0.35

    ranked = sorted(scores_by_idx.items(), key=lambda kv: (-kv[1], kv[0]))
    chosen = {idx for idx, _ in ranked[:max_candidates]}
    if exact_ident_hits:
        ranked_idents = sorted(exact_ident_hits, key=lambda idx: (-scores_by_idx.get(idx, 0.0), idx))
        chosen.update(ranked_idents[: max(max_candidates, 64)])
    return chosen


def _dense_cosine_for_chunk(index: Any, query_vecs: np.ndarray, chunk_idx: int) -> np.ndarray | float:
    """Compute exact inner-product cosine similarity for a chunk missed by top-k FAISS."""
    vec = np.asarray(index.reconstruct(int(chunk_idx)), dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0 and abs(norm - 1.0) > 1e-4:
        vec = vec / norm
    if query_vecs.ndim == 1:
        return float(np.dot(query_vecs, vec))
    return query_vecs @ vec


def _format_chunk_result(chunk: dict[str, Any], score: float) -> dict[str, Any]:
    """Build standard search output dict preserving the public `page`/`text`/`score` interface."""
    return {
        "page": int(chunk["page"]),
        "text": chunk["text"],
        "score": float(score),
    }


def _fetch_corpus_for_search(storage_dir: str | Path) -> tuple[Any, list[dict[str, Any]], tuple[Any, ...] | None]:
    """Load vector index and chunks, reusing cached lexical key unless `load_vector_database` is mocked."""
    if load_vector_database is _DEFAULT_LOAD_VECTOR_DATABASE:
        return _load_vector_database_with_key(storage_dir)
    index, chunks = load_vector_database(storage_dir)
    return index, chunks, None


def _blend_hybrid_score(
    dense_score: float,
    lex_score: float,
    *,
    use_lexical: bool,
) -> float:
    """
    Combine normalized FAISS cosine similarity with IDF-weighted lexical overlap.
    Preserves strong semantic paraphrases when `lex_score == 0` while allowing
    strong lexical/identifier matches to boost or rescue exact technical chunks.
    """
    d = max(0.0, float(dense_score))
    if d >= 0.995:
        return min(1.0, d)
    if not use_lexical:
        return min(1.0, d)
    l = max(0.0, min(1.0, float(lex_score)))
    semantic_anchor = 0.85 * d
    hybrid = (0.58 * d) + (0.42 * l) + (0.14 * min(d, l))
    return min(1.0, max(semantic_anchor, hybrid))


def _apply_neighbor_continuity_boost(
    pool_by_idx: dict[int, dict[str, Any]],
    chunks: list[dict[str, Any]],
    score_key: str = "full_score",
    dense_key: str = "full_dense",
) -> None:
    """
    Gently pull lower-scoring continuation chunks closer to an adjacent high-scoring
    neighbor on the same/adjacent page without inflating already-high anchor scores.
    """
    if len(pool_by_idx) < 2:
        return
    base_scores = {idx: float(item[score_key]) for idx, item in pool_by_idx.items()}
    for idx, item in pool_by_idx.items():
        base_score = base_scores[idx]
        if float(item.get(dense_key, 0.0)) < 0.15 and base_score < 0.15:
            continue
        cur_page = int(chunks[idx]["page"])
        best_nb = 0.0
        for offset in (-1, 1):
            nb_idx = idx + offset
            if nb_idx in base_scores:
                nb_page = int(chunks[nb_idx]["page"])
                if abs(nb_page - cur_page) <= 1 and base_scores[nb_idx] >= 0.30:
                    best_nb = max(best_nb, base_scores[nb_idx])
        if best_nb > base_score:
            boosted = min(best_nb - 0.01, base_score + 0.25 * (best_nb - base_score) + 0.08 * best_nb)
            if boosted > base_score:
                item[score_key] = min(0.99, boosted)


# ==========================================
# 4. SEARCH SIMILAR CHUNKS
# ==========================================

def search_similar_chunks(
    question,
    top_k=3,
    storage_dir=VECTOR_FOLDER
):
    """
    Find relevant PDF chunks using hybrid FAISS semantic + cached IDF-weighted lexical search.
    Searches only the selected document database.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    index, chunks, cache_key = _fetch_corpus_for_search(storage_dir)

    if index.ntotal == 0:
        return []

    emb_model = get_embedding_model()
    query_embedding = emb_model.encode(
        [question],
        convert_to_numpy=True
    )
    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )
    faiss.normalize_L2(query_embedding)

    cand_k = min(max(int(top_k) * 30, 200), index.ntotal)
    scores, indices = index.search(
        query_embedding,
        cand_k
    )

    corpus_index = _get_corpus_lexical_index(chunks, cache_key=cache_key)
    query_terms, identifiers, bigrams = _extract_query_terms(question)
    penalize_toc = not any(
        tok in (question or "").lower()
        for tok in ("table of contents", "details of chapters", "list of figures", "toc")
    )
    idf_map, chunk_token_sets, chunk_lower_texts = _compute_query_idf_scores(
        chunks,
        query_terms,
        identifiers,
        corpus_index=corpus_index,
    )
    toc_flags = corpus_index["toc_flags"]

    dense_by_idx: dict[int, float] = {}
    for dense_sc, idx in zip(scores[0], indices[0]):
        if idx != -1:
            dense_by_idx[int(idx)] = float(dense_sc)

    # Pull full-corpus lexical / exact-identifier candidates so rare matches outside top-k dense are included
    lex_candidate_idxs = _collect_lexical_candidate_indices(
        corpus_index,
        query_terms,
        identifiers,
        idf_map,
        max_candidates=max(int(top_k) * 20, 120),
        penalize_toc=penalize_toc,
    )
    for extra_idx in lex_candidate_idxs:
        if extra_idx not in dense_by_idx:
            dense_by_idx[extra_idx] = float(_dense_cosine_for_chunk(index, query_embedding[0], extra_idx))

    candidates = []
    for i, raw_dense in dense_by_idx.items():
        lex_sc = _score_chunk_lexical(
            i,
            query_terms,
            bigrams,
            idf_map,
            chunk_token_sets,
            chunk_lower_texts,
            penalize_toc=penalize_toc,
            toc_flags=toc_flags,
        )
        adj_dense = float(raw_dense)
        if penalize_toc and toc_flags[i]:
            adj_dense *= 0.55
        candidates.append(
            {
                "idx": i,
                "chunk": chunks[i],
                "dense": adj_dense,
                "lex": lex_sc,
            }
        )

    use_lexical = any(c["lex"] >= 0.15 for c in candidates)
    pool_by_idx = {c["idx"]: c for c in candidates}
    for c in candidates:
        c["score"] = _blend_hybrid_score(c["dense"], c["lex"], use_lexical=use_lexical)
    if use_lexical:
        _apply_neighbor_continuity_boost(
            pool_by_idx,
            chunks,
            score_key="score",
            dense_key="dense",
        )

    candidates.sort(key=lambda item: (item["score"], item["dense"]), reverse=True)

    return [_format_chunk_result(c["chunk"], c["score"]) for c in candidates[:top_k]]


def search_diverse_focused_chunks(
    question: str,
    concepts: list[str],
    top_k: int = 4,
    storage_dir: str = VECTOR_FOLDER,
) -> list[dict]:
    """
    Relevance-preserving hybrid multi-concept retrieval for focused questions
    mentioning distinct entities or concepts.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    clean_concepts = [c.strip() for c in concepts if c and c.strip()]
    if len(clean_concepts) < 2:
        return search_similar_chunks(question, top_k=top_k, storage_dir=storage_dir)

    index, chunks, cache_key = _fetch_corpus_for_search(storage_dir)
    if index.ntotal == 0:
        return []

    queries = [question.strip()] + clean_concepts
    emb_model = get_embedding_model()
    embeddings = emb_model.encode(queries, convert_to_numpy=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    faiss.normalize_L2(embeddings)

    cand_k = min(max(top_k * 30, 200), index.ntotal)
    scores_mat, indices_mat = index.search(embeddings, cand_k)

    corpus_index = _get_corpus_lexical_index(chunks, cache_key=cache_key)
    full_terms, full_ids, full_bigrams = _extract_query_terms(question)
    penalize_toc = not any(
        tok in (question or "").lower()
        for tok in ("table of contents", "details of chapters", "list of figures", "toc")
    )
    full_idf, chunk_token_sets, chunk_lower_texts = _compute_query_idf_scores(
        chunks,
        full_terms,
        full_ids,
        corpus_index=corpus_index,
    )
    toc_flags = corpus_index["toc_flags"]

    concept_lex_specs = []
    lex_candidate_idxs = _collect_lexical_candidate_indices(
        corpus_index,
        full_terms,
        full_ids,
        full_idf,
        max_candidates=max(top_k * 20, 100),
        penalize_toc=penalize_toc,
    )
    for c_text in clean_concepts:
        c_terms, c_ids, c_bigrams = _extract_query_terms(c_text)
        c_idf, _, _ = _compute_query_idf_scores(
            chunks,
            c_terms,
            c_ids,
            corpus_index=corpus_index,
        )
        concept_lex_specs.append((c_terms, c_bigrams, c_idf))
        lex_candidate_idxs.update(
            _collect_lexical_candidate_indices(
                corpus_index,
                c_terms,
                c_ids,
                c_idf,
                max_candidates=max(top_k * 12, 48),
                penalize_toc=penalize_toc,
            )
        )

    def _new_pool_entry(chunk_idx: int) -> dict[str, Any]:
        return {
            "idx": chunk_idx,
            "chunk": chunks[chunk_idx],
            "page": chunks[chunk_idx]["page"],
            "text": chunks[chunk_idx]["text"],
            "full_dense": 0.0,
            "concept_dense": [0.0] * len(clean_concepts),
            "full_lex": _score_chunk_lexical(
                chunk_idx,
                full_terms,
                full_bigrams,
                full_idf,
                chunk_token_sets,
                chunk_lower_texts,
                penalize_toc=penalize_toc,
                toc_flags=toc_flags,
            ),
            "concept_lex": [
                _score_chunk_lexical(
                    chunk_idx,
                    c_terms,
                    c_bigrams,
                    c_idf,
                    chunk_token_sets,
                    chunk_lower_texts,
                    penalize_toc=penalize_toc,
                    toc_flags=toc_flags,
                )
                for c_terms, c_bigrams, c_idf in concept_lex_specs
            ],
        }

    pool: dict[int, dict[str, Any]] = {}
    for row_idx, (row_scores, row_indices) in enumerate(zip(scores_mat, indices_mat)):
        for sc, idx in zip(row_scores, row_indices):
            if idx == -1:
                continue
            i = int(idx)
            sc_f = float(sc)
            if penalize_toc and toc_flags[i]:
                sc_f *= 0.55
            entry = pool.get(i)
            if entry is None:
                entry = _new_pool_entry(i)
                pool[i] = entry
            if row_idx == 0:
                if sc_f > entry["full_dense"]:
                    entry["full_dense"] = sc_f
            else:
                c_pos = row_idx - 1
                if sc_f > entry["concept_dense"][c_pos]:
                    entry["concept_dense"][c_pos] = sc_f

    # Inject any full-corpus lexical/identifier hits missed by FAISS top-k and compute exact dense scores
    missing_lex_idxs = [idx for idx in lex_candidate_idxs if idx not in pool]
    if missing_lex_idxs:
        for idx in missing_lex_idxs:
            cos_vec = np.asarray(_dense_cosine_for_chunk(index, embeddings, idx), dtype=np.float32)
            if penalize_toc and toc_flags[idx]:
                cos_vec = cos_vec * 0.55
            entry = _new_pool_entry(idx)
            entry["full_dense"] = float(cos_vec[0])
            entry["concept_dense"] = [float(v) for v in cos_vec[1:]]
            pool[idx] = entry

    if not pool:
        return []

    candidates = list(pool.values())
    use_full_lex = any(c["full_lex"] >= 0.15 for c in candidates)
    use_concept_lex = [
        any(c["concept_lex"][i] >= 0.15 for c in candidates)
        for i in range(len(clean_concepts))
    ]
    max_concept_scores: list[float] = [0.0] * len(clean_concepts)

    for c in candidates:
        c["full_score"] = _blend_hybrid_score(
            c["full_dense"],
            c["full_lex"],
            use_lexical=use_full_lex,
        )
        c_scores = []
        for i in range(len(clean_concepts)):
            blended = _blend_hybrid_score(
                c["concept_dense"][i],
                c["concept_lex"][i],
                use_lexical=use_concept_lex[i],
            )
            c_scores.append(blended)
            if blended > max_concept_scores[i]:
                max_concept_scores[i] = blended
        c["concept_scores"] = c_scores

    if use_full_lex:
        _apply_neighbor_continuity_boost(
            pool,
            chunks,
            score_key="full_score",
            dense_key="full_dense",
        )

    max_full = max(c["full_score"] for c in candidates)
    full_floor = max(0.22, max_full * 0.60)

    relevant = [
        c for c in candidates
        if c["full_score"] >= full_floor
        or any(
            c["concept_scores"][i] >= max(0.32, max_concept_scores[i] * 0.78)
            and c["full_score"] >= max(0.18, max_full * 0.50)
            for i in range(len(clean_concepts))
        )
    ]
    if not relevant:
        relevant = candidates

    selected: list[dict] = []
    selected_texts: list[str] = []
    covered_concepts: set[int] = set()

    while len(selected) < top_k:
        best_cand = None
        best_utility = -1e9
        for cand in relevant:
            if any(s["page"] == cand["page"] and s["text"] == cand["text"] for s in selected):
                continue
            if _is_overlapping_chunk(cand["text"], selected_texts):
                continue

            uncovered_bonus = 0.0
            for c_idx in range(len(clean_concepts)):
                if c_idx in covered_concepts:
                    continue
                c_score = cand["concept_scores"][c_idx]
                c_floor = max(0.32, max_concept_scores[c_idx] * 0.78)
                if c_score >= c_floor:
                    uncovered_bonus = max(uncovered_bonus, 0.14 + 0.10 * (c_score - c_floor))

            utility = cand["full_score"] + uncovered_bonus
            if utility > best_utility:
                best_utility = utility
                best_cand = cand

        if best_cand is None:
            break

        for c_idx in range(len(clean_concepts)):
            c_floor = max(0.32, max_concept_scores[c_idx] * 0.78)
            other_scores = [best_cand["concept_scores"][j] for j in range(len(clean_concepts)) if j != c_idx]
            margin_ok = best_cand["concept_scores"][c_idx] >= (max(other_scores) - 0.025 if other_scores else 0.0)
            if best_cand["concept_scores"][c_idx] >= c_floor and margin_ok:
                covered_concepts.add(c_idx)

        selected.append(_format_chunk_result(best_cand["chunk"], best_cand["full_score"]))
        selected_texts.append(best_cand["text"])

    if len(selected) < top_k:
        for cand in sorted(relevant, key=lambda c: c["full_score"], reverse=True):
            if len(selected) >= top_k:
                break
            if any(s["page"] == cand["page"] and s["text"] == cand["text"] for s in selected):
                continue
            selected.append(_format_chunk_result(cand["chunk"], cand["full_score"]))

    return selected


def search_chunks_for_pages(
    pages: list[int],
    question: str = "",
    storage_dir: str = VECTOR_FOLDER,
    *,
    max_chunks_per_page: int = 4,
) -> list[dict[str, Any]]:
    """
    Directly retrieve chunks belonging to explicitly requested PDF `pages`
    from the tenant/document-isolated FAISS chunk store, preserving document order
    and assigning valid semantic/lexical similarity scores.
    """
    target_pages = {int(p) for p in pages if isinstance(p, int) and p >= 1}
    if not target_pages:
        return []

    index, chunks, cache_key = _fetch_corpus_for_search(storage_dir)
    if not chunks or index.ntotal == 0:
        return []

    matched_by_page: dict[int, list[int]] = {}
    for i, c in enumerate(chunks):
        p = int(c["page"])
        if p in target_pages:
            matched_by_page.setdefault(p, []).append(i)
    if not matched_by_page:
        return []

    matched_indices = [i for p in sorted(matched_by_page) for i in matched_by_page[p]]
    dense_by_idx: dict[int, float] = {}
    lex_by_idx: dict[int, float] = {}
    clean_q = (question or "").strip()
    if clean_q:
        emb_model = get_embedding_model()
        qvec = np.asarray(emb_model.encode([clean_q], convert_to_numpy=True), dtype=np.float32)
        faiss.normalize_L2(qvec)
        d_scores, d_indices = index.search(qvec, index.ntotal)
        for sc, idx in zip(d_scores[0], d_indices[0]):
            if idx != -1:
                dense_by_idx[int(idx)] = float(sc)

        corpus_index = _get_corpus_lexical_index(chunks, cache_key=cache_key)
        q_terms, q_ids, q_bigrams = _extract_query_terms(clean_q)
        idf_map, token_sets, lower_texts = _compute_query_idf_scores(
            chunks, q_terms, q_ids, corpus_index=corpus_index
        )
        toc_flags = corpus_index["toc_flags"]
        for i in matched_indices:
            lex_by_idx[i] = _score_chunk_lexical(
                i, q_terms, q_bigrams, idf_map, token_sets, lower_texts,
                penalize_toc=False, toc_flags=toc_flags,
            )

    use_lexical = bool(lex_by_idx and any(val >= 0.15 for val in lex_by_idx.values()))
    scored_by_idx: dict[int, tuple[float, float]] = {}
    for i in matched_indices:
        d = max(0.0, dense_by_idx.get(i, 0.0))
        l = lex_by_idx.get(i, 0.0)
        blended = _blend_hybrid_score(d, l, use_lexical=use_lexical and l > 0.0)
        scored_by_idx[i] = (float(min(1.0, max(0.0, blended))), d)

    chosen_indices: list[int] = []
    for p in sorted(matched_by_page):
        page_idxs = matched_by_page[p]
        if len(page_idxs) > max_chunks_per_page and clean_q:
            top_idxs = sorted(
                page_idxs,
                key=lambda idx: (-scored_by_idx[idx][0], -scored_by_idx[idx][1], idx),
            )[:max_chunks_per_page]
            top_idxs.sort()
            chosen_indices.extend(top_idxs)
        else:
            chosen_indices.extend(page_idxs[:max_chunks_per_page])

    chosen_indices.sort()
    return [_format_chunk_result(chunks[i], scored_by_idx[i][0]) for i in chosen_indices]


def expand_continuation_chunks(
    selected_chunks: list[dict[str, Any]],
    question: str,
    storage_dir: str = VECTOR_FOLDER,
    *,
    max_extra: int = 2,
    max_total_words: int = 1800,
) -> list[dict[str, Any]]:
    """
    Bridge section-heading / cross-page-boundary splits cleanly by checking immediate
    previous/next chunks of the top retrieved anchors, preserving exact page numbers
    and bounding total prompt context size.
    """
    if not selected_chunks or max_extra <= 0:
        return list(selected_chunks)

    _, chunks, cache_key = _fetch_corpus_for_search(storage_dir)
    if not chunks:
        return list(selected_chunks)

    idx_by_key: dict[tuple[int, str], int] = {
        (int(c["page"]), str(c["text"])): i for i, c in enumerate(chunks)
    }

    corpus_index = _get_corpus_lexical_index(chunks, cache_key=cache_key)
    query_terms, identifiers, bigrams = _extract_query_terms(question)
    idf_map, chunk_token_sets, chunk_lower_texts = _compute_query_idf_scores(
        chunks,
        query_terms,
        identifiers,
        corpus_index=corpus_index,
    )
    toc_flags = corpus_index["toc_flags"]

    selected_idxs: set[int] = set()
    anchor_items: list[tuple[int, dict[str, Any]]] = []
    for item in selected_chunks:
        c_idx = item.get("chunk_index")
        if not (isinstance(c_idx, int) and 0 <= c_idx < len(chunks) and int(chunks[c_idx]["page"]) == int(item["page"])):
            c_idx = idx_by_key.get((int(item["page"]), str(item["text"])))
        if c_idx is not None:
            selected_idxs.add(c_idx)
            anchor_items.append((c_idx, item))

    total_words = sum(len(str(item.get("text") or "").split()) for item in selected_chunks)
    extras: list[tuple[int, dict[str, Any]]] = []
    selected_texts = [str(item.get("text") or "") for item in selected_chunks]

    _page_hdr_re = re.compile(
        r"^(?:PAGE\s+NUMBER\s*:\s*\d+\s*)?(?:\[PRINTED TEXT\]\s*)?",
        flags=re.IGNORECASE,
    )
    for c_idx, anchor in anchor_items[:6]:
        if len(extras) >= max_extra:
            break
        anchor_text = _page_hdr_re.sub("", str(anchor.get("text") or "").strip()).strip()
        anchor_page = int(anchor["page"])
        anchor_score = float(anchor.get("score", 0.0))

        starts_mid = bool(
            anchor_text
            and (
                anchor_text[0] in "•-*–"
                or anchor_text[0].islower()
            )
        )
        candidate_offsets: list[int] = []
        if starts_mid:
            candidate_offsets.append(-1)
        candidate_offsets.append(1)

        for offset in candidate_offsets:
            if len(extras) >= max_extra:
                break
            nb_idx = c_idx + offset
            if nb_idx < 0 or nb_idx >= len(chunks) or nb_idx in selected_idxs:
                continue
            nb_chunk = chunks[nb_idx]
            nb_page = int(nb_chunk["page"])
            if abs(nb_page - anchor_page) > 1:
                continue
            nb_text = str(nb_chunk["text"])
            nb_body = _page_hdr_re.sub("", nb_text.strip()).strip()
            nb_starts_mid = bool(nb_body and (nb_body[0] in "•-*–" or nb_body[0].islower()))
            nb_words = len(nb_text.split())
            if total_words + nb_words > max_total_words:
                continue
            if _is_overlapping_chunk(nb_text, selected_texts, overlap_threshold=0.72):
                continue

            nb_lex = _score_chunk_lexical(
                nb_idx,
                query_terms,
                bigrams,
                idf_map,
                chunk_token_sets,
                chunk_lower_texts,
                toc_flags=toc_flags,
            )
            anchor_rare = chunk_token_sets[c_idx]
            nb_rare = chunk_token_sets[nb_idx]
            shared_domain = len(anchor_rare & nb_rare)
            if offset == -1:
                keep_nb = starts_mid and (nb_lex >= 0.14 or shared_domain >= 3)
            else:
                keep_nb = (
                    (nb_starts_mid and (nb_lex >= 0.14 or not query_terms or shared_domain >= 1))
                    or (nb_lex >= 0.28 and shared_domain >= 2)
                )
            if keep_nb:
                selected_idxs.add(nb_idx)
                selected_texts.append(nb_text)
                total_words += nb_words
                extras.append(
                    (
                        nb_idx,
                        _format_chunk_result(
                            nb_chunk,
                            round(max(0.0, min(anchor_score * 0.92, anchor_score - 0.01)), 4),
                        ),
                    )
                )

    if not extras:
        return list(selected_chunks)

    combined = list(selected_chunks) + [item for _, item in extras]
    def _doc_order_key(item: dict[str, Any]) -> tuple[int, int]:
        pos = item.get("chunk_index")
        if not isinstance(pos, int):
            pos = idx_by_key.get((int(item["page"]), str(item["text"])))
        return (int(item["page"]), pos if pos is not None else 10**9)

    combined.sort(key=_doc_order_key)
    return combined


def _normalize_words(text: str) -> set[str]:
    """Extract normalized lowercase tokens for overlap deduplication."""
    return {tok for tok in text.lower().split() if len(tok) > 1}


def _is_overlapping_chunk(
    candidate_text: str,
    selected_texts: list[str],
    overlap_threshold: float = 0.62,
) -> bool:
    """Return True if candidate_text shares substantial token overlap with an already-selected chunk."""
    cand_norm = " ".join(candidate_text.lower().split())
    cand_words = _normalize_words(candidate_text)
    if not cand_words:
        return True

    for existing in selected_texts:
        if cand_norm == " ".join(existing.lower().split()):
            return True
        ex_words = _normalize_words(existing)
        if not ex_words:
            continue
        intersection = len(cand_words & ex_words)
        smaller = min(len(cand_words), len(ex_words))
        if smaller > 0 and (intersection / smaller) >= overlap_threshold:
            return True
    return False


def search_document_wide_chunks(
    queries: list[str] | str,
    storage_dir: str = VECTOR_FOLDER,
    max_chunks: int = 12,
    num_buckets: int = 6,
    min_score: float = 0.08,
    max_context_words: int = 2200,
    max_per_page: int = 1,
) -> list[dict]:
    """
    Retrieve page-diverse, deduplicated chunks across the full page span of a PDF
    for document-wide questions without sending the entire document to the LLM.
    """
    if isinstance(queries, str):
        query_list = [queries]
    else:
        query_list = [q.strip() for q in queries if q and q.strip()]

    if not query_list:
        raise ValueError("At least one non-empty query is required.")
    if max_chunks <= 0:
        raise ValueError("max_chunks must be greater than zero.")

    index, chunks = load_vector_database(storage_dir)
    if index.ntotal == 0 or not chunks:
        return []

    emb_model = get_embedding_model()
    query_embeddings = emb_model.encode(query_list, convert_to_numpy=True)
    query_embeddings = np.asarray(query_embeddings, dtype=np.float32)
    faiss.normalize_L2(query_embeddings)

    # Search broadly across the document's vector index so every page bucket is reachable
    candidate_k = min(index.ntotal, max(2000, max_chunks * 8))
    scores_mat, indices_mat = index.search(query_embeddings, candidate_k)

    # Aggregate best similarity score per chunk index across queries
    best_by_idx: dict[int, float] = {}
    for q_idx in range(len(query_list)):
        for score, idx in zip(scores_mat[q_idx], indices_mat[q_idx]):
            if idx == -1:
                continue
            s_val = float(score)
            if idx not in best_by_idx or s_val > best_by_idx[idx]:
                best_by_idx[idx] = s_val

    # Rank candidates passing relevance threshold (fallback to all if none meet min_score)
    candidates = [
        {
            "idx": idx,
            "page": int(chunks[idx]["page"]),
            "text": chunks[idx]["text"],
            "score": score,
        }
        for idx, score in best_by_idx.items()
    ]
    above_thresh = [c for c in candidates if c["score"] >= min_score]
    pool = above_thresh if above_thresh else candidates
    pool.sort(key=lambda item: item["score"], reverse=True)

    if not pool:
        return []

    # Partition full document page span into balanced buckets for page diversity
    all_pages = [int(c["page"]) for c in chunks]
    min_page = min(all_pages)
    max_page = max(all_pages)
    span = max(1, max_page - min_page + 1)
    effective_buckets = max(1, min(num_buckets, span, max_chunks))
    bucket_size = span / effective_buckets

    def _bucket_for_page(page_num: int) -> int:
        b = int((page_num - min_page) / bucket_size)
        return min(effective_buckets - 1, max(0, b))

    selected: list[dict] = []
    selected_indices: set[int] = set()
    selected_texts: list[str] = []
    page_counts: dict[int, int] = {}
    used_words = 0

    def _try_select(cand: dict) -> bool:
        nonlocal used_words
        if cand["idx"] in selected_indices:
            return False
        page_num = cand["page"]
        if page_counts.get(page_num, 0) >= max_per_page:
            return False
        w_count = len(cand["text"].split())
        if selected and used_words + w_count > max_context_words:
            return False
        if _is_overlapping_chunk(cand["text"], selected_texts):
            return False

        selected.append(_format_chunk_result(chunks[cand["idx"]], cand["score"]))
        selected_indices.add(cand["idx"])
        selected_texts.append(cand["text"])
        page_counts[page_num] = page_counts.get(page_num, 0) + 1
        used_words += w_count
        return True

    # Pass 1: Pick the best non-overlapping chunk from each page-range bucket
    for b_id in range(effective_buckets):
        if len(selected) >= max_chunks:
            break
        bucket_cands = [c for c in pool if _bucket_for_page(c["page"]) == b_id]
        for cand in bucket_cands:
            if _try_select(cand):
                break

    # Pass 2: Fill remaining budget by highest similarity across distinct pages
    for cand in pool:
        if len(selected) >= max_chunks:
            break
        _try_select(cand)

    # Pass 3: If strict max_per_page=1 left budget unused on small PDFs, allow 2nd chunk per page
    if len(selected) < min(max_chunks, len(pool)) and max_per_page == 1:
        max_per_page = 2
        for cand in pool:
            if len(selected) >= max_chunks:
                break
            _try_select(cand)

    return selected


# ==========================================
# 5. BUILD DATABASE FROM EXTRACTED TEXT
# ==========================================

def build_vector_database(
    text,
    storage_dir,
    *,
    lease_check: Callable[[], None] | None = None,
    create_dir: bool = True,
):
    """
    Convert extracted PDF text into chunks,
    generate embeddings and save its database.
    """

    if not text or not text.strip():
        raise ValueError("Extracted PDF text is empty.")

    # Create page-aware chunks
    chunks = create_chunks(text)

    if not chunks:
        raise ValueError("No chunks could be created.")

    logger.info("Building FAISS vector database for %s chunk(s).", len(chunks))

    embeddings = generate_embeddings(chunks)

    # Save document-specific database
    save_vector_database(
        chunks,
        embeddings,
        storage_dir=storage_dir,
        lease_check=lease_check,
        create_dir=create_dir,
    )

    return {
        "total_chunks": len(chunks),
        "vector_dimensions": embeddings.shape[1],
        "storage_dir": storage_dir
    }


# ==========================================
# 6. MAIN - TESTING
# ==========================================

if __name__ == "__main__":

    # Read existing extracted PDF text
    pdf_text_path = Path(
        "extracted_results/complete_extracted_text.txt"
    )

    text = pdf_text_path.read_text(
        encoding="utf-8"
    )

    # Build database using existing default folder
    build_result = build_vector_database(
        text,
        storage_dir=VECTOR_FOLDER
    )

    print("\nDATABASE BUILD RESULTS")
    print("-------------------------")

    print("Total chunks:", build_result["total_chunks"])
    print(
        "Vector dimensions:",
        build_result["vector_dimensions"]
    )

    # Test semantic search
    question = "What is pipeline throughput?"

    print("\nTesting semantic search...")
    print("Question:", question)

    results = search_similar_chunks(
        question,
        top_k=3
    )

    for i, result in enumerate(results, start=1):

        print(f"\nResult {i}")
        print("Page:", result["page"])
        print(
            "Similarity score:",
            round(result["score"], 4)
        )
        print("Text:", result["text"][:400])

    print("\nFAISS search test completed!")
