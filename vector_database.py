
import os
import json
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

# Thread-safe bounded LRU cache for loaded FAISS indexes and chunk metadata,
# keyed by (resolved_storage_dir, generation_id, manifest_mtime_ns, manifest_size,
# index_mtime_ns, index_size, chunks_mtime_ns, chunks_size).
_VDB_CACHE_MAX_ENTRIES = 16
_VDB_CACHE_LOCK = threading.Lock()
_VDB_CACHE: OrderedDict[
    tuple[str, str, int, int, int, int, int, int],
    tuple[Any, tuple[dict, ...]],
] = OrderedDict()


def invalidate_vector_database_cache(storage_dir: str | Path | None = None) -> None:
    """Evict cached FAISS index/chunks for `storage_dir` (or clear all entries when None)."""
    with _VDB_CACHE_LOCK:
        if storage_dir is None:
            _VDB_CACHE.clear()
            return
        resolved = str(Path(os.path.abspath(str(storage_dir))).resolve(strict=False))
        stale_keys = [k for k in _VDB_CACHE if k[0] == resolved]
        for k in stale_keys:
            _VDB_CACHE.pop(k, None)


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

def load_vector_database(storage_dir=VECTOR_FOLDER):
    """
    Load the active FAISS index and corresponding chunks from `storage_dir`.
    Uses `index_manifest.json` when present (rejecting any invalid manifest or
    inconsistent generation files), or falls back cleanly to legacy
    `index.faiss` + `chunks.json` without migrating or deleting legacy files.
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
                cached_index, cached_chunks = cached
                return cached_index, [dict(c) for c in cached_chunks]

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
                cached_index, cached_chunks = cached
                return cached_index, [dict(c) for c in cached_chunks]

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

    immutable_chunks = tuple(
        {"page": c["page"], "text": c["text"]} for c in validated_chunks
    )

    with _VDB_CACHE_LOCK:
        # Remove older versions for this same storage_dir so rebuilt files don't linger
        for old_k in [k for k in _VDB_CACHE if k[0] == resolved_dir]:
            _VDB_CACHE.pop(old_k, None)
        _VDB_CACHE[cache_key] = (index, immutable_chunks)
        while len(_VDB_CACHE) > _VDB_CACHE_MAX_ENTRIES:
            _VDB_CACHE.popitem(last=False)

    return index, [dict(c) for c in immutable_chunks]


# ==========================================
# 4. SEARCH SIMILAR CHUNKS
# ==========================================

def search_similar_chunks(
    question,
    top_k=3,
    storage_dir=VECTOR_FOLDER
):
    """
    Find relevant PDF chunks using semantic search.
    Searches only the selected document database.
    """

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    index, chunks = load_vector_database(
        storage_dir
    )

    if index.ntotal == 0:
        return []

    # Convert question into an embedding
    emb_model = get_embedding_model()
    query_embedding = emb_model.encode(
        [question],
        convert_to_numpy=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    # Normalize query vector
    faiss.normalize_L2(query_embedding)

    # Search FAISS index
    scores, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "page": chunks[idx]["page"],
            "text": chunks[idx]["text"],
            "score": float(score)
        })

    return results


def search_diverse_focused_chunks(
    question: str,
    concepts: list[str],
    top_k: int = 4,
    storage_dir: str = VECTOR_FOLDER,
) -> list[dict]:
    """
    Relevance-preserving multi-concept retrieval for focused questions mentioning
    distinct concepts (e.g., "Explain open and closed sets.").
    Uses one batched embedding pass, overlap deduplication, and minimum relevance
    checks so multiple concepts are represented without forcing irrelevant hits.
    """
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")

    clean_concepts = [c.strip() for c in concepts if c and c.strip()]
    if len(clean_concepts) < 2:
        return search_similar_chunks(question, top_k=top_k, storage_dir=storage_dir)

    index, chunks = load_vector_database(storage_dir)
    if index.ntotal == 0:
        return []

    queries = [question.strip()] + clean_concepts
    emb_model = get_embedding_model()
    embeddings = emb_model.encode(queries, convert_to_numpy=True)
    embeddings = np.asarray(embeddings, dtype=np.float32)
    faiss.normalize_L2(embeddings)

    cand_k = min(max(top_k * 5, 16), index.ntotal)
    scores_mat, indices_mat = index.search(embeddings, cand_k)

    # Track full-question score + per-concept score for every candidate chunk idx
    pool: dict[int, dict] = {}
    max_concept_scores: list[float] = [0.0] * len(clean_concepts)

    for row_idx, (row_scores, row_indices) in enumerate(zip(scores_mat, indices_mat)):
        for sc, idx in zip(row_scores, row_indices):
            if idx == -1:
                continue
            sc_f = float(sc)
            entry = pool.setdefault(
                int(idx),
                {
                    "idx": int(idx),
                    "page": chunks[int(idx)]["page"],
                    "text": chunks[int(idx)]["text"],
                    "full_score": 0.0,
                    "concept_scores": [0.0] * len(clean_concepts),
                },
            )
            if row_idx == 0:
                entry["full_score"] = max(entry["full_score"], sc_f)
            else:
                c_pos = row_idx - 1
                if sc_f > entry["concept_scores"][c_pos]:
                    entry["concept_scores"][c_pos] = sc_f
                if sc_f > max_concept_scores[c_pos]:
                    max_concept_scores[c_pos] = sc_f

    if not pool:
        return []

    candidates = list(pool.values())
    max_full = max(c["full_score"] for c in candidates)
    full_floor = max(0.22, max_full * 0.65)

    # Pre-filter irrelevant candidates below sensible relevance floors
    relevant = [
        c for c in candidates
        if c["full_score"] >= full_floor
        or any(
            c["concept_scores"][i] >= max(0.32, max_concept_scores[i] * 0.78)
            and c["full_score"] >= max(0.18, max_full * 0.55)
            for i in range(len(clean_concepts))
        )
    ]
    if not relevant:
        relevant = candidates

    selected: list[dict] = []
    selected_texts: list[str] = []
    covered_concepts: set[int] = set()

    # Select top_k chunks balancing overall question relevance with uncovered-concept representation
    while len(selected) < top_k:
        best_cand = None
        best_utility = -1e9
        for cand in relevant:
            if any(s["page"] == cand["page"] and s["text"] == cand["text"] for s in selected):
                continue
            if _is_overlapping_chunk(cand["text"], selected_texts):
                continue

            # Identify genuinely strong uncovered concepts this chunk addresses
            uncovered_bonus = 0.0
            for c_idx in range(len(clean_concepts)):
                if c_idx in covered_concepts:
                    continue
                c_score = cand["concept_scores"][c_idx]
                c_floor = max(0.32, max_concept_scores[c_idx] * 0.78)
                if c_score >= c_floor:
                    # Prefer candidates whose semantic match on this concept actually outweighs weaker unrelated hits
                    uncovered_bonus = max(uncovered_bonus, 0.14 + 0.10 * (c_score - c_floor))

            utility = cand["full_score"] + uncovered_bonus
            if utility > best_utility:
                best_utility = utility
                best_cand = cand

        if best_cand is None:
            break

        for c_idx in range(len(clean_concepts)):
            c_floor = max(0.32, max_concept_scores[c_idx] * 0.78)
            # Mark concept covered if this chunk strongly matches it (avoid opposite-concept dominance when clearly lower than best concept score)
            other_scores = [best_cand["concept_scores"][j] for j in range(len(clean_concepts)) if j != c_idx]
            margin_ok = best_cand["concept_scores"][c_idx] >= (max(other_scores) - 0.025 if other_scores else 0.0)
            if best_cand["concept_scores"][c_idx] >= c_floor and margin_ok:
                covered_concepts.add(c_idx)

        display_score = max(best_cand["full_score"], max(best_cand["concept_scores"]))
        selected.append(
            {
                "page": best_cand["page"],
                "text": best_cand["text"],
                "score": float(display_score),
            }
        )
        selected_texts.append(best_cand["text"])

    # Fill remaining slots if deduplication stopped early
    if len(selected) < top_k:
        for cand in sorted(relevant, key=lambda c: c["full_score"], reverse=True):
            if len(selected) >= top_k:
                break
            if any(s["page"] == cand["page"] and s["text"] == cand["text"] for s in selected):
                continue
            selected.append(
                {
                    "page": cand["page"],
                    "text": cand["text"],
                    "score": float(cand["full_score"]),
                }
            )

    return selected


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

        selected.append(
            {
                "page": page_num,
                "text": cand["text"],
                "score": cand["score"],
            }
        )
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
