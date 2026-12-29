
import os
import json
import threading
from collections import OrderedDict
import faiss
import numpy as np

from pathlib import Path
from typing import Any
from app_logging import get_logger
from text_processor import create_chunks
from embedding_generator import generate_embeddings, get_embedding_model

logger = get_logger("vector_database")

# Thread-safe bounded LRU cache for loaded FAISS indexes and chunk metadata,
# keyed by (resolved_storage_dir, index_mtime_ns, index_size, chunks_mtime_ns, chunks_size).
_VDB_CACHE_MAX_ENTRIES = 16
_VDB_CACHE_LOCK = threading.Lock()
_VDB_CACHE: OrderedDict[tuple[str, int, int, int, int], tuple[Any, tuple[dict, ...]]] = OrderedDict()


def invalidate_vector_database_cache(storage_dir: str | Path | None = None) -> None:
    """Evict cached FAISS index/chunks for `storage_dir` (or clear all entries when None)."""
    with _VDB_CACHE_LOCK:
        if storage_dir is None:
            _VDB_CACHE.clear()
            return
        resolved = str(Path(storage_dir).resolve(strict=False))
        stale_keys = [k for k in _VDB_CACHE if k[0] == resolved]
        for k in stale_keys:
            _VDB_CACHE.pop(k, None)


# ==========================================
# 1. DEFAULT DATABASE LOCATION
# ==========================================

VECTOR_FOLDER = "vector_store"


# ==========================================
# 2. SAVE VECTOR DATABASE
# ==========================================

def save_vector_database(
    chunks,
    embeddings,
    storage_dir=VECTOR_FOLDER
):
    """
    Save FAISS index and corresponding text chunks
    inside the specified document folder.
    """

    if not chunks:
        raise ValueError("No text chunks provided.")

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    os.makedirs(storage_dir, exist_ok=True)

    index_path = os.path.join(
        storage_dir,
        "index.faiss"
    )

    chunks_path = os.path.join(
        storage_dir,
        "chunks.json"
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    ).copy()

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatIP(dimension)

    # Add embeddings
    index.add(embeddings)

    # Save FAISS index
    faiss.write_index(index, index_path)

    # Save text chunks and page metadata
    with open(
        chunks_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    # Invalidate any stale cached index/chunks before callers search the rebuilt files
    invalidate_vector_database_cache(storage_dir)

    logger.info(
        "Vector database saved (%s vectors, %s dims).",
        index.ntotal,
        dimension,
    )


# ==========================================
# 3. LOAD VECTOR DATABASE
# ==========================================

def load_vector_database(storage_dir=VECTOR_FOLDER):
    """
    Load the FAISS index and corresponding chunks from the specified document folder.
    Caches loaded artifacts keyed by resolved storage path and file metadata
    (mtime_ns + size) and never returns stale entries for modified or deleted docs.
    """
    storage_path = Path(storage_dir)
    index_path = storage_path / "index.faiss"
    chunks_path = storage_path / "chunks.json"

    if not index_path.exists():
        invalidate_vector_database_cache(storage_dir)
        raise FileNotFoundError(
            f"FAISS index not found: {index_path}"
        )

    if not chunks_path.exists():
        invalidate_vector_database_cache(storage_dir)
        raise FileNotFoundError(
            f"Chunks file not found: {chunks_path}"
        )

    idx_stat = index_path.stat()
    chk_stat = chunks_path.stat()
    resolved_dir = str(storage_path.resolve(strict=False))
    cache_key = (
        resolved_dir,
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

    index = faiss.read_index(str(index_path))

    with open(chunks_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if index.ntotal != len(chunks):
        invalidate_vector_database_cache(storage_dir)
        raise ValueError(
            "FAISS index and chunks file are inconsistent."
        )

    immutable_chunks = tuple(
        {"page": c["page"], "text": c["text"]} for c in chunks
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
    storage_dir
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
        storage_dir=storage_dir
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
