
import os
import json
import faiss
import numpy as np

from pathlib import Path
from text_processor import create_chunks
from embedding_generator import model, generate_embeddings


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

    print("\nVector database saved successfully!")
    print("Storage folder:", storage_dir)
    print("Total vectors:", index.ntotal)
    print("Vector dimensions:", dimension)


# ==========================================
# 3. LOAD VECTOR DATABASE
# ==========================================

def load_vector_database(storage_dir=VECTOR_FOLDER):
    """
    Load the FAISS index and corresponding chunks
    from the specified document folder.
    """

    index_path = os.path.join(
        storage_dir,
        "index.faiss"
    )

    chunks_path = os.path.join(
        storage_dir,
        "chunks.json"
    )

    if not os.path.exists(index_path):
        raise FileNotFoundError(
            f"FAISS index not found: {index_path}"
        )

    if not os.path.exists(chunks_path):
        raise FileNotFoundError(
            f"Chunks file not found: {chunks_path}"
        )

    index = faiss.read_index(index_path)

    with open(
        chunks_path,
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    if index.ntotal != len(chunks):
        raise ValueError(
            "FAISS index and chunks file are inconsistent."
        )

    return index, chunks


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
    query_embedding = model.encode(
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

    print("\nTotal chunks:", len(chunks))

    # Generate embeddings
    print("\nGenerating PDF embeddings...")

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
