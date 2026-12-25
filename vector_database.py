
import os
import json
import faiss
import numpy as np

from pathlib import Path
from text_processor import create_chunks
from embedding_generator import model, generate_embeddings


# Database storage location
VECTOR_FOLDER = "vector_store"
INDEX_PATH = os.path.join(VECTOR_FOLDER, "index.faiss")
CHUNKS_PATH = os.path.join(VECTOR_FOLDER, "chunks.json")


def save_vector_database(chunks, embeddings):
    """Save embeddings and their original page metadata."""

    os.makedirs(VECTOR_FOLDER, exist_ok=True)

    embeddings = np.asarray(embeddings, dtype=np.float32).copy()

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatIP(dimension)

    # Add embeddings to index
    index.add(embeddings)

    # Save FAISS index
    faiss.write_index(index, INDEX_PATH)

    # Save corresponding text and page numbers
    with open(CHUNKS_PATH, "w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=4)

    print("\nVector database saved successfully!")
    print("Total vectors:", index.ntotal)
    print("Vector dimensions:", dimension)


def load_vector_database():
    """Load the saved FAISS index and text chunks."""

    if not os.path.exists(INDEX_PATH):
        raise FileNotFoundError("FAISS index not found.")

    if not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError("Chunks file not found.")

    index = faiss.read_index(INDEX_PATH)

    with open(CHUNKS_PATH, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    return index, chunks


def search_similar_chunks(question, top_k=3):
    """Find the most relevant PDF chunks for a question."""

    index, chunks = load_vector_database()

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


if __name__ == "__main__":

    # Read extracted PDF text
    pdf_text_path = Path(
        "extracted_results/complete_extracted_text.txt"
    )

    text = pdf_text_path.read_text(encoding="utf-8")

    # Create page-aware chunks
    chunks = create_chunks(text)

    # Generate embeddings
    print("\nGenerating PDF embeddings...")
    embeddings = generate_embeddings(chunks)

    # Save vector database
    save_vector_database(chunks, embeddings)

    # Test semantic search
    question = "What is pipeline throughput?"

    print("\nTesting semantic search...")
    print("Question:", question)

    results = search_similar_chunks(question, top_k=3)

    for i, result in enumerate(results, start=1):

        print(f"\nResult {i}")
        print("Page:", result["page"])
        print("Similarity score:", round(result["score"], 4))
        print("Text:", result["text"][:400])

    print("\nFAISS search test completed!")
