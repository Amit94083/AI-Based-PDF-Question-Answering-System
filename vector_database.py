
import faiss
import numpy as np
import json
import os


# Create FAISS index
def create_vector_database(chunks, embeddings):

    # Convert embeddings into float32
    embeddings = np.array(
        embeddings,
        dtype=np.float32
    )

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    # Get embedding dimensions
    dimension = embeddings.shape[1]

    # Create FAISS index
    index = faiss.IndexFlatIP(dimension)

    # Add embeddings to index
    index.add(embeddings)

    print("FAISS database created successfully!")

    return index


# Save database and chunks
def save_vector_database(index, chunks):

    os.makedirs("vector_store", exist_ok=True)

    # Save FAISS index
    faiss.write_index(
        index,
        "vector_store/index.faiss"
    )

    # Save original text chunks
    with open(
        "vector_store/chunks.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(chunks, file, ensure_ascii=False, indent=4)

    print("Vector database saved successfully!")


# Load database
def load_vector_database():

    index = faiss.read_index(
        "vector_store/index.faiss"
    )

    with open(
        "vector_store/chunks.json",
        "r",
        encoding="utf-8"
    ) as file:

        chunks = json.load(file)

    return index, chunks


# Search relevant chunks
def search_similar_chunks(query, index, chunks, model, top_k=3):

    # Convert question into embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    query_embedding = np.array(
        query_embedding,
        dtype=np.float32
    )

    # Normalize query vector
    faiss.normalize_L2(query_embedding)

    # Search similar vectors
    scores, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx != -1:

            results.append({
                "text": chunks[idx],
                "similarity": float(score)
            })

    return results


# Main execution
if __name__ == "__main__":

    from sentence_transformers import SentenceTransformer

    from pdf_extractor import extract_text
    from text_processor import clean_text, create_chunks
    from embedding_generator import generate_embeddings

    print("Loading embedding model...")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    pdf_path = "sample_pdfs/sample.pdf"

    # Extract PDF text
    text = extract_text(pdf_path)

    # Clean text
    cleaned_text = clean_text(text)

    # Create chunks
    chunks = create_chunks(cleaned_text)

    # Generate embeddings
    embeddings = generate_embeddings(chunks)

    # Create vector database
    index = create_vector_database(
        chunks,
        embeddings
    )

    # Save database
    save_vector_database(index, chunks)

    # Test semantic search
    query = input("\nEnter your question: ")

    results = search_similar_chunks(
        query,
        index,
        chunks,
        model
    )

    print("\nSEARCH RESULTS")
    print("-------------------------")

    for i, result in enumerate(results):

        print(f"\nResult {i + 1}")
        print("Text:", result["text"])
        print("Similarity:", round(result["similarity"], 4))
