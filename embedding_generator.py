
from sentence_transformers import SentenceTransformer
import numpy as np

from text_processor import create_chunks


# Load the embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

model = SentenceTransformer(MODEL_NAME)


def generate_embeddings(chunks):
    """
    Generate numerical embeddings for PDF text chunks.

    Each chunk contains:
    - page: Original PDF page number
    - text: Extracted text
    """

    if not chunks:
        raise ValueError("No text chunks provided.")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True,
        batch_size=32
    )

    return embeddings


if __name__ == "__main__":

    from pathlib import Path

    # Read extracted PDF text
    file_path = Path(
        "extracted_results/complete_extracted_text.txt"
    )

    text = file_path.read_text(encoding="utf-8")

    # Create page-aware chunks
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

    # Validate output
    assert embeddings.shape == (len(chunks), 384)

    print("\nSUCCESS: All embeddings generated!")
