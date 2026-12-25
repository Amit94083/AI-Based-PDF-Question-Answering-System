
from sentence_transformers import SentenceTransformer

from pdf_extractor import extract_text
from text_processor import clean_text, create_chunks


# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_embeddings(chunks):

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True
    )

    return embeddings


if __name__ == "__main__":

    pdf_path = "sample_pdfs/sample.pdf"

    # Step 1: Extract PDF text
    text = extract_text(pdf_path)

    # Step 2: Clean extracted text
    cleaned_text = clean_text(text)

    # Step 3: Create chunks
    chunks = create_chunks(cleaned_text)

    # Step 4: Generate embeddings
    embeddings = generate_embeddings(chunks)

    print("\nPDF PROCESSING COMPLETED")
    print("------------------------")

    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    for i, chunk in enumerate(chunks):

        print(f"\nChunk {i + 1}:")
        print(chunk)

        print("Vector dimensions:", len(embeddings[i]))
