
import re


# Function to clean extracted PDF text
def clean_text(text):

    # Remove extra spaces
    text = re.sub(r'[ \t]+', ' ', text)

    # Remove excessive blank lines
    text = re.sub(r'\n+', '\n', text)

    # Remove leading and trailing spaces
    text = text.strip()

    return text


# Function to divide text into chunks
def create_chunks(text, chunk_size=100, overlap=20):

    words = text.split()

    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = words[start:end]

        chunks.append(" ".join(chunk))

        start += chunk_size - overlap

    return chunks


if __name__ == "__main__":

    from pdf_extractor import extract_text

    pdf_path = "sample_pdfs/sample.pdf"

    # Extract PDF text
    text = extract_text(pdf_path)

    # Clean PDF text
    cleaned_text = clean_text(text)

    print("\nCLEANED TEXT:")
    print(cleaned_text)

    # Divide text into chunks
    chunks = create_chunks(cleaned_text)

    print("\nTOTAL CHUNKS:", len(chunks))

    for i, chunk in enumerate(chunks):

        print(f"\nCHUNK {i + 1}:")
        print(chunk)
