
import re


def clean_text(text):
    """Clean unnecessary spaces and blank lines."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()


def extract_pages(text):
    """Separate the extracted PDF text page by page."""

    pattern = r"={10,}\s*PAGE\s+(\d+)\s*={10,}"
    matches = list(re.finditer(pattern, text, re.IGNORECASE))

    pages = []

    for i, match in enumerate(matches):
        page_number = int(match.group(1))
        start = match.end()

        if i + 1 < len(matches):
            end = matches[i + 1].start()
        else:
            end = len(text)

        page_text = clean_text(text[start:end])

        if page_text:
            pages.append({
                "page": page_number,
                "text": page_text
            })

    if not matches and text.strip():
        pages.append({
            "page": 1,
            "text": clean_text(text)
        })

    return pages


def create_chunks(text, chunk_size=180, overlap=40):
    """Create text chunks while preserving original page numbers."""

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk_size or overlap.")

    pages = extract_pages(text)
    chunks = []

    for page in pages:
        words = page["text"].split()
        start = 0

        while start < len(words):
            end = min(start + chunk_size, len(words))

            chunk_text = " ".join(words[start:end])

            chunks.append({
                "page": page["page"],
                "text": chunk_text
            })

            if end == len(words):
                break

            start += chunk_size - overlap

    return chunks
