
import re


def clean_text(text):
    """Clean unnecessary spaces and blank lines."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    return text.strip()


_PAGE_MARKER_RE = re.compile(
    r"(?:={10,}\s*PAGE\s+(\d+)\s*={10,}|^\s*PAGE\s+(\d+)\s*(?=\r?\n\[EXTRACTION FAILED:))",
    flags=re.IGNORECASE | re.MULTILINE,
)

_EXTRACTION_FAILED_BLOCK_RE = re.compile(
    r"^\s*\[EXTRACTION FAILED\s*:\s*(.+?)\]\s*$",
    flags=re.IGNORECASE | re.DOTALL,
)


def extract_failed_pages(text):
    """Return a {page_number: error_message} map for failed OCR page blocks."""
    failed = {}
    matches = list(_PAGE_MARKER_RE.finditer(text or ""))
    for i, match in enumerate(matches):
        page_number = int(match.group(1) or match.group(2))
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        segment = text[start:end].strip()
        fail_match = _EXTRACTION_FAILED_BLOCK_RE.match(segment)
        if fail_match:
            failed[page_number] = clean_text(fail_match.group(1))
    return failed


def extract_pages(text):
    """Separate successfully extracted PDF text page by page, excluding failed OCR blocks."""
    matches = list(_PAGE_MARKER_RE.finditer(text or ""))
    pages = []

    for i, match in enumerate(matches):
        page_number = int(match.group(1) or match.group(2))
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        segment = text[start:end].strip()

        if _EXTRACTION_FAILED_BLOCK_RE.match(segment):
            continue

        # Strip any inline/trailing [EXTRACTION FAILED: ...] line if malformed input lacks a header
        segment = re.sub(
            r"(?:\r?\n)?\s*PAGE\s+\d+\s*\r?\n\s*\[EXTRACTION FAILED\s*:.*?\]\s*$",
            "",
            segment,
            flags=re.IGNORECASE | re.DOTALL,
        )

        page_text = clean_text(segment)

        if page_text and not _EXTRACTION_FAILED_BLOCK_RE.match(page_text):
            pages.append({
                "page": page_number,
                "text": page_text
            })

    if not matches and text.strip():
        cleaned = clean_text(text)
        if cleaned and not _EXTRACTION_FAILED_BLOCK_RE.match(cleaned):
            pages.append({
                "page": 1,
                "text": cleaned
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
