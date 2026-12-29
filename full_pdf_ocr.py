
import logging
import os
import threading
import time
import pymupdf as fitz
from dotenv import load_dotenv
from google import genai
from google.genai import types

from ai_provider import (
    DEFAULT_MAX_RETRIES,
    GEMINI_OCR_TIMEOUT_MS,
    build_gemini_http_options,
    run_with_retry,
    sanitize_error_message,
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-3.5-flash-lite"

DPI = 250
BATCH_SIZE = 3
BATCH_DELAY = 3

DEFAULT_PDF_PATH = "sample_pdfs/pipeline_processing.pdf"
DEFAULT_OUTPUT_FOLDER = "extracted_results"

logger = logging.getLogger(__name__)
_OCR_CLIENT_LOCK = threading.Lock()
_CACHED_OCR_SIG: tuple[str, int, object] | None = None
client = None


def get_gemini_client():
    global client, _CACHED_OCR_SIG

    api_key = (API_KEY or "").strip()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found in .env file!"
        )

    sig = (api_key, GEMINI_OCR_TIMEOUT_MS, genai.Client)
    with _OCR_CLIENT_LOCK:
        if client is None or _CACHED_OCR_SIG != sig:
            client = genai.Client(
                api_key=api_key,
                http_options=build_gemini_http_options(GEMINI_OCR_TIMEOUT_MS),
            )
            _CACHED_OCR_SIG = sig

    return client


# ==========================================
# 2. GEMINI OCR FUNCTION
# ==========================================

def extract_page_with_gemini(image_bytes, page_number):

    prompt = f"""
    You are extracting content from page {page_number}
    of a technical lecture PDF.

    Extract all visible content carefully.

    SECTION 1: PRINTED TEXT
    - Extract all printed headings and paragraphs.
    - Preserve the original wording and numbers.

    SECTION 2: HANDWRITTEN CONTENT
    - Extract handwritten notes and calculations.
    - Preserve original numbers and symbols.
    - Do not silently correct calculations.

    SECTION 3: MATHEMATICAL EXPRESSIONS
    - Use LaTeX notation.
    - Preserve units such as ns.
    - Preserve fractions, subscripts and superscripts.

    IMPORTANT:
    - Preserve the original order.
    - Do not invent missing content.
    - Mark uncertain content as [unclear].
    - Include the page number.
    - Do not summarize the document.

    Return the extracted content in this format:

    PAGE NUMBER: {page_number}

    [PRINTED TEXT]
    ...

    [HANDWRITTEN CONTENT]
    ...

    [MATHEMATICAL EXPRESSIONS]
    ...
    """

    def _call_ocr():
        gemini = get_gemini_client()
        response = gemini.models.generate_content(
            model=MODEL_NAME,
            contents=[
                prompt,
                types.Part.from_bytes(
                    data=image_bytes,
                    mime_type="image/png"
                )
            ]
        )
        if not getattr(response, "text", None):
            raise ValueError("Gemini returned an empty response.")
        return response.text

    return run_with_retry(
        _call_ocr,
        max_attempts=DEFAULT_MAX_RETRIES,
        operation=f"Gemini Vision OCR (page {page_number})",
    )


# ==========================================
# 3. CONVERT PDF PAGE TO IMAGE
# ==========================================

def convert_page_to_image(page):

    zoom = DPI / 72
    matrix = fitz.Matrix(zoom, zoom)

    pixmap = page.get_pixmap(
        matrix=matrix,
        colorspace=fitz.csRGB,
        alpha=False
    )

    return pixmap.tobytes("png")


# ==========================================
# 4. PROCESS ANY PDF
# ==========================================

def process_pdf(
    pdf_path,
    output_folder=DEFAULT_OUTPUT_FOLDER,
    progress_callback=None
):

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if not pdf_path.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")

    os.makedirs(output_folder, exist_ok=True)

    text_output = os.path.join(
        output_folder,
        "extracted_text.txt"
    )

    report_output = os.path.join(
        output_folder,
        "extraction_report.txt"
    )

    successful_pages = 0
    failed_pages = []
    extracted_content = []

    document = fitz.open(pdf_path)

    try:
        total_pages = len(document)

        print("\n")
        print("=" * 60)
        print("       FULL PDF OCR EXTRACTION")
        print("=" * 60)

        print("PDF:", pdf_path)
        print("Total pages:", total_pages)
        print("DPI:", DPI)
        print("Batch size:", BATCH_SIZE)

        extracted_content.append(
            "AI-BASED PDF QUESTION ANSWERING SYSTEM\n"
        )

        extracted_content.append(
            "COMPLETE PDF EXTRACTION\n"
        )

        extracted_content.append("=" * 60 + "\n")

        for batch_start in range(
            0,
            total_pages,
            BATCH_SIZE
        ):

            batch_end = min(
                batch_start + BATCH_SIZE,
                total_pages
            )

            print(
                f"\nProcessing pages "
                f"{batch_start + 1} to {batch_end}"
            )

            for page_index in range(
                batch_start,
                batch_end
            ):

                page_number = page_index + 1

                print(
                    f"\nExtracting page "
                    f"{page_number}/{total_pages}..."
                )

                try:
                    page = document.load_page(
                        page_index
                    )

                    image_bytes = convert_page_to_image(
                        page
                    )

                    page_text = extract_page_with_gemini(
                        image_bytes,
                        page_number
                    )

                    extracted_content.append(
                        "\n\n"
                        + "=" * 60
                        + f"\nPAGE {page_number}\n"
                        + "=" * 60
                        + "\n\n"
                        + page_text
                    )

                    successful_pages += 1

                    print(
                        f"Page {page_number} "
                        "extracted successfully!"
                    )

                except Exception as error:
                    safe_error = sanitize_error_message(error)

                    failed_pages.append(
                        (page_number, safe_error)
                    )

                    print(
                        f"Page {page_number} failed: "
                        f"{safe_error}"
                    )

                    extracted_content.append(
                        "\n\n"
                        + "=" * 60
                        + f"\nPAGE {page_number}\n"
                        + "=" * 60
                        + f"\n\n[EXTRACTION FAILED: {safe_error}]\n"
                    )

                if progress_callback:
                    progress_callback(
                        page_number,
                        total_pages,
                        f"Processed page {page_number}"
                    )

            if batch_end < total_pages:
                print("\nWaiting before next batch...")
                time.sleep(BATCH_DELAY)

    finally:
        document.close()

    # ======================================
    # 5. SAVE EXTRACTED TEXT
    # ======================================

    complete_text = "\n".join(extracted_content)

    with open(
        text_output,
        "w",
        encoding="utf-8"
    ) as output_file:

        output_file.write(complete_text)

    # ======================================
    # 6. GENERATE EXTRACTION REPORT
    # ======================================

    with open(
        report_output,
        "w",
        encoding="utf-8"
    ) as report:

        report.write("PDF EXTRACTION REPORT\n")
        report.write("=" * 40 + "\n")

        report.write(f"PDF file: {pdf_path}\n")
        report.write(f"Total pages: {total_pages}\n")
        report.write(
            f"Successful pages: {successful_pages}\n"
        )
        report.write(
            f"Failed pages: {len(failed_pages)}\n"
        )
        report.write(f"DPI: {DPI}\n")

        report.write("\nFAILED PAGE DETAILS:\n")

        if failed_pages:
            for page_number, error in failed_pages:
                report.write(
                    f"Page {page_number}: {error}\n"
                )
        else:
            report.write("No failed pages.\n")

    # ======================================
    # 7. RETURN RESULTS
    # ======================================

    print("\n")
    print("=" * 60)
    print("          EXTRACTION COMPLETED")
    print("=" * 60)

    print("Total pages:", total_pages)
    print("Successful pages:", successful_pages)
    print("Failed pages:", len(failed_pages))

    print("\nOutput files:")
    print(text_output)
    print(report_output)

    return {
        "text": complete_text,
        "total_pages": total_pages,
        "successful_pages": successful_pages,
        "failed_pages": failed_pages,
        "text_path": text_output,
        "report_path": report_output
    }


# ==========================================
# 8. MAIN - TESTING
# ==========================================

if __name__ == "__main__":

    result = process_pdf(
        pdf_path=DEFAULT_PDF_PATH,
        output_folder=DEFAULT_OUTPUT_FOLDER
    )

    print("\nOCR TEST RESULTS")
    print("-------------------------")

    print("Total pages:", result["total_pages"])
    print("Successful pages:", result["successful_pages"])
    print("Failed pages:", len(result["failed_pages"]))
