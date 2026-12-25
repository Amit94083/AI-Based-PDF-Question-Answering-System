
import os
import time
import fitz
from dotenv import load_dotenv
from google import genai
from google.genai import types

# ==========================================
# 1. CONFIGURATION
# ==========================================

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError(
        "GEMINI_API_KEY not found in .env file!"
    )

client = genai.Client(api_key=API_KEY)

MODEL_NAME = "gemini-3.5-flash-lite"

PDF_PATH = "sample_pdfs/pipeline_processing.pdf"

OUTPUT_FOLDER = "extracted_results"

TEXT_OUTPUT = os.path.join(
    OUTPUT_FOLDER,
    "complete_extracted_text.txt"
)

REPORT_OUTPUT = os.path.join(
    OUTPUT_FOLDER,
    "extraction_report.txt"
)

# Render PDF pages at 250 DPI
DPI = 250

# Process a small batch at a time
BATCH_SIZE = 3

# ==========================================
# 2. CREATE OUTPUT FOLDER
# ==========================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ==========================================
# 3. GEMINI OCR FUNCTION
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

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            prompt,
            types.Part.from_bytes(
                data=image_bytes,
                mime_type="image/png"
            )
        ]
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response.")

    return response.text


# ==========================================
# 4. CONVERT PDF PAGE TO IMAGE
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
# 5. PROCESS COMPLETE PDF
# ==========================================

def process_pdf():

    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}"
        )

    document = fitz.open(PDF_PATH)

    total_pages = len(document)

    successful_pages = 0
    failed_pages = []

    print("\n")
    print("=" * 60)
    print("       FULL PDF OCR EXTRACTION")
    print("=" * 60)

    print("PDF:", PDF_PATH)
    print("Total pages:", total_pages)
    print("DPI:", DPI)
    print("Batch size:", BATCH_SIZE)

    with open(
        TEXT_OUTPUT,
        "w",
        encoding="utf-8"
    ) as output_file:

        output_file.write(
            "AI-BASED PDF QUESTION ANSWERING SYSTEM\n"
        )

        output_file.write(
            "COMPLETE PDF EXTRACTION\n"
        )

        output_file.write("=" * 60 + "\n")

        # Process pages in batches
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

                    extracted_text = (
                        extract_page_with_gemini(
                            image_bytes,
                            page_number
                        )
                    )

                    output_file.write(
                        "\n\n"
                        + "=" * 60
                        + f"\nPAGE {page_number}\n"
                        + "=" * 60
                        + "\n\n"
                    )

                    output_file.write(
                        extracted_text
                    )

                    output_file.flush()

                    successful_pages += 1

                    print(
                        f"Page {page_number} "
                        "extracted successfully!"
                    )

                except Exception as error:

                    failed_pages.append(
                        (page_number, str(error))
                    )

                    print(
                        f"Page {page_number} failed: "
                        f"{error}"
                    )

                    output_file.write(
                        f"\n\nPAGE {page_number}\n"
                        f"[EXTRACTION FAILED: {error}]\n"
                    )

            # Pause between batches
            if batch_end < total_pages:

                print(
                    "\nWaiting before next batch..."
                )

                time.sleep(3)

    document.close()

    # ======================================
    # 6. GENERATE EXTRACTION REPORT
    # ======================================

    with open(
        REPORT_OUTPUT,
        "w",
        encoding="utf-8"
    ) as report:

        report.write("PDF EXTRACTION REPORT\n")
        report.write("=" * 40 + "\n")

        report.write(
            f"PDF file: {PDF_PATH}\n"
        )

        report.write(
            f"Total pages: {total_pages}\n"
        )

        report.write(
            f"Successful pages: {successful_pages}\n"
        )

        report.write(
            f"Failed pages: {len(failed_pages)}\n"
        )

        report.write(
            f"DPI: {DPI}\n"
        )

        report.write("\nFAILED PAGE DETAILS:\n")

        if failed_pages:

            for page_number, error in failed_pages:

                report.write(
                    f"Page {page_number}: {error}\n"
                )

        else:

            report.write("No failed pages.\n")

    # ======================================
    # 7. FINAL RESULTS
    # ======================================

    print("\n")
    print("=" * 60)
    print("          EXTRACTION COMPLETED")
    print("=" * 60)

    print("Total pages:", total_pages)
    print("Successful pages:", successful_pages)
    print("Failed pages:", len(failed_pages))

    print("\nOutput files:")
    print(TEXT_OUTPUT)
    print(REPORT_OUTPUT)


# ==========================================
# 8. MAIN
# ==========================================

if __name__ == "__main__":

    process_pdf()
