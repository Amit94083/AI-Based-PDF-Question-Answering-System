
import pymupdf
import os

# Tesseract configuration
TESSERACT_PATH = r"D:\Tesseract\tesseract.exe"
TESSDATA_PATH = r"D:\Tesseract\tessdata"

# Tell PyMuPDF where OCR language files are located
pymupdf.TESSDATA_PREFIX = TESSDATA_PATH


def extract_text(pdf_path):

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if not os.path.exists(TESSERACT_PATH):
        raise FileNotFoundError("Tesseract executable not found!")

    document = pymupdf.open(pdf_path)
    extracted_text = ""

    for page_number, page in enumerate(document, start=1):

        print(f"Processing page {page_number}/{len(document)}...")

        text = page.get_text("text").strip()

        if len(text) < 40:

            print(f"  Applying OCR to page {page_number}...")

            try:
                text_page = page.get_textpage_ocr(
                    flags=0,
                    language="eng",
                    dpi=300,
                    full=True,
                    tessdata=TESSDATA_PATH
                )

                ocr_text = page.get_text(
                    "text",
                    textpage=text_page
                ).strip()

                if len(ocr_text) > len(text):
                    text = ocr_text

            except Exception as error:
                print(f"  OCR failed: {error}")

        extracted_text += f"\n\nPage {page_number}\n{text}"

    document.close()
    return extracted_text


if __name__ == "__main__":

    pdf_path = "sample_pdfs/pipeline_processing.pdf"

    text = extract_text(pdf_path)

    print("\nPDF TEXT EXTRACTION COMPLETED")
    print("--------------------------------")
    print(text)

    with open("extracted_text.txt", "w", encoding="utf-8") as file:
        file.write(text)

    print("\nExtracted text saved successfully!")
