
import pymupdf

def extract_text(pdf_path):

    document = pymupdf.open(pdf_path)

    extracted_text = ""

    for page_number, page in enumerate(document):

        text = page.get_text()

        extracted_text += f"\nPage {page_number + 1}\n"
        extracted_text += text

    document.close()

    return extracted_text


if __name__ == "__main__":

    pdf_path = "sample_pdfs/sample.pdf"

    text = extract_text(pdf_path)

    print("PDF TEXT EXTRACTION SUCCESSFUL!")
    print("--------------------------------")
    print(text)
