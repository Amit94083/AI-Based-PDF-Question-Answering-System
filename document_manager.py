
import os
import json
import uuid

from pathlib import Path
from datetime import datetime, timezone

from full_pdf_ocr import process_pdf
from vector_database import build_vector_database


# ==========================================
# 1. CONFIGURATION
# ==========================================

DOCUMENTS_FOLDER = Path("documents")
DOCUMENT_DATA_FOLDER = Path("document_data")

DOCUMENTS_FOLDER.mkdir(exist_ok=True)
DOCUMENT_DATA_FOLDER.mkdir(exist_ok=True)


# ==========================================
# 2. SAVE UPLOADED PDF
# ==========================================

def save_uploaded_pdf(uploaded_file):
    """
    Save an uploaded PDF with a unique document ID.

    Returns:
        document_id, pdf_path, original_filename
    """

    original_filename = os.path.basename(
        uploaded_file.name.replace("\\", "/")
    )

    if not original_filename.lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")

    document_id = uuid.uuid4().hex

    saved_filename = (
        f"{document_id}_{original_filename}"
    )

    pdf_path = DOCUMENTS_FOLDER / saved_filename

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:
        raise ValueError("Uploaded PDF is empty.")

    with open(pdf_path, "wb") as file:
        file.write(file_bytes)

    return {
        "document_id": document_id,
        "pdf_path": str(pdf_path),
        "original_filename": original_filename
    }


# ==========================================
# 3. PROCESS UPLOADED DOCUMENT
# ==========================================

def process_document(
    uploaded_file,
    progress_callback=None
):
    """
    Complete document processing workflow:

    1. Save uploaded PDF.
    2. Extract text using Gemini OCR.
    3. Generate embeddings.
    4. Create a separate FAISS database.
    5. Save document metadata.
    """

    saved_document = save_uploaded_pdf(
        uploaded_file
    )

    document_id = saved_document["document_id"]

    pdf_path = saved_document["pdf_path"]

    original_filename = saved_document[
        "original_filename"
    ]

    storage_dir = (
        DOCUMENT_DATA_FOLDER / document_id
    )

    try:

        # ==================================
        # STEP 1: GEMINI OCR
        # ==================================

        print("\nStarting PDF extraction...")

        ocr_result = process_pdf(
            pdf_path=pdf_path,
            output_folder=str(storage_dir),
            progress_callback=progress_callback
        )

        extracted_text = ocr_result["text"]

        if not extracted_text.strip():
            raise ValueError(
                "No text could be extracted from the PDF."
            )

        # ==================================
        # STEP 2: GENERATE FAISS DATABASE
        # ==================================

        print("\nBuilding vector database...")

        vector_result = build_vector_database(
            text=extracted_text,
            storage_dir=str(storage_dir)
        )

        # ==================================
        # STEP 3: SAVE METADATA
        # ==================================

        metadata = {
            "document_id": document_id,
            "original_filename": original_filename,
            "pdf_path": pdf_path,
            "storage_dir": str(storage_dir),
            "total_pages": ocr_result["total_pages"],
            "successful_pages": ocr_result[
                "successful_pages"
            ],
            "failed_pages": len(
                ocr_result["failed_pages"]
            ),
            "total_chunks": vector_result["total_chunks"],
            "vector_dimensions": vector_result[
                "vector_dimensions"
            ],
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "status": "completed"
        }

        metadata_path = storage_dir / "metadata.json"

        with open(
            metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                ensure_ascii=False,
                indent=4
            )

        print("\nDocument processed successfully!")

        return metadata

    except Exception:

        # Remove incomplete document data
        import shutil

        if Path(pdf_path).exists():
            Path(pdf_path).unlink()

        if storage_dir.exists():
            shutil.rmtree(storage_dir)

        raise


# ==========================================
# 4. GET ALL PROCESSED DOCUMENTS
# ==========================================

def get_all_documents():
    """
    Return metadata of all successfully processed PDFs.
    """

    documents = []

    if not DOCUMENT_DATA_FOLDER.exists():
        return documents

    for folder in DOCUMENT_DATA_FOLDER.iterdir():

        if not folder.is_dir():
            continue

        metadata_path = folder / "metadata.json"

        if not metadata_path.exists():
            continue

        try:

            with open(
                metadata_path,
                "r",
                encoding="utf-8"
            ) as file:

                metadata = json.load(file)

            if metadata.get("status") == "completed":
                documents.append(metadata)

        except (OSError, json.JSONDecodeError):
            continue

    documents.sort(
        key=lambda item: item.get("created_at", ""),
        reverse=True
    )

    return documents


# ==========================================
# 5. GET ONE DOCUMENT
# ==========================================

def get_document(document_id):
    """
    Retrieve metadata for one document.
    """

    try:
        document_id = uuid.UUID(document_id).hex
    except (ValueError, TypeError, AttributeError):
        return None

    metadata_path = (
        DOCUMENT_DATA_FOLDER
        / document_id
        / "metadata.json"
    )

    if not metadata_path.exists():
        return None

    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


# ==========================================
# 6. DELETE DOCUMENT
# ==========================================

def delete_document(document_id):
    """
    Delete a PDF and its associated vector database.
    """

    import shutil

    try:
        document_id = uuid.UUID(document_id).hex
    except (ValueError, TypeError, AttributeError):
        raise ValueError("Invalid document ID.")

    metadata = get_document(document_id)

    if metadata is None:
        raise FileNotFoundError(
            "Document not found."
        )

    pdf_path = Path(metadata["pdf_path"])

    storage_dir = (
        DOCUMENT_DATA_FOLDER / document_id
    )

    # Delete original PDF
    if pdf_path.exists():
        pdf_path.unlink()

    # Delete extracted text, FAISS index and metadata
    if storage_dir.exists():
        shutil.rmtree(storage_dir)

    print(
        f"Document deleted: "
        f"{metadata['original_filename']}"
    )

    return True
