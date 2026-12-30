
import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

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
from app_logging import get_logger
from processing_cancellation import (
    CancellationSignal,
    ProcessingCancelledError,
    check_cancellation,
    wait_with_cancellation,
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

OCR_CHECKPOINT_FILENAME = "ocr_checkpoint.json"
OCR_CHECKPOINT_VERSION = 1

DEFAULT_PDF_PATH = "sample_pdfs/pipeline_processing.pdf"
DEFAULT_OUTPUT_FOLDER = "extracted_results"

logger = get_logger("full_pdf_ocr")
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

def extract_page_with_gemini(
    image_bytes,
    page_number,
    cancellation_signal: CancellationSignal = None,
):

    check_cancellation(cancellation_signal)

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
        check_cancellation(cancellation_signal)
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
        cancellation_signal=cancellation_signal,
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
# 4. CHECKPOINT & ATOMIC OUTPUT HELPERS
# ==========================================

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_pdf_file(pdf_path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(pdf_path, "rb") as file:
        while True:
            chunk = file.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _validate_output_dir(output_dir: Path, *, create_dir: bool = True) -> Path:
    import document_manager

    abs_dir = Path(os.path.abspath(str(output_dir)))
    if document_manager._is_link_or_junction(abs_dir):
        raise ValueError("OCR output directory cannot be a symbolic link or junction.")
    if create_dir:
        abs_dir.mkdir(parents=True, exist_ok=True)
    elif not abs_dir.exists():
        raise FileNotFoundError(f"OCR output directory does not exist: {abs_dir.name}")
    if not abs_dir.is_dir() or document_manager._is_link_or_junction(abs_dir):
        raise ValueError("OCR output path is not a valid directory.")
    return abs_dir


def _quarantine_invalid_checkpoint(
    checkpoint_path: Path,
    output_dir: Path,
    reason: str,
) -> None:
    import document_manager

    logger.warning("Incompatible or malformed OCR checkpoint quarantined (%s).", reason)
    if document_manager._is_link_or_junction(checkpoint_path):
        raise ValueError("OCR checkpoint path cannot be a symbolic link or junction.")
    if not checkpoint_path.exists():
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    quarantine_name = f"ocr_checkpoint.invalid.{stamp}.{uuid.uuid4().hex[:8]}.json"
    quarantine_path = document_manager.resolve_managed_path(
        output_dir / quarantine_name,
        output_dir,
        require_prefix="ocr_checkpoint.invalid.",
    )
    os.replace(checkpoint_path, quarantine_path)


def _load_and_validate_ocr_checkpoint(
    output_dir: Path,
    *,
    document_id: str | None,
    pdf_sha256: str,
    total_pages: int,
    dpi: int,
    model_name: str,
) -> dict[int, dict[str, Any]]:
    """
    Load and strictly validate `ocr_checkpoint.json` inside `output_dir`.
    Reuses only completed pages matching the exact PDF hash, page count, DPI,
    model name, and document ID. Quarantines malformed or mismatched checkpoints.
    """
    import document_manager

    checkpoint_path = document_manager.resolve_managed_path(
        output_dir / OCR_CHECKPOINT_FILENAME,
        output_dir,
        require_prefix=OCR_CHECKPOINT_FILENAME,
    )
    if document_manager._is_link_or_junction(checkpoint_path):
        raise ValueError("OCR checkpoint file cannot be a symbolic link or junction.")
    if not checkpoint_path.exists():
        return {}

    try:
        raw_text = checkpoint_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        _quarantine_invalid_checkpoint(checkpoint_path, output_dir, type(exc).__name__)
        return {}

    if not isinstance(data, dict):
        _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "root_not_dict")
        return {}

    version = data.get("version")
    if isinstance(version, bool) or version != OCR_CHECKPOINT_VERSION:
        _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "version_mismatch")
        return {}

    expected_doc_id = str(document_id).strip() if document_id is not None else None
    if data.get("document_id") != expected_doc_id:
        _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "document_id_mismatch")
        return {}

    stored_sha = data.get("pdf_sha256")
    if not isinstance(stored_sha, str) or stored_sha.lower() != pdf_sha256.lower():
        _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "pdf_fingerprint_mismatch")
        return {}

    stored_dpi = data.get("dpi")
    if isinstance(stored_dpi, bool) or stored_dpi != int(dpi):
        _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "dpi_mismatch")
        return {}

    if data.get("model") != model_name:
        _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "model_mismatch")
        return {}

    stored_total = data.get("total_pages")
    if isinstance(stored_total, bool) or stored_total != int(total_pages):
        _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "total_pages_mismatch")
        return {}

    raw_pages = data.get("pages")
    if not isinstance(raw_pages, dict):
        _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "pages_not_dict")
        return {}

    validated_pages: dict[int, dict[str, Any]] = {}
    for key, rec in raw_pages.items():
        if not isinstance(key, str) or not key.isdigit():
            _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "invalid_page_key")
            return {}
        page_num = int(key)
        if str(page_num) != key or page_num < 1 or page_num > total_pages:
            _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "page_key_out_of_range")
            return {}
        if not isinstance(rec, dict) or rec.get("page_number") != page_num:
            _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "invalid_page_record")
            return {}

        status = rec.get("status")
        if status == "completed":
            text_val = rec.get("text")
            if not isinstance(text_val, str) or not text_val.strip():
                _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "invalid_completed_text")
                return {}
            validated_pages[page_num] = {
                "page_number": page_num,
                "status": "completed",
                "text": text_val,
            }
        elif status == "failed":
            err_val = rec.get("error")
            if not isinstance(err_val, str) or not err_val.strip():
                _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "invalid_failed_error")
                return {}
            validated_pages[page_num] = {
                "page_number": page_num,
                "status": "failed",
                "error": err_val,
            }
        else:
            _quarantine_invalid_checkpoint(checkpoint_path, output_dir, "invalid_page_status")
            return {}

    return validated_pages


def _save_ocr_checkpoint(
    output_dir: Path,
    *,
    document_id: str | None,
    pdf_sha256: str,
    total_pages: int,
    dpi: int,
    model_name: str,
    pages_by_num: dict[int, dict[str, Any]],
    create_dir: bool = True,
) -> Path:
    """Persist `ocr_checkpoint.json` atomically via Stage 6.3A writer."""
    import document_manager

    ordered_pages = {
        str(p): pages_by_num[p]
        for p in sorted(pages_by_num)
    }
    payload = {
        "version": OCR_CHECKPOINT_VERSION,
        "document_id": str(document_id).strip() if document_id is not None else None,
        "pdf_sha256": pdf_sha256,
        "dpi": int(dpi),
        "model": model_name,
        "total_pages": int(total_pages),
        "pages": ordered_pages,
        "updated_at": _utc_now_iso(),
    }
    checkpoint_path = output_dir / OCR_CHECKPOINT_FILENAME
    return document_manager.atomic_write_text(
        checkpoint_path,
        json.dumps(payload, ensure_ascii=False, indent=2),
        allowed_dir=output_dir,
        require_prefix=OCR_CHECKPOINT_FILENAME,
        create_dir=create_dir,
    )


# ==========================================
# 5. PROCESS ANY PDF (RESUMABLE & CANCELLABLE)
# ==========================================

def process_pdf(
    pdf_path,
    output_folder=DEFAULT_OUTPUT_FOLDER,
    progress_callback=None,
    *,
    cancellation_signal: CancellationSignal = None,
    document_id: str | None = None,
    lease_check: Callable[[], None] | None = None,
    create_output_dir: bool = True,
):
    import document_manager

    check_cancellation(cancellation_signal)
    if lease_check is not None:
        lease_check()

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if not str(pdf_path).lower().endswith(".pdf"):
        raise ValueError("Only PDF files are supported.")

    with open(pdf_path, "rb") as f:
        header = f.read(1024)
    if not header or not header.lstrip(b"\xef\xbb\xbf \t\r\n").startswith(b"%PDF-"):
        raise ValueError("Invalid PDF signature: file does not start with %PDF-.")

    output_dir = _validate_output_dir(Path(output_folder), create_dir=create_output_dir)
    pdf_sha256 = _sha256_pdf_file(pdf_path)

    text_output = os.path.join(
        str(output_dir),
        "extracted_text.txt",
    )
    report_output = os.path.join(
        str(output_dir),
        "extraction_report.txt",
    )
    checkpoint_path_str = os.path.join(
        str(output_dir),
        OCR_CHECKPOINT_FILENAME,
    )

    document = fitz.open(pdf_path)

    try:
        if getattr(document, "is_encrypted", False) or getattr(document, "needs_pass", False):
            raise ValueError("Encrypted or password-protected PDFs are not supported.")

        total_pages = len(document)
        if total_pages <= 0:
            raise ValueError("The PDF contains zero pages.")

        checkpoint_pages = _load_and_validate_ocr_checkpoint(
            output_dir,
            document_id=document_id,
            pdf_sha256=pdf_sha256,
            total_pages=total_pages,
            dpi=DPI,
            model_name=MODEL_NAME,
        )

        reused_count = sum(
            1 for rec in checkpoint_pages.values() if rec.get("status") == "completed"
        )
        logger.info(
            "Starting PDF OCR extraction (%s pages, DPI=%s, batch_size=%s, checkpoint_reused=%s).",
            total_pages,
            DPI,
            BATCH_SIZE,
            reused_count,
        )

        for batch_start in range(0, total_pages, BATCH_SIZE):
            check_cancellation(cancellation_signal)
            batch_end = min(batch_start + BATCH_SIZE, total_pages)
            logger.info("Processing OCR pages %s to %s of %s.", batch_start + 1, batch_end, total_pages)
            batch_called_gemini = False

            for page_index in range(batch_start, batch_end):
                page_number = page_index + 1
                check_cancellation(cancellation_signal)

                existing_rec = checkpoint_pages.get(page_number)
                if (
                    existing_rec is not None
                    and existing_rec.get("status") == "completed"
                    and isinstance(existing_rec.get("text"), str)
                    and existing_rec["text"].strip()
                ):
                    if progress_callback:
                        progress_callback(
                            page_number,
                            total_pages,
                            f"Reused cached OCR for page {page_number}",
                        )
                    continue

                batch_called_gemini = True
                page_text: str | None = None
                ocr_failed_error: str | None = None

                try:
                    page = document.load_page(page_index)
                    image_bytes = convert_page_to_image(page)
                    check_cancellation(cancellation_signal)

                    page_text = extract_page_with_gemini(
                        image_bytes,
                        page_number,
                        cancellation_signal=cancellation_signal,
                    )
                except ProcessingCancelledError:
                    # Preserve valid prior checkpoints cleanly and never record cancellation as page failure
                    raise
                except Exception as error:
                    ocr_failed_error = sanitize_error_message(error)

                if ocr_failed_error is not None:
                    logger.warning("Page %s OCR failed: %s", page_number, ocr_failed_error)
                    checkpoint_pages[page_number] = {
                        "page_number": page_number,
                        "status": "failed",
                        "error": ocr_failed_error,
                    }
                    if lease_check is not None:
                        lease_check()
                    _save_ocr_checkpoint(
                        output_dir,
                        document_id=document_id,
                        pdf_sha256=pdf_sha256,
                        total_pages=total_pages,
                        dpi=DPI,
                        model_name=MODEL_NAME,
                        pages_by_num=checkpoint_pages,
                        create_dir=create_output_dir,
                    )
                else:
                    checkpoint_pages[page_number] = {
                        "page_number": page_number,
                        "status": "completed",
                        "text": page_text,
                    }
                    if lease_check is not None:
                        lease_check()
                    _save_ocr_checkpoint(
                        output_dir,
                        document_id=document_id,
                        pdf_sha256=pdf_sha256,
                        total_pages=total_pages,
                        dpi=DPI,
                        model_name=MODEL_NAME,
                        pages_by_num=checkpoint_pages,
                        create_dir=create_output_dir,
                    )
                    logger.debug("Page %s extracted successfully.", page_number)

                if progress_callback:
                    progress_callback(
                        page_number,
                        total_pages,
                        f"Processed page {page_number}",
                    )

            if batch_end < total_pages and batch_called_gemini:
                wait_with_cancellation(BATCH_DELAY, cancellation_signal)

    finally:
        document.close()

    # Final cancellation check before publishing assembled text & report
    check_cancellation(cancellation_signal)

    # Assemble complete_text and failed_pages in canonical 1..total_pages order
    extracted_content = [
        "AI-BASED PDF QUESTION ANSWERING SYSTEM\n",
        "COMPLETE PDF EXTRACTION\n",
        "=" * 60 + "\n",
    ]
    successful_pages = 0
    failed_pages: list[tuple[int, str]] = []

    for page_number in range(1, total_pages + 1):
        rec = checkpoint_pages.get(page_number)
        if rec is not None and rec.get("status") == "completed":
            extracted_content.append(
                "\n\n"
                + "=" * 60
                + f"\nPAGE {page_number}\n"
                + "=" * 60
                + "\n\n"
                + rec["text"]
            )
            successful_pages += 1
        else:
            err_msg = (
                str(rec.get("error"))
                if isinstance(rec, dict) and rec.get("error")
                else "Page extraction did not complete."
            )
            failed_pages.append((page_number, err_msg))
            extracted_content.append(
                "\n\n"
                + "=" * 60
                + f"\nPAGE {page_number}\n"
                + "=" * 60
                + f"\n\n[EXTRACTION FAILED: {err_msg}]\n"
            )

    complete_text = "\n".join(extracted_content)

    # Atomically publish extracted_text.txt after fencing checks
    check_cancellation(cancellation_signal)
    if lease_check is not None:
        lease_check()

    document_manager.atomic_write_text(
        Path(text_output),
        complete_text,
        allowed_dir=output_dir,
        require_prefix="extracted_text.txt",
        create_dir=create_output_dir,
    )

    # Atomically publish extraction_report.txt without exposing full host filesystem path
    pdf_filename = Path(pdf_path).name
    report_lines = [
        "PDF EXTRACTION REPORT",
        "=" * 40,
        f"PDF file: {pdf_filename}",
        f"Total pages: {total_pages}",
        f"Successful pages: {successful_pages}",
        f"Failed pages: {len(failed_pages)}",
        f"DPI: {DPI}",
        f"OCR model: {MODEL_NAME}",
        f"Unresolved failed pages: {'Yes' if failed_pages else 'No'}",
        "",
        "FAILED PAGE DETAILS:",
    ]
    if failed_pages:
        for page_number, error in failed_pages:
            report_lines.append(f"Page {page_number}: {error}")
    else:
        report_lines.append("No failed pages.")
    report_text = "\n".join(report_lines) + "\n"

    check_cancellation(cancellation_signal)
    if lease_check is not None:
        lease_check()

    document_manager.atomic_write_text(
        Path(report_output),
        report_text,
        allowed_dir=output_dir,
        require_prefix="extraction_report.txt",
        create_dir=create_output_dir,
    )

    logger.info(
        "PDF OCR completed: total=%s, successful=%s, failed=%s.",
        total_pages,
        successful_pages,
        len(failed_pages),
    )

    return {
        "text": complete_text,
        "total_pages": total_pages,
        "successful_pages": successful_pages,
        "failed_pages": failed_pages,
        "has_unresolved_failed_pages": bool(failed_pages),
        "text_path": text_output,
        "report_path": report_output,
        "checkpoint_path": checkpoint_path_str,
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
