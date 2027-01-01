
import hashlib
import json
import os
import re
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

# Thresholds for reliable native PyMuPDF text extraction vs Vision OCR fallback
MIN_NATIVE_CHARS = 80
MIN_NATIVE_WORDS = 14
MAX_TEXT_GARBAGE_RATIO = 0.05
SIGNIFICANT_IMAGE_AREA_RATIO = 0.25
BLANK_MAX_VECTOR_DRAWINGS = 6
BLANK_MAX_DRAWING_AREA_RATIO = 0.03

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
    You are extracting all visible content from page {page_number} of a PDF document.
    The document may be academic research, technical documentation, a financial or
    business report, a table-heavy form, an illustrated manual, or scanned notes.

    Follow these extraction rules carefully:

    1. MULTI-COLUMN & READING ORDER
    - Preserve logical reading order: process top full-width headers/titles first,
      then read multi-column layouts column-by-column (top-to-bottom within the
      left column before moving to the right column), then bottom footers/notes.

    2. PRINTED TEXT & TECHNICAL IDENTIFIERS
    - Extract all headings, paragraphs, bullet lists, numbered lists, and footnotes.
    - Preserve exact wording, dates, currency amounts, percentages, version numbers,
      code identifiers (snake_case, camelCase, CLI flags), URLs, and units.

    3. TABLES & STRUCTURED DATA
    - Preserve every visible table row-by-row using Markdown pipe table syntax
      (| Column 1 | Column 2 |) with the header row and separator row intact.
    - Do not flatten table columns into unrelated prose or drop numerical cells.

    4. DIAGRAMS, CHARTS & FIGURES
    - Transcribe diagram labels, flowchart node text, axis titles, legends,
      data callouts, and figure captions faithfully when visual elements appear.

    5. MATHEMATICAL EXPRESSIONS & HANDWRITTEN NOTES
    - Use accurate LaTeX notation for displayed or inline mathematical expressions,
      preserving subscripts, superscripts, limits, Greek symbols, and units.
    - Transcribe legible handwritten annotations or calculations without altering them.

    STRICT ACCURACY:
    - Do not summarize, paraphrase, interpret, or invent missing content.
    - Mark genuinely illegible text as [unclear].
    - Omit empty boilerplate; write "None" only under sections with no content.

    Return the extracted content in this structure:

    PAGE NUMBER: {page_number}

    [PRINTED TEXT]
    ...

    [TABLES & DIAGRAMS]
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
# 3B. NATIVE PYMUPDF EXTRACTION & PAGE CLASSIFICATION
# ==========================================

_CID_GARBAGE_RE = re.compile(r"\(cid:\d+\)", flags=re.IGNORECASE)
_MATH_GLYPH_RE = re.compile(r"[=+\-*/^∑∫∏√≤≥≠≈∈∉∀∃∇∂παβγδεθλμστωΔΣΩΦΨ()\[\]{}]")


def _format_table_as_markdown(rows: list[list[Any]]) -> str:
    """Format PyMuPDF extracted table rows as clean Markdown pipe table."""
    if not rows:
        return ""
    cleaned_rows: list[list[str]] = []
    for raw_row in rows:
        if not raw_row:
            continue
        cells = [" ".join(str(c or "").split()) for c in raw_row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""

    num_cols = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (num_cols - len(r)) for r in cleaned_rows]
    # Drop columns that are empty across every row (e.g. drawing spacer columns)
    keep_cols = [c for c in range(num_cols) if any(row[c] for row in padded)]
    if not keep_cols:
        return ""
    compact = [[row[c] for c in keep_cols] for row in padded]
    if len(compact) < 2 or len(compact[0]) < 2:
        return ""

    header = "| " + " | ".join(cell or " " for cell in compact[0]) + " |"
    if len(compact) == 1:
        return header
    sep = "| " + " | ".join("---" for _ in compact[0]) + " |"
    body = ["| " + " | ".join(cell or " " for cell in row) + " |" for row in compact[1:]]
    return "\n".join([header, sep] + body)


def _point_in_bbox(cx: float, cy: float, bbox: tuple[float, float, float, float], pad: float = 3.0) -> bool:
    return (bbox[0] - pad) <= cx <= (bbox[2] + pad) and (bbox[1] - pad) <= cy <= (bbox[3] + pad)


def _order_blocks_column_aware(
    items: list[dict[str, Any]],
    page_width: float,
) -> tuple[list[dict[str, Any]], bool]:
    """
    Sort extracted page blocks & tables cleanly, separating full-width headers/footers
    and reading two-column spans left-column-first then right-column.
    """
    if len(items) <= 1 or page_width <= 0:
        return sorted(items, key=lambda b: (b["y0"], b["x0"])), False

    mid_x = page_width * 0.5
    tol = max(10.0, page_width * 0.04)
    wide_thresh = page_width * 0.58

    full_blocks: list[dict[str, Any]] = []
    left_blocks: list[dict[str, Any]] = []
    right_blocks: list[dict[str, Any]] = []

    for item in items:
        width = item["x1"] - item["x0"]
        spans_center = item["x0"] < (mid_x - tol) and item["x1"] > (mid_x + tol)
        if spans_center or width >= wide_thresh:
            full_blocks.append(item)
        elif item["x1"] <= (mid_x + tol):
            left_blocks.append(item)
        elif item["x0"] >= (mid_x - tol):
            right_blocks.append(item)
        else:
            full_blocks.append(item)

    is_multi_column = False
    if len(left_blocks) >= 2 and len(right_blocks) >= 2:
        l_top = min(b["y0"] for b in left_blocks)
        l_bot = max(b["y1"] for b in left_blocks)
        r_top = min(b["y0"] for b in right_blocks)
        r_bot = max(b["y1"] for b in right_blocks)
        overlap_y = min(l_bot, r_bot) - max(l_top, r_top)
        if overlap_y > 12.0:
            is_multi_column = True

    if not is_multi_column:
        return sorted(items, key=lambda b: (round(b["y0"], 1), round(b["x0"], 1))), False

    # Reclassify short left/right-aligned headers or footers lying clearly above/below
    # the opposite column's vertical span so footers aren't pulled before the right column.
    paired_left: list[dict[str, Any]] = []
    paired_right: list[dict[str, Any]] = []
    r_min_y0 = min(b["y0"] for b in right_blocks)
    r_max_y1 = max(b["y1"] for b in right_blocks)
    l_min_y0 = min(b["y0"] for b in left_blocks)
    l_max_y1 = max(b["y1"] for b in left_blocks)

    for b in left_blocks:
        if b["y1"] < r_min_y0 - 15.0 or b["y0"] > r_max_y1 + 40.0:
            full_blocks.append(b)
        else:
            paired_left.append(b)
    for b in right_blocks:
        if b["y1"] < l_min_y0 - 15.0 or b["y0"] > l_max_y1 + 40.0:
            full_blocks.append(b)
        else:
            paired_right.append(b)

    if len(paired_left) < 1 or len(paired_right) < 1:
        return sorted(items, key=lambda b: (round(b["y0"], 1), round(b["x0"], 1))), False

    col_top = min(b["y0"] for b in paired_left + paired_right)
    col_bot = max(b["y1"] for b in paired_left + paired_right)

    top_full = sorted([b for b in full_blocks if b["y1"] <= col_top + 6.0], key=lambda b: (b["y0"], b["x0"]))
    mid_full = [b for b in full_blocks if b["y1"] > col_top + 6.0 and b["y0"] < col_bot - 6.0]
    bot_full = sorted([b for b in full_blocks if b["y0"] >= col_bot - 6.0], key=lambda b: (b["y0"], b["x0"]))

    if mid_full:
        # Interleaved wide span between multi-column regions -> preserve vertical band grouping conservatively
        return sorted(items, key=lambda b: (round(b["y0"], 1), round(b["x0"], 1))), True

    left_sorted = sorted(paired_left, key=lambda b: (b["y0"], b["x0"]))
    right_sorted = sorted(paired_right, key=lambda b: (b["y0"], b["x0"]))
    return top_full + left_sorted + right_sorted + bot_full, True


def extract_native_page_text(page) -> tuple[str, dict[str, Any]]:
    """
    Extract native selectable text from a PyMuPDF page with table preservation
    and multi-column reading-order reconstruction.
    """
    page_rect = page.rect
    page_width = float(page_rect.width) if page_rect else 0.0

    table_items: list[dict[str, Any]] = []
    table_bboxes: list[tuple[float, float, float, float]] = []
    try:
        found_tables = list(page.find_tables())
    except Exception:
        found_tables = []

    for tab in found_tables:
        try:
            md_table = _format_table_as_markdown(tab.extract())
            bbox = tuple(float(v) for v in tab.bbox)
        except Exception:
            continue
        if md_table and len(bbox) == 4:
            table_bboxes.append(bbox)
            table_items.append(
                {
                    "x0": bbox[0],
                    "y0": bbox[1],
                    "x1": bbox[2],
                    "y1": bbox[3],
                    "text": md_table,
                }
            )

    text_items: list[dict[str, Any]] = []
    try:
        raw_blocks = page.get_text("blocks")
    except Exception:
        raw_blocks = []

    for blk in raw_blocks:
        if len(blk) < 7 or blk[6] != 0:
            continue
        x0, y0, x1, y1, raw_blk_txt = float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]), str(blk[4] or "")
        cleaned_lines = [re.sub(r"[ \t]+", " ", ln.strip()) for ln in raw_blk_txt.splitlines() if ln.strip()]
        blk_text = "\n".join(cleaned_lines).strip()
        if not blk_text:
            continue
        cx = (x0 + x1) * 0.5
        cy = (y0 + y1) * 0.5
        if any(_point_in_bbox(cx, cy, tb) for tb in table_bboxes):
            continue
        text_items.append({"x0": x0, "y0": y0, "x1": x1, "y1": y1, "text": blk_text})

    combined_items = text_items + table_items
    ordered_items, multi_column = _order_blocks_column_aware(combined_items, page_width)
    native_text = "\n\n".join(item["text"] for item in ordered_items if item.get("text"))

    if not native_text.strip():
        try:
            fallback_txt = str(page.get_text("text", sort=True) or "").strip()
        except Exception:
            fallback_txt = ""
        native_text = fallback_txt

    return native_text.strip(), {
        "table_count": len(table_items),
        "multi_column": multi_column,
    }


def analyze_pdf_page(page, page_number: int = 1) -> dict[str, Any]:
    """
    Evaluate a PDF page independently to classify it as:
    - `blank`: genuinely empty or decorative border/whitespace only
    - `native_text`: reliable selectable PyMuPDF text (skip Vision OCR)
    - `ocr_needed`: scanned, image-only, sparse-diagram, or corrupted text (run Vision OCR)
    Preserves the physical 1-based `page_number`.
    """
    native_text, layout_meta = extract_native_page_text(page)
    non_ws = re.sub(r"\s+", "", native_text)
    char_count = len(non_ws)
    words = [w for w in re.split(r"\s+", native_text.strip()) if w]
    word_count = len(words)

    # Evaluate text integrity vs encoding corruption
    rep_count = non_ws.count("\ufffd")
    cid_hits = _CID_GARBAGE_RE.findall(native_text)
    cid_chars = sum(len(m) for m in cid_hits)
    ctrl_count = sum(1 for c in native_text if ord(c) < 32 and c not in ("\n", "\r", "\t"))
    garbage_ratio = (rep_count + cid_chars + ctrl_count) / max(1, char_count)
    alnum_count = sum(1 for c in non_ws if c.isalnum())
    math_count = len(_MATH_GLYPH_RE.findall(non_ws))
    valid_symbol_ratio = (alnum_count + math_count) / max(1, char_count)
    corrupted_text = char_count >= 15 and (
        garbage_ratio > MAX_TEXT_GARBAGE_RATIO or valid_symbol_ratio < 0.35
    )

    # Inspect raster image coverage & vector artwork
    page_rect = page.rect
    page_area = max(1.0, float(page_rect.width) * float(page_rect.height)) if page_rect else 1.0

    sig_image_count = 0
    total_img_area = 0.0
    try:
        image_infos = list(page.get_image_info(xrefs=True))
    except Exception:
        image_infos = []

    if image_infos:
        for info in image_infos:
            bbox = info.get("bbox")
            w_px = int(info.get("width") or 0)
            h_px = int(info.get("height") or 0)
            bbox_area = 0.0
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                bbox_area = max(0.0, float(bbox[2]) - float(bbox[0])) * max(0.0, float(bbox[3]) - float(bbox[1]))
            area_ratio = bbox_area / page_area
            if (w_px >= 48 and h_px >= 48 and area_ratio >= 0.01) or area_ratio >= 0.04:
                sig_image_count += 1
                total_img_area += bbox_area
    else:
        try:
            raw_imgs = list(page.get_images(full=True))
        except Exception:
            raw_imgs = []
        for img in raw_imgs:
            xref = img[0]
            w_px = int(img[2] or 0) if len(img) > 2 else 0
            h_px = int(img[3] or 0) if len(img) > 3 else 0
            rects = []
            try:
                rects = list(page.get_image_rects(xref))
            except Exception:
                rects = []
            area_sum = sum(max(0.0, float(r.width) * float(r.height)) for r in rects)
            area_ratio = area_sum / page_area
            if (w_px >= 48 and h_px >= 48 and (not rects or area_ratio >= 0.01)) or area_ratio >= 0.04:
                sig_image_count += 1
                total_img_area += area_sum if area_sum > 0 else page_area * 0.25

    image_area_ratio = min(1.0, total_img_area / page_area)

    drawing_count = 0
    drawing_area = 0.0
    try:
        drawings = list(page.get_drawings())
    except Exception:
        drawings = []
    for d in drawings:
        d_rect = d.get("rect")
        if d_rect is None:
            continue
        d_area = max(0.0, float(d_rect.width) * float(d_rect.height))
        # Ignore full-page solid background fills when estimating decorative vs diagram vector strokes
        if d_area >= page_area * 0.90:
            continue
        drawing_count += 1
        drawing_area += d_area
    drawing_area_ratio = min(1.0, drawing_area / page_area)

    has_visual_content = (
        image_area_ratio >= SIGNIFICANT_IMAGE_AREA_RATIO
        or (sig_image_count >= 1 and char_count < 160)
        or (drawing_count >= 12 and drawing_area_ratio >= 0.08)
    )

    if (
        char_count <= 3
        and not any(c.isalnum() for c in non_ws)
        and sig_image_count == 0
        and (drawing_count <= BLANK_MAX_VECTOR_DRAWINGS or drawing_area_ratio < BLANK_MAX_DRAWING_AREA_RATIO)
    ):
        classification = "blank"
        reason = "blank_or_decorative"
    elif corrupted_text:
        classification = "ocr_needed"
        reason = "corrupted_text"
    elif char_count < MIN_NATIVE_CHARS or word_count < MIN_NATIVE_WORDS:
        classification = "ocr_needed"
        reason = (
            "scanned_or_image_only"
            if (sig_image_count > 0 or has_visual_content)
            else "insufficient_text"
        )
    elif has_visual_content and image_area_ratio >= 0.45 and word_count < 40:
        classification = "ocr_needed"
        reason = "visual_diagram_sparse_text"
    else:
        classification = "native_text"
        reason = "sufficient_native_text"

    return {
        "page_number": int(page_number),
        "classification": classification,
        "reason": reason,
        "native_text": native_text,
        "char_count": char_count,
        "word_count": word_count,
        "image_area_ratio": round(image_area_ratio, 4),
        "has_visual_content": has_visual_content,
        "corrupted_text": corrupted_text,
        "table_count": layout_meta["table_count"],
        "multi_column": layout_meta["multi_column"],
    }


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
            entry: dict[str, Any] = {
                "page_number": page_num,
                "status": "completed",
                "text": text_val,
            }
            if isinstance(rec.get("extraction_method"), str) and rec.get("extraction_method"):
                entry["extraction_method"] = rec["extraction_method"]
            validated_pages[page_num] = entry
        elif status == "blank":
            entry = {
                "page_number": page_num,
                "status": "blank",
                "extraction_method": "blank",
            }
            validated_pages[page_num] = entry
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
            1 for rec in checkpoint_pages.values() if rec.get("status") in ("completed", "blank")
        )
        logger.info(
            "Starting selective PDF extraction (%s pages, DPI=%s, batch_size=%s, checkpoint_reused=%s).",
            total_pages,
            DPI,
            BATCH_SIZE,
            reused_count,
        )

        for batch_start in range(0, total_pages, BATCH_SIZE):
            check_cancellation(cancellation_signal)
            batch_end = min(batch_start + BATCH_SIZE, total_pages)
            logger.info("Evaluating pages %s to %s of %s.", batch_start + 1, batch_end, total_pages)
            batch_called_gemini = False

            for page_index in range(batch_start, batch_end):
                page_number = page_index + 1
                check_cancellation(cancellation_signal)

                existing_rec = checkpoint_pages.get(page_number)
                if existing_rec is not None and (
                    (
                        existing_rec.get("status") == "completed"
                        and isinstance(existing_rec.get("text"), str)
                        and existing_rec["text"].strip()
                    )
                    or existing_rec.get("status") == "blank"
                ):
                    if progress_callback:
                        progress_callback(
                            page_number,
                            total_pages,
                            f"Reused cached extraction for page {page_number}",
                        )
                    continue

                page = document.load_page(page_index)
                analysis = analyze_pdf_page(page, page_number=page_number)
                classification = analysis["classification"]

                if classification == "blank":
                    checkpoint_pages[page_number] = {
                        "page_number": page_number,
                        "status": "blank",
                        "extraction_method": "blank",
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
                    if progress_callback:
                        progress_callback(
                            page_number,
                            total_pages,
                            f"Skipped blank/decorative page {page_number}",
                        )
                    continue

                if classification == "native_text":
                    checkpoint_pages[page_number] = {
                        "page_number": page_number,
                        "status": "completed",
                        "extraction_method": "native_pymupdf",
                        "text": analysis["native_text"],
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
                    if progress_callback:
                        progress_callback(
                            page_number,
                            total_pages,
                            f"Extracted native text for page {page_number}",
                        )
                    continue

                batch_called_gemini = True
                page_text: str | None = None
                ocr_failed_error: str | None = None

                try:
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
                        "extraction_method": "gemini_vision",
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
                    logger.debug("Page %s extracted via Vision OCR successfully.", page_number)

                if progress_callback:
                    progress_callback(
                        page_number,
                        total_pages,
                        f"Processed page {page_number} (OCR)",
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
    native_pages = 0
    ocr_pages = 0
    blank_pages: list[int] = []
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
            if rec.get("extraction_method") == "native_pymupdf":
                native_pages += 1
            else:
                ocr_pages += 1
        elif rec is not None and rec.get("status") == "blank":
            blank_pages.append(page_number)
            extracted_content.append(
                "\n\n"
                + "=" * 60
                + f"\nPAGE {page_number}\n"
                + "=" * 60
                + "\n\n[BLANK PAGE]\n"
            )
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
        f"Native text pages: {native_pages}",
        f"Vision OCR pages: {ocr_pages}",
        f"Blank pages: {len(blank_pages)}",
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
        "PDF extraction completed: total=%s, successful=%s (native=%s, ocr=%s), blank=%s, failed=%s.",
        total_pages,
        successful_pages,
        native_pages,
        ocr_pages,
        len(blank_pages),
        len(failed_pages),
    )

    return {
        "text": complete_text,
        "total_pages": total_pages,
        "successful_pages": successful_pages,
        "native_pages": native_pages,
        "ocr_pages": ocr_pages,
        "blank_pages": blank_pages,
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
