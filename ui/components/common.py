"""
Shared UI helper components: page headers, empty states, and multi-stage PDF upload flow.
"""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any

import streamlit as st

from db.config import is_postgres_mode
from ui.services import (
    get_max_upload_size_mb,
    ingest_pdf,
    log_and_format_error,
    submit_pdf_for_background_processing,
)
from ui.state import open_document_workspace
from ui.theme import lucide_icon


def has_streamlit_runtime() -> bool:
    """Return True only when running inside an active Streamlit ScriptRunContext."""
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:
        return False


def run_live_section(
    render_fn: Callable[[], None],
    *,
    active: bool,
    interval_seconds: int = 3,
) -> None:
    """Auto-refresh a UI section with ``st.fragment`` while background work is active."""
    if active and has_streamlit_runtime() and callable(getattr(st, "fragment", None)):
        @st.fragment(run_every=interval_seconds)
        def _live_fragment() -> None:
            render_fn()

        _live_fragment()
        return
    render_fn()


def render_worker_status_banner(
    *,
    queued_count: int,
    running_count: int,
    refresh_seconds: int = 3,
) -> None:
    """Render a clear status notice explaining standalone worker execution and auto-refresh."""
    if running_count > 0:
        icon_html = lucide_icon("cpu", size=16, color="#4F46E5")
        st.html(
            f"""
            <div style="display:flex;align-items:center;gap:10px;padding:0.7rem 0.95rem;
                        background:#EEF2FF;border:1px solid #C7D2FE;border-radius:10px;
                        margin-bottom:0.85rem;color:#312E81;font-size:0.83rem;">
                {icon_html}
                <div>
                    <strong>Background worker active:</strong>
                    Processing your document queue now. Progress updates automatically every {int(refresh_seconds)}s.
                </div>
            </div>
            """
        )
    elif queued_count > 0:
        icon_html = lucide_icon("info", size=16, color="#B45309")
        st.html(
            f"""
            <div style="display:flex;align-items:flex-start;gap:10px;padding:0.75rem 0.95rem;
                        background:#FFFBEB;border:1px solid #FDE68A;border-radius:10px;
                        margin-bottom:0.85rem;color:#78350F;font-size:0.83rem;line-height:1.45;">
                <div style="margin-top:1px;">{icon_html}</div>
                <div>
                    <strong>Waiting for background worker:</strong>
                    In PostgreSQL mode, queued jobs are processed by the standalone worker process.
                    Start it in a second terminal with
                    <code style="background:rgba(120,53,15,0.08);padding:1px 6px;border-radius:5px;">.\\venv\\Scripts\\python.exe worker.py</code>
                    if it is not already running. This view refreshes automatically every {int(refresh_seconds)}s.
                </div>
            </div>
            """
        )


def render_page_header(title: str, subtitle: str, badge: str | None = None) -> None:
    """Render a consistent SaaS page header."""
    badge_html = ""
    if badge:
        badge_html = (
            f'<span class="status-pill status-pill-accent">{html.escape(badge)}</span>'
        )
    st.html(
        f"""
        <div class="page-header">
            <div>
                <h1 class="page-header-title">{html.escape(title)}</h1>
                <p class="page-header-sub">{html.escape(subtitle)}</p>
            </div>
            <div>{badge_html}</div>
        </div>
        """
    )


def render_empty_state(
    icon_name: str,
    title: str,
    description: str,
) -> None:
    """Render a clean SaaS empty state card."""
    icon_svg = lucide_icon(icon_name, size=22, color="#6366F1")
    st.html(
        f"""
        <div class="empty-state">
            <div class="empty-state-icon">{icon_svg}</div>
            <h3>{html.escape(title)}</h3>
            <p>{html.escape(description)}</p>
        </div>
        """
    )


def _render_pipeline_stages(
    stage_box: Any,
    ocr_state: str,
    embed_state: str,
    faiss_state: str,
    ocr_detail: str = "",
) -> None:
    """Render live OCR, Embedding, and FAISS indexing status pills."""
    def _badge(label: str, state: str, detail: str = "") -> str:
        if state == "done":
            cls = "status-pill-success"
            txt = f"{label}: Complete"
        elif state == "active":
            cls = "status-pill-accent"
            txt = f"{label}: {detail or 'In progress...'}"
        else:
            cls = "status-pill-muted"
            txt = f"{label}: Waiting"
        return f'<span class="status-pill {cls}">{html.escape(txt)}</span>'

    stage_box.html(
        f"""
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:0.5rem;">
            {_badge("1. Gemini OCR", ocr_state, ocr_detail)}
            {_badge("2. Embeddings", embed_state, "Generating vectors...")}
            {_badge("3. FAISS Index", faiss_state, "Building index...")}
        </div>
        """
    )


def render_pdf_upload_widget(uploader_key: str) -> None:
    """
    Render the drag-and-drop PDF upload panel with actual server config info
    and live OCR + Embedding + FAISS indexing progress.
    """
    max_mb = get_max_upload_size_mb()
    cloud_svg = lucide_icon("upload-cloud", size=19, color="#6366F1")
    shield_svg = lucide_icon("shield", size=13, color="#10B981")

    st.html(
        f"""
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:0.75rem;">
            <div style="display:flex;align-items:center;gap:10px;">
                <div style="width:35px;height:35px;border-radius:10px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;">
                    {cloud_svg}
                </div>
                <div>
                    <div style="font-weight:600;font-size:0.96rem;color:#111827;">Upload PDF Document</div>
                    <div style="font-size:0.81rem;color:#64748B;">Drag and drop a PDF file here, or click Browse files</div>
                </div>
            </div>
            <div style="display:flex;align-items:center;gap:7px;flex-wrap:wrap;">
                <span class="status-pill status-pill-muted">Supported: PDF (.pdf)</span>
                <span class="status-pill status-pill-accent">Max upload: {max_mb} MB</span>
                <span class="status-pill status-pill-success">{shield_svg} Isolated FAISS Store</span>
            </div>
        </div>
        """
    )

    uploaded_file = st.file_uploader(
        "Drop PDF file here or click Browse files",
        type=["pdf"],
        accept_multiple_files=False,
        key=uploader_key,
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        size_mb = len(raw_bytes) / (1024 * 1024)
        size_label = f"{size_mb:.2f} MB" if size_mb >= 0.1 else f"{len(raw_bytes) / 1024:.1f} KB"
        pg_mode = is_postgres_mode()
        ready_hint = (
            "Queued for background OCR & FAISS indexing"
            if pg_mode
            else "Ready for OCR & FAISS indexing"
        )
        action_label = "Upload & Queue" if pg_mode else "Process & Open"

        col_info, col_action = st.columns([3.1, 1.25], vertical_alignment="center")
        with col_info:
            file_icon = lucide_icon("file-text", size=16, color="#6366F1")
            st.html(
                f"""
                <div style="display:flex;align-items:center;gap:10px;padding:0.6rem 0.85rem;background:#F8FAFC;border:1px solid #E5E7EB;border-radius:10px;">
                    {file_icon}
                    <div style="min-width:0;">
                        <div style="font-weight:600;font-size:0.87rem;color:#111827;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                            {html.escape(uploaded_file.name)}
                        </div>
                        <div style="font-size:0.77rem;color:#64748B;">Selected · {size_label} · {ready_hint}</div>
                    </div>
                </div>
                """
            )
        with col_action:
            process_clicked = st.button(
                action_label,
                type="primary",
                icon=":material/bolt:",
                width="stretch",
                key=f"{uploader_key}_process_btn",
            )

        if process_clicked:
            _run_ingestion_pipeline(uploaded_file)


def _run_ingestion_pipeline(uploaded_file: Any) -> None:
    """
    Handle PDF upload completion:
    - In PostgreSQL mode: validate/save PDF and enqueue an `ocr_index` background
      job without running OCR, embeddings, or FAISS inside the Streamlit request.
    - In local mode: preserve existing synchronous OCR + embedding + FAISS ingestion.
    """
    if is_postgres_mode():
        try:
            with st.spinner("Validating PDF and queuing background processing..."):
                queued_res = submit_pdf_for_background_processing(uploaded_file)
            doc_name = queued_res["document"]["original_filename"]
            pages = queued_res["document"].get("total_pages", 0)
            st.session_state["upload_queued_notice"] = (
                f"Uploaded '{doc_name}' ({pages} pages) and queued background OCR & indexing."
            )
            st.toast(
                f"Queued {doc_name} for background processing.",
                icon=":material/schedule:",
            )
            st.rerun()
        except Exception as exc:
            st.error(log_and_format_error("PDF upload and queuing", exc))
        return

    progress_bar = st.progress(0.0)
    stage_box = st.empty()
    _render_pipeline_stages(stage_box, "active", "pending", "pending", "Starting...")

    def on_progress(current: int, total: int, message: str) -> None:
        ratio = min(0.8, max(0.05, (current / max(1, total)) * 0.8))
        progress_bar.progress(ratio)
        if current < total:
            _render_pipeline_stages(
                stage_box,
                "active",
                "pending",
                "pending",
                f"Page {current}/{total}",
            )
        else:
            # OCR finished; backend now proceeds to embeddings & FAISS indexing
            _render_pipeline_stages(
                stage_box,
                "done",
                "active",
                "active",
            )

    try:
        with st.spinner("Processing PDF document..."):
            metadata = ingest_pdf(
                uploaded_file,
                progress_callback=on_progress,
            )
        progress_bar.progress(1.0)
        _render_pipeline_stages(stage_box, "done", "done", "done")
        open_document_workspace(metadata, force_new_chat=True)
        st.toast(
            f"{metadata['original_filename']} indexed ({metadata.get('total_chunks', 0)} chunks).",
            icon=":material/check_circle:",
        )
        st.rerun()
    except Exception as exc:
        progress_bar.empty()
        stage_box.empty()
        st.error(log_and_format_error("PDF upload and indexing", exc))
