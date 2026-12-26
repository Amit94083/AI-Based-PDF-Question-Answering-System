"""
Shared UI helper components: page headers, empty states, and PDF upload flow.
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from ui.services import get_max_upload_size_mb, ingest_pdf
from ui.state import open_document_workspace
from ui.theme import lucide_icon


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


def render_pdf_upload_widget(uploader_key: str) -> None:
    """
    Render the drag-and-drop PDF upload panel with actual server config info
    and live OCR + FAISS indexing progress.
    """
    max_mb = get_max_upload_size_mb()
    cloud_svg = lucide_icon("upload-cloud", size=20, color="#6366F1")
    shield_svg = lucide_icon("shield", size=14, color="#10B981")

    st.html(
        f"""
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:0.75rem;">
            <div style="display:flex;align-items:center;gap:10px;">
                <div style="width:36px;height:36px;border-radius:10px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;">
                    {cloud_svg}
                </div>
                <div>
                    <div style="font-weight:600;font-size:0.98rem;color:#111827;">Upload PDF Document</div>
                    <div style="font-size:0.82rem;color:#64748B;">Drag and drop your PDF or browse from your device</div>
                </div>
            </div>
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                <span class="status-pill status-pill-muted">Format: PDF (.pdf)</span>
                <span class="status-pill status-pill-accent">Max size: {max_mb} MB</span>
                <span class="status-pill status-pill-success">{shield_svg} Private Local Index</span>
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
        file_size_mb = len(uploaded_file.getvalue()) / (1024 * 1024)
        file_size_label = (
            f"{file_size_mb:.2f} MB"
            if file_size_mb >= 0.1
            else f"{len(uploaded_file.getvalue()) / 1024:.1f} KB"
        )

        col_info, col_action = st.columns([3, 1.2], vertical_alignment="center")
        with col_info:
            file_icon = lucide_icon("file-text", size=16, color="#6366F1")
            st.html(
                f"""
                <div style="display:flex;align-items:center;gap:10px;padding:0.65rem 0.9rem;background:#F8FAFC;border:1px solid #E5E7EB;border-radius:10px;">
                    {file_icon}
                    <div style="min-width:0;">
                        <div style="font-weight:600;font-size:0.88rem;color:#111827;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                            {html.escape(uploaded_file.name)}
                        </div>
                        <div style="font-size:0.78rem;color:#64748B;">Ready for extraction & FAISS indexing · {file_size_label}</div>
                    </div>
                </div>
                """
            )
        with col_action:
            process_clicked = st.button(
                "Analyze & Open",
                type="primary",
                icon=":material/bolt:",
                width="stretch",
                key=f"{uploader_key}_process_btn",
            )

        if process_clicked:
            _run_ingestion_pipeline(uploaded_file)


def _run_ingestion_pipeline(uploaded_file: Any) -> None:
    """Execute backend PDF extraction, embedding, and FAISS index creation."""
    progress_bar = st.progress(0.0)
    status_placeholder = st.empty()

    def on_progress(current: int, total: int, message: str) -> None:
        ratio = min(1.0, max(0.0, current / max(1, total)))
        progress_bar.progress(ratio)
        status_placeholder.caption(
            f"Extracting content & equations: {message} ({current}/{total} pages)"
        )

    try:
        with st.spinner("Running AI document pipeline (OCR, chunking, embeddings, FAISS)..."):
            metadata = ingest_pdf(
                uploaded_file,
                progress_callback=on_progress,
            )
        progress_bar.progress(1.0)
        status_placeholder.empty()
        open_document_workspace(metadata, force_new_chat=True)
        st.toast(f"{metadata['original_filename']} indexed successfully.", icon=":material/check_circle:")
        st.rerun()
    except Exception as exc:
        progress_bar.empty()
        status_placeholder.empty()
        st.error(f"Could not process PDF: {exc}")
