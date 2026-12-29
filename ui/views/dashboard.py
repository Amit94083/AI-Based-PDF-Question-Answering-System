"""
Main Dashboard View: Welcome Hero, PDF Upload Section, 4 Real Statistics Cards,
and Quick Access to Recent Documents.
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from ui.components.common import render_empty_state, render_pdf_upload_widget
from ui.services import (
    format_date_short,
    format_file_size,
    get_dashboard_stats,
)
from ui.state import open_document_workspace
from ui.theme import lucide_icon


def render_dashboard(documents: list[dict[str, Any]]) -> None:
    """Render the SaaS Dashboard landing view."""
    if st.session_state.pop("new_chat_notice", False):
        st.info("Upload and process a PDF below to start a new AI conversation.")

    sparkle_svg = lucide_icon("sparkles", size=14, color="#6366F1")

    # Welcome Hero
    st.html(
        f"""
        <div class="saas-hero">
            <div class="saas-hero-badge">
                {sparkle_svg}
                <span>Semantic Retrieval · Grounded Citations</span>
            </div>
            <h1>Your Documents. Your Answers. Powered by AI.</h1>
            <p>Upload your PDFs and get accurate, context-aware answers in seconds.</p>
        </div>
        """
    )

    # Four Statistics Cards (Real Data Only)
    stats = get_dashboard_stats(documents, st.session_state.conversations)

    vdb_color = "#10B981" if stats["vdb_healthy"] else "#F59E0B"
    vdb_bg = "rgba(16, 185, 129, 0.12)" if stats["vdb_healthy"] else "rgba(245, 158, 11, 0.12)"

    cards = [
        {
            "label": "Total Documents",
            "value": str(stats["total_documents"]),
            "sub": f"{stats['total_pages']} total pages indexed" if stats["total_documents"] else "No PDFs uploaded yet",
            "icon": "file-text",
            "color": "#6366F1",
            "bg": "rgba(99, 102, 241, 0.1)",
        },
        {
            "label": "Total Questions Asked",
            "value": str(stats["total_questions"]),
            "sub": "Across all document chats",
            "icon": "help-circle",
            "color": "#8B5CF6",
            "bg": "rgba(139, 92, 246, 0.1)",
        },
        {
            "label": "Total Conversations",
            "value": str(stats["total_conversations"]),
            "sub": "Saved interactive threads",
            "icon": "message-square",
            "color": "#0EA5E9",
            "bg": "rgba(14, 165, 233, 0.1)",
        },
        {
            "label": "Vector Database Status",
            "value": stats["vdb_status"],
            "sub": stats["vdb_detail"],
            "icon": "database",
            "color": vdb_color,
            "bg": vdb_bg,
        },
    ]

    cols = st.columns(4, gap="medium")
    for col, card in zip(cols, cards):
        with col:
            icon_svg = lucide_icon(card["icon"], size=18, color=card["color"])
            st.html(
                f"""
                <div class="stat-card">
                    <div class="stat-card-top">
                        <span class="stat-card-label">{html.escape(card['label'])}</span>
                        <div class="stat-card-icon" style="background:{card['bg']};">
                            {icon_svg}
                        </div>
                    </div>
                    <div class="stat-card-value">{html.escape(card['value'])}</div>
                    <div class="stat-card-sub">{html.escape(card['sub'])}</div>
                </div>
                """
            )

    st.markdown("<div style='height:1.25rem;'></div>", unsafe_allow_html=True)

    # Document Upload Section
    with st.container(border=True):
        render_pdf_upload_widget("dashboard_pdf_uploader")

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    # Recent Documents Quick Access
    hdr_col, btn_col = st.columns([4, 1], vertical_alignment="center")
    with hdr_col:
        st.markdown(
            '<div style="font-size:1.05rem;font-weight:700;color:#111827;margin:0.25rem 0 0.65rem 0;">Recent Documents</div>',
            unsafe_allow_html=True,
        )
    with btn_col:
        if documents:
            if st.button(
                "View All",
                type="tertiary",
                icon=":material/arrow_forward:",
                width="stretch",
                key="dash_view_all_docs",
            ):
                st.session_state.current_page = "My Documents"
                st.rerun()

    if not documents:
        render_empty_state(
            "book-open",
            "No documents in your workspace yet",
            "Upload your first PDF above to extract text & equations, build a FAISS semantic index, and start chatting with your document.",
        )
        return

    for doc in documents[:4]:
        doc_id = doc["document_id"]
        file_size = format_file_size(doc.get("pdf_path", ""), document_id=doc_id)
        date_str = format_date_short(doc.get("created_at"))
        file_svg = lucide_icon("file-text", size=18, color="#6366F1")

        with st.container(border=True):
            c1, c2, c3 = st.columns([4.5, 1.5, 1.3], vertical_alignment="center")
            with c1:
                st.html(
                    f"""
                    <div style="display:flex;align-items:center;gap:12px;">
                        <div style="width:38px;height:38px;border-radius:10px;background:rgba(99,102,241,0.09);display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                            {file_svg}
                        </div>
                        <div style="min-width:0;">
                            <div style="font-weight:600;font-size:0.94rem;color:#111827;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                                {html.escape(doc['original_filename'])}
                            </div>
                            <div style="font-size:0.79rem;color:#64748B;">
                                {doc.get('total_pages', 0)} pages · {doc.get('total_chunks', 0)} chunks · {file_size} · Uploaded {date_str}
                            </div>
                        </div>
                    </div>
                    """
                )
            with c2:
                st.html(
                    '<span class="status-pill status-pill-success">'
                    '<span style="width:6px;height:6px;border-radius:50%;background:#10B981;display:inline-block;"></span>'
                    "Ready</span>"
                )
            with c3:
                if st.button(
                    "Open Workspace",
                    type="secondary",
                    icon=":material/open_in_new:",
                    width="stretch",
                    key=f"dash_open_{doc_id}",
                ):
                    open_document_workspace(doc)
                    st.rerun()
