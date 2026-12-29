"""
My Documents View: Upload new PDFs, search library, inspect metadata cards,
and open or delete documents.
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from ui.components.common import (
    render_empty_state,
    render_page_header,
    render_pdf_upload_widget,
)
from ui.services import (
    check_document_index_exists,
    format_date_short,
    format_file_size,
    log_and_format_error,
    remove_document,
)
from ui.state import delete_conversations_for_document, open_document_workspace
from ui.theme import lucide_icon


def render_documents_page(documents: list[dict[str, Any]]) -> None:
    """Render the My Documents management view."""
    render_page_header(
        "My Documents",
        "Manage your uploaded PDFs, inspect indexing status, and launch AI workspaces.",
        badge=f"{len(documents)} document(s)",
    )

    with st.expander("Upload a new PDF document", expanded=(len(documents) == 0)):
        render_pdf_upload_widget("documents_page_uploader")

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    if not documents:
        render_empty_state(
            "folder",
            "Your document library is empty",
            "Upload a PDF above to extract pages, generate Sentence Transformer embeddings, and store its FAISS vector index.",
        )
        return

    search_query = st.text_input(
        "Search documents",
        placeholder="Filter documents by filename...",
        label_visibility="collapsed",
        key="docs_filter_input",
    )

    filtered = [
        doc
        for doc in documents
        if not search_query.strip()
        or search_query.strip().lower() in doc.get("original_filename", "").lower()
    ]

    if not filtered:
        render_empty_state(
            "search",
            "No matching documents",
            f"No PDFs match \"{search_query.strip()}\". Try clearing the filter.",
        )
        return

    file_svg = lucide_icon("file-text", size=20, color="#6366F1")

    cols = st.columns(2, gap="medium")
    for idx, doc in enumerate(filtered):
        doc_id = doc["document_id"]
        file_size = format_file_size(doc.get("pdf_path", ""), document_id=doc_id)
        upload_date = format_date_short(doc.get("created_at"))
        total_pages = doc.get("total_pages", 0)
        total_chunks = doc.get("total_chunks", 0)
        status_raw = str(doc.get("status", "completed")).capitalize()
        index_ok = check_document_index_exists(
            doc.get("storage_dir", ""),
            document_id=doc_id,
        )

        status_pill = (
            f'<span class="status-pill status-pill-success">'
            f'<span style="width:6px;height:6px;border-radius:50%;background:#10B981;display:inline-block;"></span>'
            f"{html.escape(status_raw)}</span>"
            if index_ok
            else '<span class="status-pill status-pill-warn">Index Incomplete</span>'
        )

        with cols[idx % 2]:
            with st.container(border=True):
                st.html(
                    f"""
                    <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:12px;margin-bottom:0.85rem;">
                        <div style="display:flex;align-items:center;gap:11px;min-width:0;">
                            <div style="width:40px;height:40px;border-radius:11px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                                {file_svg}
                            </div>
                            <div style="min-width:0;">
                                <div style="font-weight:600;font-size:0.96rem;color:#111827;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                                    {html.escape(doc['original_filename'])}
                                </div>
                                <div style="font-size:0.78rem;color:#64748B;">
                                    Uploaded {html.escape(upload_date)}
                                </div>
                            </div>
                        </div>
                        {status_pill}
                    </div>
                    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;padding:0.65rem 0.75rem;background:#F8FAFC;border:1px solid #E5E7EB;border-radius:10px;margin-bottom:0.85rem;">
                        <div>
                            <div style="font-size:0.7rem;color:#64748B;text-transform:uppercase;font-weight:600;">Pages</div>
                            <div style="font-size:0.9rem;font-weight:600;color:#111827;">{total_pages}</div>
                        </div>
                        <div>
                            <div style="font-size:0.7rem;color:#64748B;text-transform:uppercase;font-weight:600;">File Size</div>
                            <div style="font-size:0.9rem;font-weight:600;color:#111827;">{html.escape(file_size)}</div>
                        </div>
                        <div>
                            <div style="font-size:0.7rem;color:#64748B;text-transform:uppercase;font-weight:600;">Vectors</div>
                            <div style="font-size:0.9rem;font-weight:600;color:#111827;">{total_chunks}</div>
                        </div>
                    </div>
                    """
                )

                pending_del = st.session_state.get("pending_delete_doc_id") == doc_id
                if not pending_del:
                    btn_open, btn_del = st.columns([2.2, 1.0])
                    with btn_open:
                        if st.button(
                            "Open Workspace",
                            type="primary",
                            icon=":material/open_in_new:",
                            width="stretch",
                            key=f"doc_card_open_{doc_id}",
                        ):
                            open_document_workspace(doc)
                            st.rerun()
                    with btn_del:
                        if st.button(
                            "Delete",
                            type="secondary",
                            icon=":material/delete:",
                            width="stretch",
                            key=f"doc_card_del_{doc_id}",
                        ):
                            st.session_state.pending_delete_doc_id = doc_id
                            st.rerun()
                else:
                    st.caption("Confirm permanent deletion of this PDF and its FAISS index?")
                    c_confirm, c_cancel = st.columns(2)
                    with c_confirm:
                        if st.button(
                            "Confirm Delete",
                            type="primary",
                            icon=":material/delete_forever:",
                            width="stretch",
                            key=f"doc_card_confirm_del_{doc_id}",
                        ):
                            try:
                                removed_physically = remove_document(doc_id)
                                delete_conversations_for_document(doc_id)
                                if st.session_state.get("selected_document_id") == doc_id:
                                    st.session_state.selected_document_id = None
                                st.session_state.pending_delete_doc_id = None
                                if removed_physically:
                                    st.toast(
                                        f"Deleted {doc['original_filename']}.",
                                        icon=":material/delete:",
                                    )
                                else:
                                    st.toast(
                                        f"Removed {doc['original_filename']} from your library; physical cleanup was queued for recovery.",
                                        icon=":material/warning:",
                                    )
                                st.rerun()
                            except Exception as exc:
                                st.error(log_and_format_error("document deletion", exc))
                    with c_cancel:
                        if st.button(
                            "Cancel",
                            type="secondary",
                            width="stretch",
                            key=f"doc_card_cancel_del_{doc_id}",
                        ):
                            st.session_state.pending_delete_doc_id = None
                            st.rerun()
