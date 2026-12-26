"""
Chat History View: Search, inspect, resume, and delete previous conversations.
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from ui.components.common import render_empty_state, render_page_header
from ui.services import format_timestamp
from ui.state import (
    delete_conversation,
    get_conversations_sorted,
    open_conversation,
)
from ui.theme import lucide_icon


def render_history_page(documents: list[dict[str, Any]]) -> None:
    """Render the Chat History management view."""
    docs_by_id = {d["document_id"]: d for d in documents}
    all_convs = get_conversations_sorted()

    render_page_header(
        "Chat History",
        "Search and revisit your previous AI document conversations.",
        badge=f"{len(all_convs)} conversation(s)",
    )

    if not all_convs:
        render_empty_state(
            "history",
            "No chat history yet",
            "Start a conversation with any uploaded PDF in the Document Workspace and it will appear here.",
        )
        return

    query = st.text_input(
        "Search conversations",
        placeholder="Search by conversation title, document name, or message content...",
        label_visibility="collapsed",
        key="history_search_box",
    ).strip().lower()

    if query:
        filtered = []
        for conv in all_convs:
            haystack = " ".join(
                [
                    conv.get("title", ""),
                    conv.get("document_name", ""),
                    " ".join(m.get("content", "") for m in conv.get("messages", [])),
                ]
            ).lower()
            if query in haystack:
                filtered.append(conv)
    else:
        filtered = all_convs

    if not filtered:
        render_empty_state(
            "search",
            "No matching conversations",
            f"No conversations matched \"{query}\".",
        )
        return

    msg_svg = lucide_icon("message-square", size=18, color="#6366F1")

    for conv in filtered:
        cid = conv["id"]
        doc_id = conv.get("document_id")
        doc_exists = doc_id in docs_by_id
        msgs = conv.get("messages", [])
        question_count = sum(1 for m in msgs if m.get("role") == "user")
        last_msg = msgs[-1]["content"] if msgs else "No messages sent yet."
        last_preview = (
            last_msg[:150] + ("..." if len(last_msg) > 150 else "")
        )
        updated_label = format_timestamp(conv.get("updated_at"))

        status_pill = (
            '<span class="status-pill status-pill-accent">Active PDF</span>'
            if doc_exists
            else '<span class="status-pill status-pill-muted">PDF Removed</span>'
        )

        with st.container(border=True):
            c_info, c_actions = st.columns([4.2, 1.5], vertical_alignment="center")

            with c_info:
                st.html(
                    f"""
                    <div style="display:flex;align-items:flex-start;gap:12px;">
                        <div style="width:38px;height:38px;border-radius:10px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;flex-shrink:0;margin-top:2px;">
                            {msg_svg}
                        </div>
                        <div style="min-width:0;flex:1;">
                            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                                <span style="font-weight:600;font-size:0.96rem;color:#111827;">
                                    {html.escape(conv.get('title', 'Untitled Conversation'))}
                                </span>
                                {status_pill}
                            </div>
                            <div style="font-size:0.78rem;color:#64748B;margin-top:2px;">
                                Document: <strong>{html.escape(conv.get('document_name', 'Unknown'))}</strong> ·
                                {question_count} question(s) · Updated {html.escape(updated_label)}
                            </div>
                            <div style="font-size:0.84rem;color:#475569;margin-top:6px;line-height:1.45;">
                                {html.escape(last_preview)}
                            </div>
                        </div>
                    </div>
                    """
                )

            with c_actions:
                a1, a2 = st.columns(2)
                with a1:
                    if st.button(
                        "Open",
                        type="primary",
                        icon=":material/open_in_new:",
                        disabled=not doc_exists,
                        width="stretch",
                        key=f"hist_open_{cid}",
                        help="Open this conversation in Document Workspace"
                        if doc_exists
                        else "Original PDF was deleted",
                    ):
                        open_conversation(cid)
                        st.rerun()
                with a2:
                    if st.button(
                        "Delete",
                        type="secondary",
                        icon=":material/delete:",
                        width="stretch",
                        key=f"hist_del_{cid}",
                    ):
                        delete_conversation(cid)
                        st.toast("Conversation deleted.", icon=":material/delete:")
                        st.rerun()
