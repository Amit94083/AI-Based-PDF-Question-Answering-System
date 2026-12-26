"""
Dark collapsible SaaS sidebar with navigation, recent conversations,
user profile, version, and live system status indicator.
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from ui.services import get_system_health
from ui.state import (
    APP_VERSION,
    create_conversation,
    get_conversations_sorted,
    open_conversation,
)
from ui.theme import lucide_icon


def render_sidebar(documents: list[dict[str, Any]]) -> None:
    """Render the dark SaaS navigation sidebar."""
    docs_by_id = {doc["document_id"]: doc for doc in documents}
    health = get_system_health()

    with st.sidebar:
        # Brand Header
        logo_svg = lucide_icon("logo", size=20, color="#FFFFFF", stroke_width=2.0)
        st.html(
            f"""
            <div style="display:flex;align-items:center;gap:11px;padding:0.25rem 0.15rem 0.85rem 0.15rem;">
                <div style="width:38px;height:38px;border-radius:11px;background:linear-gradient(135deg,#6366F1,#8B5CF6);display:flex;align-items:center;justify-content:center;box-shadow:0 3px 12px rgba(99,102,241,0.38);">
                    {logo_svg}
                </div>
                <div>
                    <div style="font-size:1.02rem;font-weight:700;color:#F9FAFB;line-height:1.2;letter-spacing:-0.01em;">
                        PDF AI Assistant
                    </div>
                    <div style="font-size:0.71rem;color:#9CA3AF;font-weight:500;">
                        Intelligent Document Workspace
                    </div>
                </div>
            </div>
            """
        )

        # Primary New Chat Button
        if st.button(
            "New Chat",
            type="primary",
            icon=":material/add:",
            width="stretch",
            key="sidebar_new_chat",
        ):
            selected_id = st.session_state.get("selected_document_id")
            target_doc = docs_by_id.get(selected_id) or (documents[0] if documents else None)
            if target_doc:
                create_conversation(target_doc)
                st.session_state.current_page = "Workspace"
                st.rerun()
            else:
                st.session_state.current_page = "Dashboard"
                st.session_state.new_chat_notice = True
                st.rerun()

        st.markdown('<div class="sidebar-section-label">Menu</div>', unsafe_allow_html=True)

        nav_items = [
            ("Dashboard", ":material/dashboard:", "Dashboard"),
            ("My Documents", ":material/folder_open:", "My Documents"),
            ("Chat History", ":material/history:", "Chat History"),
            ("Settings", ":material/settings:", "Settings"),
            ("About Project", ":material/info:", "About Project"),
        ]

        # Include Document Workspace shortcut when a document exists or is active
        if st.session_state.get("selected_document_id") in docs_by_id or documents:
            nav_items.insert(1, ("Workspace", ":material/article:", "Document Workspace"))

        current_page = st.session_state.get("current_page", "Dashboard")

        for page_key, icon_name, label in nav_items:
            is_active = current_page == page_key
            if is_active:
                st.markdown('<div class="sidebar-nav-active">', unsafe_allow_html=True)
            if st.button(
                label,
                type="secondary",
                icon=icon_name,
                width="stretch",
                key=f"nav_{page_key}",
            ):
                if page_key == "Workspace" and not st.session_state.get("selected_document_id") and documents:
                    st.session_state.selected_document_id = documents[0]["document_id"]
                st.session_state.current_page = page_key
                st.rerun()
            if is_active:
                st.markdown("</div>", unsafe_allow_html=True)

        st.divider()

        # Recent Conversations Section
        st.markdown(
            '<div class="sidebar-section-label">Recent Conversations</div>',
            unsafe_allow_html=True,
        )

        recent_convs = [
            c for c in get_conversations_sorted()
            if c.get("document_id") in docs_by_id
        ][:6]

        if recent_convs:
            active_conv_id = st.session_state.get("active_conversation_id")
            for conv in recent_convs:
                cid = conv["id"]
                title = conv.get("title") or conv.get("document_name", "Untitled")
                display_title = title if len(title) <= 28 else title[:26] + "..."
                is_current = (
                    current_page == "Workspace" and active_conv_id == cid
                )
                if is_current:
                    st.markdown('<div class="sidebar-nav-active">', unsafe_allow_html=True)
                if st.button(
                    display_title,
                    type="secondary",
                    icon=":material/chat_bubble_outline:",
                    width="stretch",
                    key=f"recent_conv_{cid}",
                    help=f"Document: {conv.get('document_name', '')}",
                ):
                    open_conversation(cid)
                    st.rerun()
                if is_current:
                    st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.html(
                '<div style="font-size:0.78rem;color:#6B7280;padding:0.25rem 0.35rem;">'
                "No conversations yet. Upload a PDF to start asking questions."
                "</div>"
            )

        st.divider()

        # Bottom Profile, Version & System Status
        dot_color = "#10B981" if health["healthy"] else "#F59E0B"
        user_svg = lucide_icon("user", size=16, color="#E5E7EB")

        st.html(
            f"""
            <div style="background:rgba(255,255,255,0.04);border:1px solid #1F2937;border-radius:12px;padding:0.75rem 0.85rem;">
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:0.6rem;">
                    <div style="width:32px;height:32px;border-radius:50%;background:rgba(99,102,241,0.22);border:1px solid rgba(99,102,241,0.45);display:flex;align-items:center;justify-content:center;">
                        {user_svg}
                    </div>
                    <div style="min-width:0;">
                        <div style="font-size:0.83rem;font-weight:600;color:#F9FAFB;line-height:1.2;">
                            Workspace User
                        </div>
                        <div style="font-size:0.72rem;color:#9CA3AF;">
                            Local AI Session
                        </div>
                    </div>
                </div>
                <div style="display:flex;align-items:center;justify-content:space-between;padding-top:0.55rem;border-top:1px solid #1F2937;font-size:0.72rem;">
                    <span style="display:inline-flex;align-items:center;gap:6px;color:#D1D5DB;">
                        <span style="width:7px;height:7px;border-radius:50%;background:{dot_color};display:inline-block;"></span>
                        {html.escape(health['short_label'])}
                    </span>
                    <span style="color:#6B7280;font-weight:600;">{html.escape(APP_VERSION)}</span>
                </div>
            </div>
            """
        )
