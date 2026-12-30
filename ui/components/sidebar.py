"""
Dark collapsible SaaS sidebar with navigation, recent conversations,
user profile, application version, and honest system status indicator.
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from auth.service import logout_current_user
from db.config import is_postgres_mode
from ui.services import get_queue_overview_for_user, get_system_health
from ui.state import (
    APP_VERSION,
    create_conversation,
    get_conversations_sorted,
    open_conversation,
)
from ui.theme import lucide_icon


def render_sidebar(
    documents: list[dict[str, Any]],
    current_user: Any | None = None,
) -> None:
    """Render the dark SaaS navigation sidebar consistently across all pages."""
    docs_by_id = {doc["document_id"]: doc for doc in documents}
    health = get_system_health()

    with st.sidebar:
        # Brand Header
        logo_svg = lucide_icon("logo", size=19, color="#FFFFFF", stroke_width=2.0)
        st.html(
            f"""
            <div style="display:flex;align-items:center;gap:11px;padding:0.2rem 0.15rem 0.85rem 0.15rem;">
                <div style="width:37px;height:37px;border-radius:10px;background:linear-gradient(135deg,#6366F1,#8B5CF6);display:flex;align-items:center;justify-content:center;box-shadow:0 3px 12px rgba(99,102,241,0.38);">
                    {logo_svg}
                </div>
                <div>
                    <div style="font-size:1rem;font-weight:700;color:#F9FAFB;line-height:1.2;letter-spacing:-0.01em;">
                        PDF AI Assistant
                    </div>
                    <div style="font-size:0.7rem;color:#9CA3AF;font-weight:500;">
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

        st.markdown('<div class="sidebar-section-label">Navigation</div>', unsafe_allow_html=True)

        pg_mode = is_postgres_mode()
        queue_overview = get_queue_overview_for_user() if pg_mode else None

        nav_items = [
            ("Dashboard", ":material/dashboard:", "Dashboard"),
            ("Workspace", ":material/article:", "Workspace"),
            ("My Documents", ":material/folder_open:", "My Documents"),
        ]
        if pg_mode:
            nav_items.append(("Background Jobs", ":material/work_history:", "Background Jobs"))
        nav_items.extend(
            [
                ("Chat History", ":material/history:", "Chat History"),
                ("Settings", ":material/settings:", "Settings"),
                ("About Project", ":material/info:", "About Project"),
            ]
        )

        current_page = st.session_state.get("current_page", "Dashboard")

        for page_key, icon_name, label in nav_items:
            is_active = current_page == page_key
            if is_active:
                with st.container(key="sidebar_active_nav"):
                    clicked = st.button(
                        label,
                        type="secondary",
                        icon=icon_name,
                        width="stretch",
                        key=f"nav_{page_key}",
                    )
            else:
                clicked = st.button(
                    label,
                    type="secondary",
                    icon=icon_name,
                    width="stretch",
                    key=f"nav_{page_key}",
                )

            if clicked:
                if (
                    page_key == "Workspace"
                    and st.session_state.get("selected_document_id") not in docs_by_id
                    and documents
                ):
                    st.session_state.selected_document_id = documents[0]["document_id"]
                st.session_state.current_page = page_key
                st.rerun()

        if pg_mode and queue_overview and queue_overview.get("has_active"):
            active_total = int(queue_overview.get("active_total", 0))
            st.html(
                f'<div style="margin:0.35rem 0.25rem 0.1rem 0.25rem;padding:0.42rem 0.65rem;border-radius:9px;'
                f'background:rgba(99,102,241,0.16);border:1px solid rgba(99,102,241,0.35);'
                f'font-size:0.74rem;color:#E0E7FF;display:flex;align-items:center;justify-content:space-between;">'
                f'<span>Background Queue</span>'
                f'<span style="font-weight:700;color:#C7D2FE;">{active_total} active</span>'
                f'</div>'
            )

        st.divider()

        # Recent Conversations Section
        st.markdown(
            '<div class="sidebar-section-label">Recent Conversations</div>',
            unsafe_allow_html=True,
        )

        recent_convs = [
            c for c in get_conversations_sorted()
            if c.get("document_id") in docs_by_id
        ][:5]

        if recent_convs:
            active_conv_id = st.session_state.get("active_conversation_id")
            for conv in recent_convs:
                cid = conv["id"]
                title = conv.get("title") or conv.get("document_name", "Untitled")
                display_title = title if len(title) <= 27 else title[:25] + "..."
                is_current = current_page == "Workspace" and active_conv_id == cid

                if is_current:
                    with st.container(key="sidebar_active_conv"):
                        conv_clicked = st.button(
                            display_title,
                            type="secondary",
                            icon=":material/chat_bubble_outline:",
                            width="stretch",
                            key=f"recent_conv_{cid}",
                            help=f"Document: {conv.get('document_name', '')}",
                        )
                else:
                    conv_clicked = st.button(
                        display_title,
                        type="secondary",
                        icon=":material/chat_bubble_outline:",
                        width="stretch",
                        key=f"recent_conv_{cid}",
                        help=f"Document: {conv.get('document_name', '')}",
                    )

                if conv_clicked:
                    open_conversation(cid)
                    st.rerun()
        else:
            st.html(
                '<div style="font-size:0.76rem;color:#6B7280;padding:0.2rem 0.35rem;line-height:1.45;">'
                "No conversations yet. Upload a PDF to start."
                "</div>"
            )

        st.divider()

        # Bottom Profile, Version & System Status
        if health["gemini_live"] == "Verified" or health["openrouter_live"] == "Verified":
            dot_color = "#10B981"
        elif health["healthy"]:
            dot_color = "#6366F1"
        else:
            dot_color = "#F59E0B"

        user_svg = lucide_icon("user", size=15, color="#E5E7EB")
        if current_user is not None:
            display_name = getattr(current_user, "full_name", "") or "Signed-in User"
            sub_label = getattr(current_user, "email", "") or ""
            role_tag = str(getattr(current_user, "role", "user")).upper()
        else:
            display_name = "Workspace User"
            sub_label = "Local RAG Workspace"
            role_tag = ""

        role_badge_html = (
            f'<span style="font-size:0.62rem;font-weight:700;padding:2px 6px;border-radius:999px;background:rgba(99,102,241,0.22);color:#C7D2FE;letter-spacing:0.03em;">{html.escape(role_tag)}</span>'
            if role_tag
            else ""
        )

        st.html(
            f"""
            <div style="background:rgba(255,255,255,0.04);border:1px solid #1F2937;border-radius:12px;padding:0.72rem 0.85rem;">
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:0.55rem;">
                    <div style="width:31px;height:31px;border-radius:50%;background:rgba(99,102,241,0.22);border:1px solid rgba(99,102,241,0.45);display:flex;align-items:center;justify-content:center;flex-shrink:0;">
                        {user_svg}
                    </div>
                    <div style="min-width:0;flex:1;">
                        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px;">
                            <div style="font-size:0.82rem;font-weight:600;color:#F9FAFB;line-height:1.2;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                                {html.escape(display_name)}
                            </div>
                            {role_badge_html}
                        </div>
                        <div style="font-size:0.71rem;color:#9CA3AF;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                            {html.escape(sub_label)}
                        </div>
                    </div>
                </div>
                <div style="display:flex;align-items:center;justify-content:space-between;padding-top:0.5rem;border-top:1px solid #1F2937;font-size:0.71rem;">
                    <span style="display:inline-flex;align-items:center;gap:6px;color:#D1D5DB;">
                        <span style="width:7px;height:7px;border-radius:50%;background:{dot_color};display:inline-block;"></span>
                        {html.escape(health['short_label'])}
                    </span>
                    <span style="color:#6B7280;font-weight:600;">{html.escape(APP_VERSION)}</span>
                </div>
            </div>
            """
        )

        if current_user is not None:
            if st.button(
                "Sign out",
                type="secondary",
                icon=":material/logout:",
                width="stretch",
                key="sidebar_sign_out",
            ):
                logout_current_user()
                st.rerun()
