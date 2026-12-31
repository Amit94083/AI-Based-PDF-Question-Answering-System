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
        # Top Brand & New Chat CTA (fixed header region)
        with st.container(key="sidebar_brand_section", gap="small"):
            logo_svg = lucide_icon("logo", size=19, color="#FFFFFF", stroke_width=2.0)
            st.html(
                f"""
                <div class="sb-brand-row">
                    <div class="sb-brand-badge">
                        {logo_svg}
                    </div>
                    <div class="sb-brand-meta">
                        <div class="sb-brand-title">PDF AI Assistant</div>
                        <div class="sb-brand-subtitle">Intelligent Document Workspace</div>
                    </div>
                </div>
                """
            )

            if st.button(
                "New Chat",
                type="primary",
                icon=":material/add:",
                width="stretch",
                wrap=False,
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

        # Navigation Section (fixed top-middle region)
        pg_mode = is_postgres_mode()
        queue_overview = get_queue_overview_for_user() if pg_mode else None
        current_page = st.session_state.get("current_page", "Dashboard")

        with st.container(key="sidebar_nav_section", gap=None):
            st.html('<div class="sidebar-section-label">Navigation</div>')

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

            for page_key, icon_name, label in nav_items:
                is_active = current_page == page_key
                if is_active:
                    with st.container(key="sidebar_active_nav", gap=None):
                        clicked = st.button(
                            label,
                            type="secondary",
                            icon=icon_name,
                            width="stretch",
                            wrap=False,
                            key=f"nav_{page_key}",
                        )
                else:
                    clicked = st.button(
                        label,
                        type="secondary",
                        icon=icon_name,
                        width="stretch",
                        wrap=False,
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
                    f'<div class="sb-queue-pill">'
                    f'<span>Background Queue</span>'
                    f'<span class="sb-queue-count">{active_total} active</span>'
                    f'</div>'
                )

        # Recent Conversations Section (flexible middle region that scrolls)
        recent_convs = [
            c for c in get_conversations_sorted()
            if c.get("document_id") in docs_by_id
        ][:25]

        with st.container(key="sidebar_recent_section", gap=None):
            st.html('<div class="sidebar-section-label">Recent Conversations</div>')

            with st.container(key="sidebar_recent_list", gap=None):
                if recent_convs:
                    active_conv_id = st.session_state.get("active_conversation_id")
                    for conv in recent_convs:
                        cid = conv["id"]
                        title = str(conv.get("title") or conv.get("document_name") or "Untitled").strip()
                        doc_name = str(conv.get("document_name") or "")
                        is_current = current_page == "Workspace" and active_conv_id == cid

                        if is_current:
                            with st.container(key="sidebar_active_conv", gap=None):
                                conv_clicked = st.button(
                                    title,
                                    type="secondary",
                                    icon=":material/chat_bubble_outline:",
                                    width="stretch",
                                    wrap=False,
                                    key=f"recent_conv_{cid}",
                                    help=f"{title} — Document: {doc_name}" if doc_name else title,
                                )
                        else:
                            conv_clicked = st.button(
                                title,
                                type="secondary",
                                icon=":material/chat_bubble_outline:",
                                width="stretch",
                                wrap=False,
                                key=f"recent_conv_{cid}",
                                help=f"{title} — Document: {doc_name}" if doc_name else title,
                            )

                        if conv_clicked:
                            open_conversation(cid)
                            st.rerun()
                else:
                    st.html(
                        '<div class="sb-recent-empty">'
                        "No conversations yet. Upload a PDF to start."
                        "</div>"
                    )

        # Bottom Profile, System Status & Sign Out (pinned footer region)
        with st.container(key="sidebar_footer_section", gap="small"):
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
                f'<span class="sb-role-badge">{html.escape(role_tag)}</span>'
                if role_tag
                else ""
            )

            st.html(
                f"""
                <div class="sb-profile-card">
                    <div class="sb-profile-top">
                        <div class="sb-avatar">{user_svg}</div>
                        <div class="sb-profile-text">
                            <div class="sb-profile-name-row">
                                <span class="sb-profile-name" title="{html.escape(display_name)}">{html.escape(display_name)}</span>
                                {role_badge_html}
                            </div>
                            <div class="sb-profile-email" title="{html.escape(sub_label)}">{html.escape(sub_label)}</div>
                        </div>
                    </div>
                    <div class="sb-profile-status">
                        <span class="sb-status-indicator">
                            <span class="sb-status-dot" style="background:{dot_color};"></span>
                            <span>{html.escape(health['short_label'])}</span>
                        </span>
                        <span class="sb-version-tag">{html.escape(APP_VERSION)}</span>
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
                    wrap=False,
                    key="sidebar_sign_out",
                ):
                    logout_current_user()
                    st.rerun()
