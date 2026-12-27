"""
Settings View: Real LLM, Embedding, Vector DB, Application Configuration,
and Clear Chat History management.
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from ui.components.common import render_page_header
from ui.services import (
    get_backend_config,
    get_dashboard_stats,
    get_system_health,
    verify_provider_live_availability,
)
from ui.state import APP_VERSION, clear_all_conversations
from ui.theme import lucide_icon


def _render_kv_card(
    icon_name: str,
    title: str,
    subtitle: str,
    rows: list[tuple[str, str]],
) -> None:
    icon_svg = lucide_icon(icon_name, size=18, color="#6366F1")
    rows_html = "".join(
        f"""
        <div style="display:flex;align-items:center;justify-content:space-between;padding:0.55rem 0;border-bottom:1px solid #F1F5F9;gap:12px;">
            <span style="font-size:0.83rem;color:#64748B;">{html.escape(k)}</span>
            <span style="font-size:0.84rem;font-weight:600;color:#111827;text-align:right;">{html.escape(v)}</span>
        </div>
        """
        for k, v in rows
    )
    st.html(
        f"""
        <div class="saas-card" style="height:100%;">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:0.85rem;">
                <div style="width:36px;height:36px;border-radius:10px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;">
                    {icon_svg}
                </div>
                <div>
                    <div style="font-weight:600;font-size:0.98rem;color:#111827;">{html.escape(title)}</div>
                    <div style="font-size:0.78rem;color:#64748B;">{html.escape(subtitle)}</div>
                </div>
            </div>
            <div>{rows_html}</div>
        </div>
        """
    )


def render_settings_page(documents: list[dict[str, Any]]) -> None:
    """Render the Settings & System Configuration view."""
    cfg = get_backend_config()
    stats = get_dashboard_stats(documents, st.session_state.conversations)
    health = get_system_health()

    render_page_header(
        "Settings",
        "Inspect active AI models, vector index configuration, and workspace preferences.",
        badge=f"PDF AI Assistant {APP_VERSION}",
    )

    col1, col2 = st.columns(2, gap="medium")

    with col1:
        _render_kv_card(
            "sparkles",
            "Model Information",
            "Configured keys vs. verified live availability",
            [
                ("Primary LLM", cfg["gemini_model"]),
                ("Gemini Key (.env)", "Configured" if cfg["gemini_configured"] else "Not configured"),
                ("Gemini Live Status", health["gemini_live"]),
                ("Fallback LLM", cfg["openrouter_model"]),
                ("OpenRouter Key (.env)", "Configured" if cfg["openrouter_configured"] else "Not configured"),
                ("OpenRouter Live Status", health["openrouter_live"]),
                ("OCR Extraction Model", f"{cfg['ocr_model']} ({cfg['ocr_dpi']} DPI)"),
            ],
        )
        if st.button(
            "Verify Live Provider Availability",
            type="secondary",
            icon=":material/network_check:",
            width="stretch",
            key="settings_verify_providers",
        ):
            with st.spinner("Testing live reachability of configured AI providers..."):
                verify_provider_live_availability()
            st.rerun()

    with col2:
        _render_kv_card(
            "cpu",
            "Embedding & Chunking",
            "Semantic representation pipeline",
            [
                ("Embedding Model", cfg["embedding_model"]),
                ("Vector Dimensions", f"{cfg['embedding_dimension']} dimensions"),
                ("Chunk Size", f"{cfg['chunk_size_words']} words"),
                ("Chunk Overlap", f"{cfg['chunk_overlap_words']} words"),
                ("Normalization", "L2-Normalized (Cosine Similarity)"),
            ],
        )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    col3, col4 = st.columns(2, gap="medium")

    with col3:
        _render_kv_card(
            "database",
            "Vector Database Information",
            "Per-document local FAISS index storage",
            [
                ("Vector Engine", cfg["vector_db_engine"]),
                ("Database Status", stats["vdb_status"]),
                ("Indexed Documents", str(stats["total_documents"])),
                ("Total Indexed Vectors", str(stats["total_vectors"])),
                ("Document Storage Path", cfg["documents_folder"]),
                ("Index Storage Path", cfg["document_data_folder"]),
            ],
        )

    with col4:
        with st.container(border=True):
            sliders_svg = lucide_icon("sliders", size=18, color="#6366F1")
            st.html(
                f"""
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:0.85rem;">
                    <div style="width:36px;height:36px;border-radius:10px;background:rgba(99,102,241,0.1);display:flex;align-items:center;justify-content:center;">
                        {sliders_svg}
                    </div>
                    <div>
                        <div style="font-weight:600;font-size:0.98rem;color:#111827;">Application Configuration</div>
                        <div style="font-size:0.78rem;color:#64748B;">Runtime workspace & retrieval controls</div>
                    </div>
                </div>
                """
            )

            st.caption(f"Maximum PDF upload size (Streamlit config): **{cfg['max_upload_size_mb']} MB**")

            new_top_k = st.slider(
                "Retrieved Context Chunks (top_k)",
                min_value=2,
                max_value=8,
                value=int(st.session_state.get("retrieval_top_k", 4)),
                help="Number of top semantic chunks passed to the LLM for each question.",
            )
            st.session_state.retrieval_top_k = new_top_k

            zoom_options = [0.75, 1.0, 1.25, 1.5, 2.0]
            curr_zoom = float(st.session_state.get("viewer_zoom", 1.0))
            if curr_zoom not in zoom_options:
                curr_zoom = 1.0
            picked_zoom = st.selectbox(
                "Default PDF Viewer Zoom",
                options=zoom_options,
                index=zoom_options.index(curr_zoom),
                format_func=lambda z: f"{int(z * 100)}%",
            )
            st.session_state.viewer_zoom = picked_zoom

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    # Clear Chat History Panel
    with st.container(border=True):
        trash_svg = lucide_icon("trash", size=18, color="#EF4444")
        c_left, c_right = st.columns([3.5, 1.5], vertical_alignment="center")
        with c_left:
            st.html(
                f"""
                <div style="display:flex;align-items:center;gap:10px;">
                    <div style="width:36px;height:36px;border-radius:10px;background:rgba(239,68,68,0.1);display:flex;align-items:center;justify-content:center;">
                        {trash_svg}
                    </div>
                    <div>
                        <div style="font-weight:600;font-size:0.95rem;color:#111827;">Clear Chat History</div>
                        <div style="font-size:0.8rem;color:#64748B;">
                            Remove all saved conversations ({stats['total_conversations']} thread(s), {stats['total_questions']} question(s)). Uploaded PDFs and FAISS indexes are preserved.
                        </div>
                    </div>
                </div>
                """
            )
        with c_right:
            if not st.session_state.get("confirm_clear_history", False):
                if st.button(
                    "Clear History",
                    type="secondary",
                    icon=":material/delete_sweep:",
                    disabled=(stats["total_conversations"] == 0),
                    width="stretch",
                    key="settings_clear_btn",
                ):
                    st.session_state.confirm_clear_history = True
                    st.rerun()
            else:
                b1, b2 = st.columns(2)
                with b1:
                    if st.button(
                        "Confirm",
                        type="primary",
                        width="stretch",
                        key="settings_clear_confirm",
                    ):
                        clear_all_conversations()
                        st.session_state.confirm_clear_history = False
                        st.toast("Chat history cleared.", icon=":material/check_circle:")
                        st.rerun()
                with b2:
                    if st.button(
                        "Cancel",
                        type="secondary",
                        width="stretch",
                        key="settings_clear_cancel",
                    ):
                        st.session_state.confirm_clear_history = False
                        st.rerun()
