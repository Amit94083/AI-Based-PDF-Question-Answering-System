"""
Settings View: Real LLM, Embedding, Vector DB, Application Configuration,
and Clear Chat History management.
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from auth.service import AuthError, require_admin
from auth.ui import render_auth_error_screen
from db.config import DatabaseConfigError, is_postgres_mode
from db.repositories import InactiveUserError
from ui.components.common import render_page_header
from ui.services import (
    get_backend_config,
    get_dashboard_stats,
    get_max_upload_size_mb,
    get_system_health,
    log_and_format_error,
    verify_provider_live_availability,
)
from ui.state import APP_VERSION, clear_all_conversations, reset_user_session_state
from ui.theme import lucide_icon


_TOP_K_MIN = 2
_TOP_K_MAX = 8
_TOP_K_DEFAULT = 4
_ZOOM_OPTIONS = [0.75, 1.0, 1.25, 1.5, 2.0]
_ZOOM_DEFAULT = 1.0


def _validated_top_k(raw_value: Any, default: int = _TOP_K_DEFAULT) -> int:
    """Validate and clamp retrieval_top_k strictly into [2, 8]."""
    if isinstance(raw_value, bool):
        return default
    try:
        parsed = int(raw_value)
    except (TypeError, ValueError):
        return default
    return max(_TOP_K_MIN, min(_TOP_K_MAX, parsed))


def _validated_zoom(
    raw_value: Any,
    zoom_options: list[float] | None = None,
    default: float = _ZOOM_DEFAULT,
) -> float:
    """Validate viewer_zoom against supported zoom presets, returning default if invalid."""
    options = zoom_options or _ZOOM_OPTIONS
    if isinstance(raw_value, bool):
        return default
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed in options else default


def _handle_inactive_account() -> None:
    """Clear user session state and block Settings when an account is inactive."""
    reset_user_session_state()
    render_auth_error_screen(
        "Account Disabled",
        "Your account has been deactivated by an administrator. Please sign out or contact support.",
        show_logout=True,
    )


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


def render_settings_page(
    documents: list[dict[str, Any]],
    current_user: Any | None = None,
) -> None:
    """Render the Settings & System Configuration view."""
    safe_docs = documents if isinstance(documents, list) else []
    safe_conversations_raw = st.session_state.get("conversations", {})
    safe_conversations = safe_conversations_raw if isinstance(safe_conversations_raw, dict) else {}

    page_warnings: list[str] = []
    if is_postgres_mode():
        try:
            require_admin(current_user)
            is_admin = True
        except InactiveUserError:
            _handle_inactive_account()
            return
        except AuthError:
            is_admin = False
        except (DatabaseConfigError, SQLAlchemyError) as exc:
            is_admin = False
            page_warnings.append(log_and_format_error("settings authorization check", exc))
    else:
        is_admin = True

    try:
        stats = get_dashboard_stats(safe_docs, safe_conversations)
    except InactiveUserError:
        _handle_inactive_account()
        return
    except Exception as exc:
        page_warnings.append(log_and_format_error("workspace statistics", exc))
        stats = {
            "total_documents": len(safe_docs),
            "total_pages": 0,
            "total_questions": 0,
            "total_conversations": len(safe_conversations),
            "vdb_status": "Unavailable",
            "vdb_detail": "Unavailable",
            "vdb_healthy": False,
            "total_vectors": 0,
        }

    try:
        health = get_system_health()
    except InactiveUserError:
        _handle_inactive_account()
        return
    except Exception as exc:
        page_warnings.append(log_and_format_error("system health check", exc))
        health = {
            "healthy": False,
            "short_label": "Unavailable",
            "has_gemini": False,
            "has_openrouter": False,
            "gemini_live": "Unavailable",
            "openrouter_live": "Unavailable",
        }

    cfg: dict[str, Any] | None = None
    if is_admin:
        try:
            cfg = get_backend_config()
        except InactiveUserError:
            _handle_inactive_account()
            return
        except AuthError:
            is_admin = False
            cfg = None
        except Exception as exc:
            cfg = None
            page_warnings.append(log_and_format_error("loading backend configuration", exc))

    max_upload_mb = cfg["max_upload_size_mb"] if cfg else get_max_upload_size_mb()

    render_page_header(
        "Settings",
        "Inspect active AI models, vector index configuration, and workspace preferences.",
        badge=f"PDF AI Assistant {APP_VERSION}",
    )

    for warning_msg in page_warnings:
        st.warning(warning_msg)

    if current_user is not None:
        _render_kv_card(
            "user",
            "Authenticated Account",
            "Identity resolved from Auth0 & PostgreSQL",
            [
                ("Name", str(getattr(current_user, "full_name", ""))),
                ("Email", str(getattr(current_user, "email", ""))),
                ("Role", str(getattr(current_user, "role", "user"))),
                ("Plan Tier", str(getattr(current_user, "plan_tier", "free"))),
                ("Identity Provider", str(getattr(current_user, "auth_provider", "auth0"))),
            ],
        )
        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="medium")

    if is_admin and cfg is not None:
        with col1:
            model_rows = [
                ("Primary LLM", cfg["gemini_model"]),
                ("Fallback LLM", cfg["openrouter_model"]),
                ("OCR Extraction Model", f"{cfg['ocr_model']} ({cfg['ocr_dpi']} DPI)"),
                ("Gemini Key (.env)", "Configured" if cfg["gemini_configured"] else "Not configured"),
                ("Gemini Live Status", health["gemini_live"]),
                ("OpenRouter Key (.env)", "Configured" if cfg["openrouter_configured"] else "Not configured"),
                ("OpenRouter Live Status", health["openrouter_live"]),
            ]
            _render_kv_card(
                "sparkles",
                "Model Information",
                "Configured keys vs. verified live availability",
                model_rows,
            )
            if st.button(
                "Verify Live Provider Availability",
                type="secondary",
                icon=":material/network_check:",
                width="stretch",
                key="settings_verify_providers",
            ):
                try:
                    with st.spinner("Testing live reachability of configured AI providers..."):
                        verify_provider_live_availability()
                except InactiveUserError:
                    _handle_inactive_account()
                    return
                except Exception as exc:
                    st.error(log_and_format_error("provider verification", exc))
                else:
                    st.rerun()

        with col2:
            emb_dim = cfg["embedding_dimension"]
            emb_dim_label = f"{emb_dim} dimensions" if isinstance(emb_dim, int) else str(emb_dim)
            _render_kv_card(
                "cpu",
                "Embedding & Chunking",
                "Semantic representation pipeline",
                [
                    ("Embedding Model", cfg["embedding_model"]),
                    ("Vector Dimensions", emb_dim_label),
                    ("Chunk Size", f"{cfg['chunk_size_words']} words"),
                    ("Chunk Overlap", f"{cfg['chunk_overlap_words']} words"),
                    ("Normalization", "L2-Normalized (Cosine Similarity)"),
                ],
            )
    else:
        with col1:
            _render_kv_card(
                "shield",
                "Administrator Controls",
                "Restricted in multi-user SaaS mode",
                [
                    ("Backend Diagnostics", "Administrator role required"),
                    ("Storage Locations", "Protected per-tenant namespace"),
                    ("Workspace Status", health["short_label"]),
                ],
            )
        with col2:
            _render_kv_card(
                "database",
                "Your Workspace Summary",
                "Isolated tenant metrics",
                [
                    ("Indexed Documents", str(stats["total_documents"])),
                    ("Total Indexed Vectors", str(stats["total_vectors"])),
                    ("Database Status", stats["vdb_status"]),
                ],
            )

    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

    col3, col4 = st.columns(2, gap="medium")

    with col3:
        if is_admin and cfg is not None:
            vdb_rows = [
                ("Vector Engine", cfg["vector_db_engine"]),
                ("Database Status", stats["vdb_status"]),
                ("Indexed Documents", str(stats["total_documents"])),
                ("Total Indexed Vectors", str(stats["total_vectors"])),
                ("Document Storage Path", cfg["documents_folder"]),
                ("Index Storage Path", cfg["document_data_folder"]),
            ]
        else:
            vdb_rows = [
                ("Vector Engine", "FAISS (IndexFlatIP · Cosine Similarity)"),
                ("Database Status", stats["vdb_status"]),
                ("Indexed Documents", str(stats["total_documents"])),
                ("Total Indexed Vectors", str(stats["total_vectors"])),
            ]
        _render_kv_card(
            "database",
            "Vector Database Information",
            "Per-document FAISS index storage" if not is_admin else "Per-document local FAISS index storage",
            vdb_rows,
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

            st.caption(f"Maximum PDF upload size (Streamlit config): **{max_upload_mb} MB**")

            if "settings_retrieval_top_k" in st.session_state:
                st.session_state["settings_retrieval_top_k"] = _validated_top_k(
                    st.session_state.get("settings_retrieval_top_k")
                )
            else:
                st.session_state["settings_retrieval_top_k"] = _validated_top_k(
                    st.session_state.get("retrieval_top_k", _TOP_K_DEFAULT)
                )

            new_top_k = st.slider(
                "Retrieved Context Chunks (top_k)",
                min_value=_TOP_K_MIN,
                max_value=_TOP_K_MAX,
                key="settings_retrieval_top_k",
                help="Number of top semantic chunks passed to the LLM for each question.",
            )
            st.session_state.retrieval_top_k = _validated_top_k(new_top_k)

            zoom_options = _ZOOM_OPTIONS
            if "settings_viewer_zoom" in st.session_state:
                st.session_state["settings_viewer_zoom"] = _validated_zoom(
                    st.session_state.get("settings_viewer_zoom"),
                    zoom_options,
                )
            else:
                st.session_state["settings_viewer_zoom"] = _validated_zoom(
                    st.session_state.get("viewer_zoom", _ZOOM_DEFAULT),
                    zoom_options,
                )

            picked_zoom = st.selectbox(
                "Default PDF Viewer Zoom",
                options=zoom_options,
                format_func=lambda z: f"{int(z * 100)}%",
                key="settings_viewer_zoom",
            )
            st.session_state.viewer_zoom = _validated_zoom(picked_zoom, zoom_options)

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
                        try:
                            clear_all_conversations()
                        except InactiveUserError:
                            _handle_inactive_account()
                            return
                        except Exception as exc:
                            st.session_state.confirm_clear_history = False
                            st.error(log_and_format_error("clearing chat history", exc))
                        else:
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
