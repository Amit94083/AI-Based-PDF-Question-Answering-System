"""
PDF AI Assistant — AI-Based PDF Question Answering System
Clean Streamlit entry point delegating UI rendering to ui/ and RAG logic to backend modules.
"""

from __future__ import annotations

import os

# Prevent Windows OpenMP / OpenBLAS initialization conflicts when FAISS and PyTorch coexist
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import streamlit as st

st.set_page_config(
    page_title="PDF AI Assistant",
    page_icon=":material/description:",
    layout="wide",
    initial_sidebar_state="expanded",
)

from auth.service import (
    AuthError,
    AuthenticatedUser,
    OIDCValidationError,
    UnauthenticatedError,
    require_authenticated_user,
)
from auth.ui import render_auth_error_screen, render_login_gate
from app_logging import get_logger
from db.config import DatabaseConfigError, is_postgres_mode
from db.repositories import IdentityConflictError, InactiveUserError
from ui.components.sidebar import render_sidebar
from ui.services import fetch_all_documents
from ui.state import init_session_state, reset_user_session_state
from ui.theme import inject_global_css
from ui.views.about import render_about_page
from ui.views.dashboard import render_dashboard
from ui.views.documents import render_documents_page
from ui.views.history import render_history_page
from ui.views.jobs import render_jobs_page
from ui.views.settings import render_settings_page
from ui.views.workspace import render_workspace

logger = get_logger("app")


def main() -> None:
    """Application entrypoint."""
    inject_global_css()

    current_user: AuthenticatedUser | None = None
    if is_postgres_mode():
        try:
            current_user = require_authenticated_user()
        except UnauthenticatedError:
            reset_user_session_state()
            render_login_gate()
            st.stop()
            return
        except InactiveUserError:
            reset_user_session_state()
            render_auth_error_screen(
                "Account Disabled",
                "Your account has been deactivated by an administrator. Please sign out or contact support.",
                show_logout=True,
            )
            st.stop()
            return
        except IdentityConflictError:
            reset_user_session_state()
            render_auth_error_screen(
                "Account Identity Conflict",
                "An account with this email already exists under another sign-in identity and cannot be automatically linked.",
                show_logout=True,
            )
            st.stop()
            return
        except OIDCValidationError as exc:
            logger.warning("OIDC validation failed during sign-in: %s", exc)
            reset_user_session_state()
            render_auth_error_screen(
                "Sign-In Verification Failed",
                str(exc),
                allow_retry_login=True,
                show_logout=True,
            )
            st.stop()
            return
        except (AuthError, DatabaseConfigError) as exc:
            logger.error("Authentication guard blocked access (%s).", type(exc).__name__)
            reset_user_session_state()
            render_auth_error_screen(
                "Authentication Service Unavailable",
                "Unable to verify your workspace session right now. Please check database/Auth0 configuration and try again.",
                show_logout=True,
            )
            st.stop()
            return

    uid = current_user.id if current_user is not None else None
    init_session_state(user_id=uid)

    documents = fetch_all_documents(user_id=uid)
    render_sidebar(documents, current_user=current_user)

    page = st.session_state.get("current_page", "Dashboard")

    if page == "Dashboard":
        render_dashboard(documents)
    elif page == "Workspace":
        render_workspace(documents)
    elif page == "My Documents":
        render_documents_page(documents)
    elif page == "Background Jobs":
        render_jobs_page(documents)
    elif page == "Chat History":
        render_history_page(documents)
    elif page == "Settings":
        render_settings_page(documents, current_user=current_user)
    elif page == "About Project":
        render_about_page()
    else:
        render_dashboard(documents)


if __name__ == "__main__":
    main()
