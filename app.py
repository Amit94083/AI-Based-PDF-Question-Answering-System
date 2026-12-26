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

from ui.components.sidebar import render_sidebar
from ui.services import fetch_all_documents
from ui.state import init_session_state
from ui.theme import inject_global_css
from ui.views.about import render_about_page
from ui.views.dashboard import render_dashboard
from ui.views.documents import render_documents_page
from ui.views.history import render_history_page
from ui.views.settings import render_settings_page
from ui.views.workspace import render_workspace


def main() -> None:
    """Application entrypoint."""
    inject_global_css()
    init_session_state()

    documents = fetch_all_documents()
    render_sidebar(documents)

    page = st.session_state.get("current_page", "Dashboard")

    if page == "Dashboard":
        render_dashboard(documents)
    elif page == "Workspace":
        render_workspace(documents)
    elif page == "My Documents":
        render_documents_page(documents)
    elif page == "Chat History":
        render_history_page(documents)
    elif page == "Settings":
        render_settings_page(documents)
    elif page == "About Project":
        render_about_page()
    else:
        render_dashboard(documents)


if __name__ == "__main__":
    main()
