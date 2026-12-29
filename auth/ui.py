"""
SaaS Sign-In and Access Control Screens for Auth0 OIDC Mode.
Matches existing design system (#F8FAFC background, #6366F1 accent, #111827 text).
"""

from __future__ import annotations

import html

import streamlit as st

from auth.service import logout_current_user
from ui.theme import lucide_icon


def render_login_gate() -> None:
    """Render the Auth0 login screen when a PostgreSQL-mode user is unauthenticated."""
    logo_svg = lucide_icon("logo", size=22, color="#FFFFFF", stroke_width=2.0)
    shield_svg = lucide_icon("shield", size=14, color="#6366F1")

    _, center_col, _ = st.columns([1.05, 1.4, 1.05])
    with center_col:
        st.markdown("<div style='height:3.2rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.html(
                f"""
                <div style="text-align:center;padding:0.65rem 0.5rem 0.35rem 0.5rem;">
                    <div style="width:48px;height:48px;border-radius:14px;background:linear-gradient(135deg,#6366F1,#8B5CF6);display:inline-flex;align-items:center;justify-content:center;box-shadow:0 6px 18px rgba(99,102,241,0.32);margin-bottom:0.85rem;">
                        {logo_svg}
                    </div>
                    <h2 style="margin:0 0 0.35rem 0;font-size:1.45rem;font-weight:700;color:#111827;letter-spacing:-0.02em;">
                        Sign in to PDF AI Assistant
                    </h2>
                    <p style="margin:0 0 0.85rem 0;font-size:0.9rem;color:#64748B;line-height:1.5;">
                        Authenticate with Auth0 to access your private PDF library, FAISS indexes, and document conversations.
                    </p>
                    <div style="display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2);font-size:0.74rem;font-weight:600;color:#4F46E5;margin-bottom:0.9rem;">
                        {shield_svg}
                        <span>Tenant-Isolated Workspace · Auth0 OIDC</span>
                    </div>
                </div>
                """
            )
            if st.button(
                "Sign in with Auth0",
                type="primary",
                icon=":material/login:",
                width="stretch",
                key="auth_login_btn",
            ):
                st.login()
            st.caption(
                "Your identity claims are verified server-side via Auth0 and mapped strictly to your PostgreSQL account."
            )


def render_auth_error_screen(
    title: str,
    message: str,
    *,
    allow_retry_login: bool = False,
    show_logout: bool = True,
) -> None:
    """Render a clean access-denied or claim-validation error screen."""
    shield_svg = lucide_icon("shield", size=22, color="#DC2626")

    _, center_col, _ = st.columns([1.0, 1.45, 1.0])
    with center_col:
        st.markdown("<div style='height:3.2rem;'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.html(
                f"""
                <div style="text-align:center;padding:0.65rem 0.5rem 0.5rem 0.5rem;">
                    <div style="width:46px;height:46px;border-radius:14px;background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.25);display:inline-flex;align-items:center;justify-content:center;margin-bottom:0.85rem;">
                        {shield_svg}
                    </div>
                    <h2 style="margin:0 0 0.4rem 0;font-size:1.3rem;font-weight:700;color:#111827;">
                        {html.escape(title)}
                    </h2>
                    <p style="margin:0 0 0.9rem 0;font-size:0.88rem;color:#64748B;line-height:1.55;">
                        {html.escape(message)}
                    </p>
                </div>
                """
            )
            if allow_retry_login and show_logout:
                c1, c2 = st.columns(2)
                with c1:
                    if st.button(
                        "Sign in again",
                        type="primary",
                        icon=":material/login:",
                        width="stretch",
                        key="auth_error_retry_btn",
                    ):
                        st.login()
                with c2:
                    if st.button(
                        "Sign out",
                        type="secondary",
                        icon=":material/logout:",
                        width="stretch",
                        key="auth_error_logout_btn",
                    ):
                        logout_current_user()
                        st.rerun()
            elif show_logout:
                if st.button(
                    "Sign out",
                    type="secondary",
                    icon=":material/logout:",
                    width="stretch",
                    key="auth_error_logout_btn",
                ):
                    logout_current_user()
                    st.rerun()
            elif allow_retry_login:
                if st.button(
                    "Sign in with Auth0",
                    type="primary",
                    icon=":material/login:",
                    width="stretch",
                    key="auth_error_retry_btn",
                ):
                    st.login()
