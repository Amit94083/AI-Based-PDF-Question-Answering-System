"""
SaaS Sign-In and Access Control Screens for Auth0 OIDC Mode.
Scoped strictly to authentication views without affecting authenticated pages.
"""

from __future__ import annotations

import html

import streamlit as st

from auth.service import logout_current_user
from ui.theme import lucide_icon

_LOGIN_SCOPED_CSS = """
<style>
/* Scoped strictly to unauthenticated login / auth-error viewport */
.stApp:has(.st-key-auth_login_page) {
    background-color: #F3F5FB !important;
    background-image:
        radial-gradient(860px 540px at 10% 8%, rgba(99, 102, 241, 0.14) 0%, rgba(99, 102, 241, 0.04) 44%, transparent 72%),
        radial-gradient(780px 540px at 90% 90%, rgba(139, 92, 246, 0.13) 0%, rgba(124, 58, 237, 0.035) 46%, transparent 74%),
        radial-gradient(920px 360px at 50% -4%, rgba(15, 23, 42, 0.055) 0%, transparent 70%) !important;
    background-attachment: fixed;
}

.stApp:has(.st-key-auth_login_page)::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background-image: radial-gradient(rgba(99, 102, 241, 0.13) 1px, transparent 1px);
    background-size: 26px 26px;
    mask-image: radial-gradient(circle at 50% 45%, rgba(0, 0, 0, 0.48) 0%, transparent 74%);
    -webkit-mask-image: radial-gradient(circle at 50% 45%, rgba(0, 0, 0, 0.48) 0%, transparent 74%);
    z-index: 0;
}

.stApp:has(.st-key-auth_login_page) [data-testid="stHeader"] {
    height: 0 !important;
    min-height: 0 !important;
    overflow: hidden !important;
}

.stApp:has(.st-key-auth_login_page) [data-testid="stMainBlockContainer"],
.stApp:has(.st-key-auth_login_page) .block-container {
    position: relative;
    z-index: 1;
    min-height: 100vh !important;
    min-height: 100dvh !important;
    display: flex !important;
    flex-direction: column !important;
    justify-content: center !important;
    align-items: center !important;
    padding: 2rem 1.25rem !important;
    max-width: 100% !important;
    overflow-x: hidden !important;
    box-sizing: border-box !important;
}

.stApp:has(.st-key-auth_login_page) [data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"],
.stApp:has(.st-key-auth_login_page) [data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] {
    width: 100% !important;
    max-width: 500px !important;
    margin: auto !important;
    flex: 0 1 auto !important;
    justify-content: center !important;
    align-items: stretch !important;
    gap: 0 !important;
}

.stApp:has(.st-key-auth_login_page) .st-key-auth_login_page {
    width: 100% !important;
    max-width: 500px !important;
    flex: 0 1 auto !important;
    margin: 0 auto !important;
}

/* Elevated SaaS Card */
.stApp:has(.st-key-auth_login_page) .st-key-auth_login_card {
    position: relative;
    background: #FFFFFF !important;
    border: 1px solid rgba(203, 213, 225, 0.78) !important;
    border-radius: 20px !important;
    padding: 1.75rem 1.85rem 1.55rem 1.85rem !important;
    box-shadow:
        0 24px 54px -14px rgba(15, 23, 42, 0.12),
        0 6px 18px -4px rgba(99, 102, 241, 0.08) !important;
    overflow: hidden;
    gap: 0.7rem !important;
}

.stApp:has(.st-key-auth_login_page) .st-key-auth_login_card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 4px;
    background: linear-gradient(90deg, #312E81 0%, #6366F1 50%, #8B5CF6 100%);
}

/* Brand Lockup */
.auth-brand-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    flex-wrap: wrap;
}

.auth-brand-lockup {
    display: flex;
    align-items: center;
    gap: 0.78rem;
    min-width: 0;
}

.auth-brand-mark {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    background: linear-gradient(135deg, #1E1B4B 0%, #4F46E5 55%, #7C3AED 100%);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 8px 18px rgba(79, 70, 229, 0.28);
}

.auth-brand-name {
    font-size: 1rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.015em;
    line-height: 1.2;
}

.auth-brand-sub {
    font-size: 0.77rem;
    font-weight: 500;
    color: #64748B;
    margin-top: 2px;
    line-height: 1.25;
}

.auth-brand-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 999px;
    background: #0F172A;
    color: #E0E7FF;
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    white-space: nowrap;
}

.auth-brand-pill-dot {
    width: 6px;
    height: 6px;
    border-radius: 999px;
    background: #818CF8;
    display: inline-block;
}

.auth-divider {
    height: 1px;
    background: #EEF2F7;
    margin: 0.9rem 0 0.9rem 0;
}

/* Welcome Copy */
.auth-welcome-title {
    margin: 0 0 0.42rem 0;
    font-size: 1.5rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.026em;
    line-height: 1.22;
}

.auth-welcome-desc {
    margin: 0;
    font-size: 0.91rem;
    color: #475569;
    line-height: 1.56;
}

/* Compact Feature Highlights */
.auth-features-box {
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 0.82rem 0.92rem;
    margin: 0.95rem 0 0.2rem 0;
    display: flex;
    flex-direction: column;
    gap: 0.68rem;
}

.auth-feature-item {
    display: flex;
    align-items: flex-start;
    gap: 0.72rem;
}

.auth-feature-icon {
    width: 30px;
    height: 30px;
    border-radius: 9px;
    background: #FFFFFF;
    border: 1px solid rgba(99, 102, 241, 0.22);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 1px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

.auth-feature-title {
    font-size: 0.84rem;
    font-weight: 600;
    color: #0F172A;
    line-height: 1.3;
}

.auth-feature-desc {
    font-size: 0.775rem;
    color: #64748B;
    line-height: 1.4;
    margin-top: 1px;
}

/* Primary Auth0 CTA Button */
.stApp:has(.st-key-auth_login_page) .st-key-auth_login_btn button,
.stApp:has(.st-key-auth_login_page) .st-key-auth_login_btn [data-testid="stBaseButton-primary"] {
    width: 100% !important;
    min-height: 46px !important;
    height: 46px !important;
    border-radius: 11px !important;
    border: none !important;
    background: linear-gradient(135deg, #4F46E5 0%, #6366F1 52%, #7C3AED 100%) !important;
    color: #FFFFFF !important;
    font-size: 0.94rem !important;
    font-weight: 600 !important;
    letter-spacing: -0.01em !important;
    box-shadow:
        0 6px 18px rgba(79, 70, 229, 0.28),
        inset 0 1px 0 rgba(255, 255, 255, 0.16) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease, filter 0.15s ease !important;
}

.stApp:has(.st-key-auth_login_page) .st-key-auth_login_btn button:hover:not(:disabled),
.stApp:has(.st-key-auth_login_page) .st-key-auth_login_btn [data-testid="stBaseButton-primary"]:hover:not(:disabled) {
    transform: translateY(-1px) !important;
    filter: brightness(1.04) !important;
    box-shadow:
        0 10px 24px rgba(79, 70, 229, 0.36),
        inset 0 1px 0 rgba(255, 255, 255, 0.2) !important;
}

.stApp:has(.st-key-auth_login_page) .st-key-auth_login_btn button:active:not(:disabled),
.stApp:has(.st-key-auth_login_page) .st-key-auth_login_btn [data-testid="stBaseButton-primary"]:active:not(:disabled) {
    transform: translateY(0) !important;
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.26) !important;
}

.stApp:has(.st-key-auth_login_page) .st-key-auth_login_btn button:focus-visible,
.stApp:has(.st-key-auth_login_page) .st-key-auth_login_btn [data-testid="stBaseButton-primary"]:focus-visible {
    outline: none !important;
    box-shadow:
        0 0 0 3px rgba(99, 102, 241, 0.38),
        0 6px 18px rgba(79, 70, 229, 0.28) !important;
}

.stApp:has(.st-key-auth_login_page) .st-key-auth_login_btn button:disabled,
.stApp:has(.st-key-auth_login_page) .st-key-auth_login_btn [data-testid="stBaseButton-primary"]:disabled {
    opacity: 0.65 !important;
    cursor: not-allowed !important;
    transform: none !important;
}

/* Security Callout */
.auth-security-box {
    margin-top: 0.25rem;
    padding: 0.72rem 0.85rem;
    border-radius: 11px;
    background: linear-gradient(180deg, #F8FAFC 0%, #F1F5F9 100%);
    border: 1px solid #E2E8F0;
    display: flex;
    align-items: flex-start;
    gap: 0.65rem;
}

.auth-security-icon {
    width: 26px;
    height: 26px;
    border-radius: 8px;
    background: rgba(99, 102, 241, 0.10);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    margin-top: 1px;
}

.auth-security-title {
    font-size: 0.78rem;
    font-weight: 600;
    color: #0F172A;
    line-height: 1.25;
}

.auth-security-desc {
    font-size: 0.735rem;
    color: #475569;
    line-height: 1.45;
    margin-top: 2px;
}

@media (max-width: 640px) {
    .stApp:has(.st-key-auth_login_page) [data-testid="stMainBlockContainer"],
    .stApp:has(.st-key-auth_login_page) .block-container {
        padding: 1.1rem 0.85rem 1.5rem 0.85rem !important;
    }
    .stApp:has(.st-key-auth_login_page) .st-key-auth_login_card {
        border-radius: 16px !important;
        padding: 1.35rem 1.15rem 1.2rem 1.15rem !important;
    }
    .auth-welcome-title {
        font-size: 1.3rem;
    }
    .auth-welcome-desc {
        font-size: 0.86rem;
    }
}
</style>
"""


def render_login_gate() -> None:
    """Render the Auth0 login screen when a PostgreSQL-mode user is unauthenticated."""
    logo_svg = lucide_icon("logo", size=22, color="#FFFFFF", stroke_width=2.0)
    analysis_svg = lucide_icon("file-text", size=16, color="#4F46E5", stroke_width=1.9)
    ai_svg = lucide_icon("sparkles", size=16, color="#6366F1", stroke_width=1.9)
    citations_svg = lucide_icon("book-open", size=16, color="#7C3AED", stroke_width=1.9)
    shield_svg = lucide_icon("shield", size=15, color="#4F46E5", stroke_width=1.95)

    st.html(_LOGIN_SCOPED_CSS)

    with st.container(key="auth_login_page"):
        with st.container(key="auth_login_card", border=True):
            st.html(
                f"""
                <div>
                    <div class="auth-brand-row">
                        <div class="auth-brand-lockup">
                            <div class="auth-brand-mark">{logo_svg}</div>
                            <div>
                                <div class="auth-brand-name">PDF AI Assistant</div>
                                <div class="auth-brand-sub">Intelligent Document Workspace</div>
                            </div>
                        </div>
                        <div class="auth-brand-pill">
                            <span class="auth-brand-pill-dot"></span>
                            <span>Auth0 SSO</span>
                        </div>
                    </div>

                    <div class="auth-divider"></div>

                    <h1 class="auth-welcome-title">Welcome to PDF AI Assistant</h1>
                    <p class="auth-welcome-desc">
                        Your intelligent document workspace. Upload PDFs, discover insights, and get accurate AI-powered answers from your documents.
                    </p>

                    <div class="auth-features-box">
                        <div class="auth-feature-item">
                            <div class="auth-feature-icon">{analysis_svg}</div>
                            <div>
                                <div class="auth-feature-title">Smart PDF Analysis</div>
                                <div class="auth-feature-desc">Extract and understand information from your documents.</div>
                            </div>
                        </div>
                        <div class="auth-feature-item">
                            <div class="auth-feature-icon">{ai_svg}</div>
                            <div>
                                <div class="auth-feature-title">AI-Powered Answers</div>
                                <div class="auth-feature-desc">Ask questions and receive context-aware answers.</div>
                            </div>
                        </div>
                        <div class="auth-feature-item">
                            <div class="auth-feature-icon">{citations_svg}</div>
                            <div>
                                <div class="auth-feature-title">Verified Citations</div>
                                <div class="auth-feature-desc">Navigate directly to relevant PDF pages and source references.</div>
                            </div>
                        </div>
                    </div>
                </div>
                """
            )

            if st.button(
                "Continue with Auth0",
                type="primary",
                icon=":material/login:",
                width="stretch",
                key="auth_login_btn",
            ):
                with st.spinner("Redirecting to Auth0..."):
                    st.login()

            st.html(
                f"""
                <div class="auth-security-box">
                    <div class="auth-security-icon">{shield_svg}</div>
                    <div>
                        <div class="auth-security-title">Secure Authentication</div>
                        <div class="auth-security-desc">
                            Your identity is verified through Auth0 and your private document workspace is protected by tenant-isolated PostgreSQL storage.
                        </div>
                    </div>
                </div>
                """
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

    st.html(_LOGIN_SCOPED_CSS)

    with st.container(key="auth_login_page"):
        with st.container(key="auth_login_card", border=True):
            st.html(
                f"""
                <div style="text-align:center;padding:0.4rem 0.25rem 0.35rem 0.25rem;">
                    <div style="width:46px;height:46px;border-radius:14px;background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.25);display:inline-flex;align-items:center;justify-content:center;margin-bottom:0.85rem;">
                        {shield_svg}
                    </div>
                    <h2 style="margin:0 0 0.4rem 0;font-size:1.3rem;font-weight:700;color:#0F172A;">
                        {html.escape(title)}
                    </h2>
                    <p style="margin:0 0 0.75rem 0;font-size:0.88rem;color:#475569;line-height:1.55;">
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
