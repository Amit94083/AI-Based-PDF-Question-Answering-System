"""
UI Theme, Design Tokens, Custom CSS, and Lucide-style SVG Icon Library.
"""

from __future__ import annotations

import html
import streamlit as st

PALETTE = {
    "bg_primary": "#F8FAFC",
    "bg_sidebar": "#111827",
    "accent_primary": "#6366F1",
    "accent_secondary": "#8B5CF6",
    "text_main": "#111827",
    "text_secondary": "#64748B",
    "card_bg": "#FFFFFF",
    "border": "#E5E7EB",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
}

_SVG_PATHS: dict[str, str] = {
    "logo": (
        '<path d="M14.5 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7.5L14.5 2z"/>'
        '<polyline points="14 2 14 8 20 8"/>'
        '<path d="M9 13h6"/><path d="M9 17h4"/>'
    ),
    "plus": '<path d="M5 12h14"/><path d="M12 5v14"/>',
    "dashboard": (
        '<rect width="7" height="9" x="3" y="3" rx="1"/>'
        '<rect width="7" height="5" x="14" y="3" rx="1"/>'
        '<rect width="7" height="9" x="14" y="12" rx="1"/>'
        '<rect width="7" height="5" x="3" y="16" rx="1"/>'
    ),
    "folder": (
        '<path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>'
    ),
    "file-text": (
        '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/>'
        '<path d="M14 2v4a2 2 0 0 0 2 2h4"/>'
        '<path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/>'
    ),
    "message-square": (
        '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>'
    ),
    "history": (
        '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/>'
        '<path d="M3 3v5h5"/>'
        '<path d="M12 7v5l4 2"/>'
    ),
    "settings": (
        '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "info": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M12 16v-4"/><path d="M12 8h.01"/>'
    ),
    "upload-cloud": (
        '<path d="M4 14.899A7 7 0 1 1 15.71 8h1.79a4.5 4.5 0 0 1 2.5 8.242"/>'
        '<path d="M12 12v9"/><path d="m16 16-4-4-4 4"/>'
    ),
    "database": (
        '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
        '<path d="M3 5V19A9 3 0 0 0 21 19V5"/>'
        '<path d="M3 12A9 3 0 0 0 21 12"/>'
    ),
    "sparkles": (
        '<path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"/>'
        '<path d="M5 3v4"/><path d="M19 17v4"/><path d="M3 5h4"/><path d="M17 19h4"/>'
    ),
    "help-circle": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/>'
        '<path d="M12 17h.01"/>'
    ),
    "layers": (
        '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>'
        '<path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/>'
        '<path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>'
    ),
    "cpu": (
        '<rect width="16" height="16" x="4" y="4" rx="2"/>'
        '<rect width="6" height="6" x="9" y="9" rx="1"/>'
        '<path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/>'
        '<path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>'
    ),
    "check-circle": (
        '<circle cx="12" cy="12" r="10"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    "user": (
        '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/>'
        '<circle cx="12" cy="7" r="4"/>'
    ),
    "search": '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
    "book-open": (
        '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/>'
        '<path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>'
    ),
    "shield": (
        '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>'
        '<path d="m9 12 2 2 4-4"/>'
    ),
    "arrow-right": '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
    "trash": (
        '<path d="M3 6h18"/><path d="M19 6v14c0 1-1 2-2 2H7c-1 0-2-1-2-2V6"/>'
        '<path d="M8 6V4c0-1 1-2 2-2h4c1 0 2 1 2 2v2"/>'
    ),
    "sliders": (
        '<line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/>'
        '<line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/>'
        '<line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/>'
        '<line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/>'
        '<line x1="18" x2="22" y1="16" y2="16"/>'
    ),
    "copy": (
        '<rect width="14" height="14" x="8" y="8" rx="2" ry="2"/>'
        '<path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>'
    ),
    "eye": (
        '<path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
}


def lucide_icon(
    name: str,
    size: int = 18,
    color: str = "currentColor",
    stroke_width: float = 1.85,
) -> str:
    """Return an inline Lucide-style SVG icon."""
    paths = _SVG_PATHS.get(name, _SVG_PATHS["file-text"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{html.escape(color)}" '
        f'stroke-width="{stroke_width}" stroke-linecap="round" stroke-linejoin="round" '
        f'style="display:inline-block;vertical-align:middle;flex-shrink:0;">'
        f"{paths}</svg>"
    )


def inject_global_css() -> None:
    """Inject the complete SaaS design system CSS into the Streamlit app."""
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-primary: #F8FAFC;
    --bg-sidebar: #111827;
    --accent-primary: #6366F1;
    --accent-secondary: #8B5CF6;
    --text-main: #111827;
    --text-secondary: #64748B;
    --card-bg: #FFFFFF;
    --border-color: #E5E7EB;
    --success: #10B981;
    --warning: #F59E0B;
}

html, body, [class*="css"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    color: #111827;
    -webkit-font-smoothing: antialiased;
}

.stApp {
    background-color: #F8FAFC;
}

/* Clean Streamlit chrome while keeping sidebar collapse button */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
[data-testid="stDeployButton"] { display: none; }
[data-testid="stHeader"] {
    background: transparent;
    height: 2.75rem;
}

.block-container {
    max-width: 1460px;
    padding-top: 1.25rem;
    padding-bottom: 2rem;
    padding-left: 2rem;
    padding-right: 2rem;
}

/* Subtle custom scrollbars */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: #CBD5E1; border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: #94A3B8; }

/* ================= SIDEBAR ================= */
[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #1F2937;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 0.9rem;
    padding-bottom: 0.9rem;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: #D1D5DB;
}

[data-testid="stSidebar"] hr {
    border-color: #1F2937;
    margin: 0.7rem 0;
}

/* Sidebar primary CTA (+ New Chat) */
[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    font-weight: 600;
    font-size: 0.86rem;
    min-height: 39px;
    box-shadow: 0 2px 10px rgba(99, 102, 241, 0.3);
    transition: transform 0.14s ease, box-shadow 0.14s ease, opacity 0.14s ease;
}

[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    opacity: 0.95;
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.42);
}

/* Sidebar secondary nav buttons */
[data-testid="stSidebar"] .stButton > button[kind="secondary"] {
    background: transparent;
    color: #CBD5E1;
    border: 1px solid transparent;
    border-radius: 9px;
    font-weight: 500;
    font-size: 0.855rem;
    min-height: 36px;
    justify-content: flex-start;
    text-align: left;
    padding: 0.38rem 0.75rem;
    transition: background-color 0.14s ease, color 0.14s ease, border-color 0.14s ease;
}

[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {
    background-color: rgba(255, 255, 255, 0.06);
    color: #F9FAFB;
    border-color: rgba(255, 255, 255, 0.08);
}

/* Real parent container keys for active sidebar nav & recent chat items */
[data-testid="stSidebar"] .st-key-sidebar_active_nav button[kind="secondary"],
[data-testid="stSidebar"] .st-key-sidebar_active_conv button[kind="secondary"] {
    background: linear-gradient(90deg, rgba(99, 102, 241, 0.22) 0%, rgba(139, 92, 246, 0.14) 100%) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(99, 102, 241, 0.45) !important;
    font-weight: 600 !important;
    box-shadow: inset 3px 0 0 #6366F1;
}

.sidebar-section-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #6B7280;
    margin: 0.55rem 0 0.3rem 0.25rem;
}

/* ================= MAIN BUTTONS ================= */
[data-testid="stMain"] .stButton > button {
    border-radius: 9px;
    font-weight: 500;
    font-size: 0.855rem;
    min-height: 37px;
    transition: all 0.15s ease;
}

[data-testid="stMain"] .stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%);
    border: none;
    color: #FFFFFF;
    box-shadow: 0 1px 4px rgba(99, 102, 241, 0.24);
}

[data-testid="stMain"] .stButton > button[kind="primary"]:hover {
    opacity: 0.94;
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.32);
}

[data-testid="stMain"] .stButton > button[kind="secondary"] {
    background-color: #FFFFFF;
    color: #111827;
    border: 1px solid #E5E7EB;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02);
}

[data-testid="stMain"] .stButton > button[kind="secondary"]:hover:not(:disabled) {
    border-color: #6366F1;
    color: #4F46E5;
    background-color: #EEF2FF;
}

[data-testid="stMain"] .stButton > button[kind="tertiary"] {
    color: #6366F1;
    font-weight: 600;
}

/* ================= HERO & HEADERS ================= */
.saas-hero {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 16px;
    padding: 1.55rem 1.85rem;
    margin-bottom: 1.15rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    background-image: radial-gradient(circle at 92% 18%, rgba(99, 102, 241, 0.09) 0%, rgba(139, 92, 246, 0.04) 36%, transparent 65%);
}

.saas-hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 3px 10px;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.09);
    color: #4F46E5;
    font-size: 0.74rem;
    font-weight: 600;
    margin-bottom: 0.65rem;
}

.saas-hero h1 {
    font-size: 1.75rem;
    font-weight: 700;
    color: #111827;
    letter-spacing: -0.025em;
    line-height: 1.2;
    margin: 0 0 0.4rem 0;
}

.saas-hero p {
    font-size: 0.94rem;
    color: #64748B;
    margin: 0;
    max-width: 680px;
    line-height: 1.5;
}

.page-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 1.15rem;
    padding-bottom: 0.85rem;
    border-bottom: 1px solid #E5E7EB;
}

.page-header-title {
    font-size: 1.4rem;
    font-weight: 700;
    color: #111827;
    letter-spacing: -0.02em;
    margin: 0;
}

.page-header-sub {
    font-size: 0.86rem;
    color: #64748B;
    margin: 0.2rem 0 0 0;
}

/* ================= CARDS ================= */
.stat-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 1.05rem 1.15rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
    height: 100%;
}

.stat-card:hover {
    border-color: #CBD5E1;
    box-shadow: 0 4px 12px rgba(15, 23, 42, 0.05);
}

.stat-card-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.55rem;
}

.stat-card-label {
    font-size: 0.73rem;
    font-weight: 600;
    color: #64748B;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

.stat-card-icon {
    width: 32px;
    height: 32px;
    border-radius: 9px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.stat-card-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #111827;
    letter-spacing: -0.02em;
    line-height: 1.15;
}

.stat-card-sub {
    font-size: 0.76rem;
    color: #64748B;
    margin-top: 0.3rem;
}

[data-testid="stFileUploader"] section {
    background-color: #F8FAFC;
    border: 1.5px dashed #CBD5E1;
    border-radius: 12px;
    padding: 1.15rem 1.15rem;
    transition: border-color 0.15s ease, background-color 0.15s ease;
}

[data-testid="stFileUploader"] section:hover {
    border-color: #6366F1;
    background-color: #EEF2FF;
}

.saas-card {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 14px;
    padding: 1.1rem 1.2rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}

.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 600;
    white-space: nowrap;
}

.status-pill-success {
    background: rgba(16, 185, 129, 0.12);
    color: #059669;
}

.status-pill-accent {
    background: rgba(99, 102, 241, 0.11);
    color: #4F46E5;
}

.status-pill-warn {
    background: rgba(245, 158, 11, 0.13);
    color: #B45309;
}

.status-pill-muted {
    background: #F1F5F9;
    color: #64748B;
}

/* ================= WORKSPACE & CHAT ================= */
.workspace-panel-header {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 0.72rem 0.95rem;
    margin-bottom: 0.65rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 0.75rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02);
}

.chat-bubble-user {
    background: linear-gradient(135deg, #6366F1 0%, #7C3AED 100%);
    color: #FFFFFF;
    padding: 0.78rem 1rem;
    border-radius: 14px 14px 4px 14px;
    margin: 0.35rem 0 0.65rem auto;
    max-width: 86%;
    font-size: 0.9rem;
    line-height: 1.5;
    box-shadow: 0 2px 8px rgba(99, 102, 241, 0.18);
    word-wrap: break-word;
}

.chat-bubble-assistant {
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    color: #111827;
    padding: 0.95rem 1.05rem;
    border-radius: 14px 14px 14px 4px;
    margin: 0.25rem 0 0.4rem 0;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02);
}

.chat-role-label {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 0.74rem;
    font-weight: 600;
    color: #64748B;
    margin: 0.2rem 0 0.3rem 0;
}

/* Thinking animation */
@keyframes pulseDot {
    0%, 80%, 100% { transform: scale(0.75); opacity: 0.4; }
    40% { transform: scale(1.1); opacity: 1; }
}

.thinking-box {
    display: flex;
    align-items: center;
    gap: 10px;
    background: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 12px;
    padding: 0.8rem 1rem;
    color: #64748B;
    font-size: 0.86rem;
    margin-top: 0.35rem;
}

.thinking-dots span {
    display: inline-block;
    width: 6px;
    height: 6px;
    margin: 0 2px;
    background: #6366F1;
    border-radius: 50%;
    animation: pulseDot 1.3s infinite ease-in-out;
}

.thinking-dots span:nth-child(2) { animation-delay: 0.2s; }
.thinking-dots span:nth-child(3) { animation-delay: 0.4s; }

/* Empty State */
.empty-state {
    background: #FFFFFF;
    border: 1px dashed #CBD5E1;
    border-radius: 14px;
    padding: 2rem 1.5rem;
    text-align: center;
}

.empty-state-icon {
    width: 44px;
    height: 44px;
    border-radius: 11px;
    background: rgba(99, 102, 241, 0.1);
    color: #6366F1;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin-bottom: 0.75rem;
}

.empty-state h3 {
    font-size: 1rem;
    font-weight: 600;
    color: #111827;
    margin: 0 0 0.3rem 0;
}

.empty-state p {
    font-size: 0.86rem;
    color: #64748B;
    margin: 0 auto;
    max-width: 440px;
    line-height: 1.5;
}

/* Inputs */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    background-color: #FFFFFF;
    border: 1px solid #E5E7EB;
    border-radius: 9px;
    color: #111827;
}

[data-testid="stTextInput"] input:focus {
    border-color: #6366F1;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.12);
}

/* Adaptive desktop/mobile heights for workspace viewports */
.st-key-ws_pdf_viewport,
.st-key-ws_chat_stream,
.st-key-ws_summary_stream {
    height: clamp(420px, 65vh, 620px) !important;
}

@media (max-width: 1024px) {
    .st-key-ws_split_pane > [data-testid="stHorizontalBlock"],
    .st-key-ws_split_pane > div > [data-testid="stHorizontalBlock"] {
        flex-direction: column !important;
        gap: 1.15rem !important;
    }
    .st-key-ws_split_pane > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    .st-key-ws_split_pane > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        width: 100% !important;
        flex: 1 1 100% !important;
        min-width: 100% !important;
    }
    .st-key-ws_pdf_viewport,
    .st-key-ws_chat_stream,
    .st-key-ws_summary_stream {
        height: clamp(320px, 52vh, 480px) !important;
    }
}

@media (max-width: 900px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .saas-hero {
        padding: 1.25rem;
    }
    .saas-hero h1 {
        font-size: 1.4rem;
    }
}

@media (max-width: 640px) {
    .st-key-ws_pdf_toolbar > [data-testid="stHorizontalBlock"],
    .st-key-ws_pdf_toolbar > div > [data-testid="stHorizontalBlock"],
    .st-key-ws_ai_header > [data-testid="stHorizontalBlock"],
    .st-key-ws_ai_header > div > [data-testid="stHorizontalBlock"],
    .st-key-ws_top_bar > [data-testid="stHorizontalBlock"],
    .st-key-ws_top_bar > div > [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 0.5rem !important;
    }
    .st-key-ws_pdf_toolbar > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"],
    .st-key-ws_pdf_toolbar > div > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
    .st-key-ws_pdf_viewport,
    .st-key-ws_chat_stream,
    .st-key-ws_summary_stream {
        height: clamp(270px, 46vh, 400px) !important;
    }
    .chat-bubble-user {
        max-width: 94%;
    }
}
</style>
        """,
        unsafe_allow_html=True,
    )
