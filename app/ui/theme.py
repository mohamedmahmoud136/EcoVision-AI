"""Dark environmental-tech theme and global CSS for Smart Waste AI."""

from __future__ import annotations

import streamlit as st

THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

:root {
    --bg-main: #0D1411;
    --bg-secondary: #141F19;
    --bg-surface: #1C2921;
    --accent-primary: #35D399;
    --accent-secondary: #B7E36A;
    --text-main: #F2F5F2;
    --text-muted: #9AA99F;
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-accent: rgba(53, 211, 153, 0.35);
}

html, body, [class*="css"], .stApp {
    background-color: var(--bg-main) !important;
    color: var(--text-main) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* Hide default Streamlit sidebar, collapse control, header chrome, and footer */
[data-testid="stSidebar"],
[data-testid="collapsedControl"],
[data-testid="stSidebarNav"],
header[data-testid="stHeader"],
#MainMenu,
footer {
    display: none !important;
    visibility: hidden !important;
}

.block-container {
    padding-top: 1.25rem !important;
    padding-bottom: 3rem !important;
    max-width: 1380px !important;
}

h1, h2, h3, h4 {
    font-family: 'Manrope', 'Inter', sans-serif !important;
    color: var(--text-main) !important;
    letter-spacing: -0.02em;
}

p, span, label, div {
    color: var(--text-main);
}

/* Top Navigation Bar */
.sw-nav-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 6px 0;
}
.sw-nav-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: var(--accent-primary);
    display: inline-block;
}
.sw-nav-title {
    font-family: 'Manrope', sans-serif;
    font-weight: 800;
    font-size: 1.05rem;
    color: var(--text-main);
    letter-spacing: -0.02em;
}
.sw-nav-divider {
    height: 1px;
    background: var(--border-subtle);
    margin: 0.65rem 0 1.4rem 0;
}

/* Buttons */
.stButton > button {
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.875rem !important;
    border: 1px solid var(--border-subtle) !important;
    background-color: var(--bg-secondary) !important;
    color: var(--text-main) !important;
    transition: all 0.18s ease !important;
    padding: 0.48rem 0.9rem !important;
}
.stButton > button:hover {
    border-color: var(--border-accent) !important;
    background-color: var(--bg-surface) !important;
    color: var(--accent-primary) !important;
}
.stButton > button[kind="primary"] {
    background-color: var(--accent-primary) !important;
    color: #08120D !important;
    border-color: var(--accent-primary) !important;
}
.stButton > button[kind="primary"]:hover {
    background-color: #2bc08a !important;
    color: #08120D !important;
}

/* Metric Cards */
[data-testid="stMetric"] {
    background-color: var(--bg-secondary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 14px !important;
    padding: 16px 18px !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-muted) !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
}
[data-testid="stMetricValue"] {
    color: var(--text-main) !important;
    font-family: 'Manrope', sans-serif !important;
    font-weight: 700 !important;
}

/* File Uploader */
[data-testid="stFileUploader"] {
    background-color: var(--bg-secondary) !important;
    border: 1px dashed rgba(53, 211, 153, 0.35) !important;
    border-radius: 14px !important;
    padding: 14px !important;
}
[data-testid="stFileUploaderDropzone"] {
    background-color: var(--bg-secondary) !important;
    color: var(--text-muted) !important;
}

/* Inputs, Selectbox, Tabs, Expanders, Dataframes */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div {
    background-color: var(--bg-secondary) !important;
    border-color: var(--border-subtle) !important;
    color: var(--text-main) !important;
}
[data-testid="stTabs"] button[role="tab"] {
    color: var(--text-muted) !important;
    font-weight: 600 !important;
}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: var(--accent-primary) !important;
    border-bottom-color: var(--accent-primary) !important;
}
[data-testid="stExpander"] {
    background-color: var(--bg-secondary) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
}

/* Custom SaaS Surfaces */
.sw-card {
    background: var(--bg-secondary);
    border: 1px solid var(--border-subtle);
    border-radius: 16px;
    padding: 20px 22px;
    margin-bottom: 14px;
}
.sw-card-surface {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    padding: 18px 20px;
}
.sw-eyebrow {
    font-size: 0.74rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--accent-primary);
    margin-bottom: 6px;
}
.sw-muted {
    color: var(--text-muted) !important;
    font-size: 0.92rem;
    line-height: 1.55;
}
.sw-pill {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    background: rgba(53, 211, 153, 0.14);
    color: var(--accent-primary);
    border: 1px solid rgba(53, 211, 153, 0.3);
}
.sw-pill-warn {
    background: rgba(183, 227, 106, 0.14);
    color: var(--accent-secondary);
    border: 1px solid rgba(183, 227, 106, 0.3);
}
.sw-pill-muted {
    background: rgba(154, 169, 159, 0.12);
    color: var(--text-muted);
    border: 1px solid rgba(154, 169, 159, 0.25);
}
.sw-hero {
    background: linear-gradient(135deg, #141F19 0%, #0D1411 70%);
    border: 1px solid var(--border-subtle);
    border-radius: 20px;
    padding: 34px 36px;
    margin-bottom: 24px;
}
.sw-hero-title {
    font-family: 'Manrope', sans-serif;
    font-size: 2.35rem;
    font-weight: 800;
    line-height: 1.12;
    color: var(--text-main);
    margin: 10px 0 14px 0;
}
</style>
"""


def inject_theme() -> None:
    """Inject the global dark environmental-tech CSS."""
    st.markdown(THEME_CSS, unsafe_allow_html=True)
