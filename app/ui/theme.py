"""Accessible dark environmental-tech theme for Smart Waste AI."""

from __future__ import annotations

import streamlit as st


# Streamlit renders BaseWeb menus and popovers in portals outside ``.stApp``.
# Keep their colours explicit rather than relying on inherited text colour.
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

:root {
    --sw-bg-main: #0D1411;
    --sw-bg-secondary: #141F19;
    --sw-bg-surface: #1C2921;
    --sw-bg-hover: #26372D;
    --sw-bg-selected: #294535;
    --sw-accent-primary: #35D399;
    --sw-accent-secondary: #B7E36A;
    --sw-text-main: #F2F5F2;
    --sw-text-muted: #9AA99F;
    --sw-text-on-accent: #071A11;
    --sw-border-subtle: rgba(242, 245, 242, 0.14);
    --sw-border-accent: rgba(53, 211, 153, 0.70);
    --sw-focus-ring: 0 0 0 2px rgba(53, 211, 153, 0.38);
}

html, body, .stApp {
    background-color: var(--sw-bg-main) !important;
    color: var(--sw-text-main);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Hide default Streamlit chrome. */
[data-testid="stSidebar"], [data-testid="collapsedControl"],
[data-testid="stSidebarNav"], header[data-testid="stHeader"],
#MainMenu, footer { display: none !important; visibility: hidden !important; }

.block-container { padding-top: 1.25rem !important; padding-bottom: 3rem !important; max-width: 1380px !important; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4 { font-family: 'Manrope', 'Inter', sans-serif !important; color: var(--sw-text-main) !important; letter-spacing: -0.02em; }

/* Do not target generic div/span elements: BaseWeb menus are portaled into body. */
.stApp label, .stApp [data-testid="stWidgetLabel"] { color: var(--sw-text-main) !important; }
.stApp [data-testid="stCaptionContainer"] { color: var(--sw-text-muted) !important; }

/* Reusable application surfaces. */
.sw-nav-brand { display: flex; align-items: center; gap: 10px; padding: 6px 0; }
.sw-nav-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--sw-accent-primary); display: inline-block; }
.sw-nav-title { font-family: 'Manrope', sans-serif; font-weight: 800; font-size: 1.05rem; color: var(--sw-text-main); letter-spacing: -0.02em; }
.sw-nav-divider { height: 1px; background: var(--sw-border-subtle); margin: 0.65rem 0 1.4rem; }
.sw-card { background: var(--sw-bg-secondary); border: 1px solid var(--sw-border-subtle); border-radius: 16px; padding: 20px 22px; margin-bottom: 14px; }
.sw-card-surface { background: var(--sw-bg-surface); border: 1px solid var(--sw-border-subtle); border-radius: 14px; padding: 18px 20px; }
.sw-eyebrow { font-size: 0.74rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; color: var(--sw-accent-primary); margin-bottom: 6px; }
.sw-muted { color: var(--sw-text-muted) !important; font-size: 0.92rem; line-height: 1.55; }
.sw-pill { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.75rem; font-weight: 600; background: rgba(53, 211, 153, 0.14); color: var(--sw-accent-primary); border: 1px solid rgba(53, 211, 153, 0.3); }
.sw-pill-warn { background: rgba(183, 227, 106, 0.14); color: var(--sw-accent-secondary); border-color: rgba(183, 227, 106, 0.3); }
.sw-pill-muted { background: rgba(154, 169, 159, 0.12); color: var(--sw-text-muted); border-color: rgba(154, 169, 159, 0.25); }
.sw-hero { background: linear-gradient(135deg, #141F19 0%, #0D1411 70%); border: 1px solid var(--sw-border-subtle); border-radius: 20px; padding: 34px 36px; margin-bottom: 24px; }
.sw-hero-title { font-family: 'Manrope', sans-serif; font-size: 2.35rem; font-weight: 800; line-height: 1.12; color: var(--sw-text-main); margin: 10px 0 14px; }

/* Buttons and interactive states. */
.stButton > button, [data-testid="stFileUploader"] button { border-radius: 10px !important; font-weight: 600 !important; font-size: 0.875rem !important; border: 1px solid var(--sw-border-subtle) !important; background-color: var(--sw-bg-secondary) !important; color: var(--sw-text-main) !important; transition: background-color 0.18s ease, border-color 0.18s ease, color 0.18s ease !important; }
.stButton > button:hover, [data-testid="stFileUploader"] button:hover { border-color: var(--sw-border-accent) !important; background-color: var(--sw-bg-hover) !important; color: var(--sw-accent-primary) !important; }
.stButton > button[kind="primary"] { background-color: var(--sw-accent-primary) !important; color: var(--sw-text-on-accent) !important; border-color: var(--sw-accent-primary) !important; }
.stButton > button[kind="primary"]:hover { background-color: #2BC08A !important; color: var(--sw-text-on-accent) !important; }
button:focus-visible, input:focus-visible, textarea:focus-visible { outline: none !important; box-shadow: var(--sw-focus-ring) !important; }
.stButton > button:disabled, [data-testid="stFileUploader"] button:disabled { opacity: 1 !important; background-color: var(--sw-bg-surface) !important; color: var(--sw-text-muted) !important; border-color: var(--sw-border-subtle) !important; cursor: not-allowed; }

/* Inputs, placeholders, and selected values. */
[data-baseweb="select"] > div, [data-baseweb="input"] > div,
[data-baseweb="textarea"], .stTextInput input, .stNumberInput input,
.stTextArea textarea { background-color: var(--sw-bg-secondary) !important; border-color: var(--sw-border-subtle) !important; color: var(--sw-text-main) !important; }
[data-baseweb="select"] input, [data-baseweb="input"] input,
[data-baseweb="select"] [role="combobox"],
.stTextInput input, .stNumberInput input, .stTextArea textarea { color: var(--sw-text-main) !important; caret-color: var(--sw-accent-primary) !important; }
[data-baseweb="select"] [data-baseweb="tag"] { background-color: var(--sw-bg-hover) !important; border: 1px solid var(--sw-border-subtle) !important; color: var(--sw-text-main) !important; }
[data-baseweb="select"] [data-baseweb="tag"] span { color: var(--sw-text-main) !important; }
[data-baseweb="select"] [data-baseweb="tag"] svg { fill: var(--sw-text-muted) !important; }
[data-baseweb="select"] input::placeholder, [data-baseweb="input"] input::placeholder,
.stTextInput input::placeholder, .stNumberInput input::placeholder,
.stTextArea textarea::placeholder { color: var(--sw-text-muted) !important; opacity: 1 !important; }
[data-baseweb="input"] input:disabled, .stTextInput input:disabled,
.stNumberInput input:disabled, .stTextArea textarea:disabled { background-color: var(--sw-bg-surface) !important; color: var(--sw-text-muted) !important; opacity: 1 !important; cursor: not-allowed; }
[data-baseweb="select"] > div:focus-within, [data-baseweb="input"] > div:focus-within,
[data-baseweb="textarea"]:focus-within { border-color: var(--sw-accent-primary) !important; box-shadow: var(--sw-focus-ring) !important; }

/* BaseWeb dropdowns are portaled outside .stApp. */
[data-baseweb="popover"], [data-baseweb="menu"], ul[role="listbox"], div[role="listbox"] { background-color: var(--sw-bg-surface) !important; color: var(--sw-text-main) !important; border: 1px solid var(--sw-border-subtle) !important; border-radius: 10px !important; box-shadow: 0 12px 28px rgba(0, 0, 0, 0.34) !important; }
[role="option"], [data-baseweb="menu"] [role="menuitem"] { background-color: transparent !important; color: var(--sw-text-main) !important; }
[role="option"] *, [data-baseweb="menu"] [role="menuitem"] * { color: inherit !important; }
[role="option"]:hover, [role="option"][aria-selected="true"], [data-baseweb="menu"] [role="menuitem"]:hover { background-color: var(--sw-bg-hover) !important; color: var(--sw-text-main) !important; }
[role="option"][aria-selected="true"] { background-color: var(--sw-bg-selected) !important; }
[role="option"][aria-disabled="true"] { color: var(--sw-text-muted) !important; opacity: 1 !important; }
[role="option"]:focus-visible, [data-baseweb="menu"] [role="menuitem"]:focus-visible { outline: 2px solid var(--sw-accent-primary) !important; outline-offset: -2px; }

/* File uploads, radios, checkboxes, sliders, tabs, expanders, and metrics. */
[data-testid="stFileUploader"] { background-color: var(--sw-bg-secondary) !important; border: 1px dashed var(--sw-border-accent) !important; border-radius: 14px !important; padding: 14px !important; }
[data-testid="stFileUploaderDropzone"] { background-color: var(--sw-bg-secondary) !important; color: var(--sw-text-main) !important; }
[data-testid="stFileUploaderDropzone"] p, [data-testid="stFileUploaderDropzone"] span { color: var(--sw-text-main) !important; }
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label { color: var(--sw-text-main) !important; }
[data-testid="stSlider"] [data-baseweb="slider"] div { color: var(--sw-text-main); }
[data-testid="stTabs"] button[role="tab"] { color: var(--sw-text-muted) !important; font-weight: 600 !important; }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color: var(--sw-accent-primary) !important; border-bottom-color: var(--sw-accent-primary) !important; }
[data-testid="stExpander"] { background-color: var(--sw-bg-secondary) !important; border: 1px solid var(--sw-border-subtle) !important; border-radius: 12px !important; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * { color: var(--sw-text-main) !important; }
[data-testid="stMetric"] { background-color: var(--sw-bg-secondary) !important; border: 1px solid var(--sw-border-subtle) !important; border-radius: 14px !important; padding: 16px 18px !important; }
[data-testid="stMetricLabel"] { color: var(--sw-text-muted) !important; font-size: 0.8rem !important; font-weight: 500 !important; }
[data-testid="stMetricValue"] { color: var(--sw-text-main) !important; font-family: 'Manrope', sans-serif !important; font-weight: 700 !important; }

/* Dataframe cells are canvas-rendered by Streamlit; config.toml sets their internal colours. */
[data-testid="stDataFrame"], [data-testid="stDataEditor"] { border: 1px solid var(--sw-border-subtle) !important; border-radius: 10px !important; overflow: hidden; }
[data-testid="stAlert"] { border-radius: 10px !important; }
[data-testid="stAlert"] p, [data-testid="stAlert"] span { color: inherit !important; }
</style>
"""


def inject_theme() -> None:
    """Inject scoped global styles for Streamlit and its portaled menus."""
    st.markdown(THEME_CSS, unsafe_allow_html=True)
