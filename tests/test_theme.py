"""Regression coverage for the global Streamlit colour system."""

from __future__ import annotations

from pathlib import Path

from app.ui.theme import THEME_CSS


def test_dark_theme_uses_the_accessible_environmental_palette() -> None:
    config_path = Path(__file__).resolve().parents[1] / ".streamlit" / "config.toml"
    config = config_path.read_text(encoding="utf-8")

    for setting in (
        'base = "dark"',
        'backgroundColor = "#0D1411"',
        'secondaryBackgroundColor = "#141F19"',
        'textColor = "#F2F5F2"',
        'primaryColor = "#35D399"',
        'dataframeHeaderBackgroundColor = "#1C2921"',
    ):
        assert setting in config


def _contrast_ratio(foreground: str, background: str) -> float:
    def luminance(color: str) -> float:
        channels = [int(color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
        linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    lighter, darker = sorted((luminance(foreground), luminance(background)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


def test_text_and_disabled_states_meet_wcag_aa_contrast() -> None:
    for foreground, background in (
        ("#F2F5F2", "#1C2921"),
        ("#F2F5F2", "#294535"),
        ("#9AA99F", "#141F19"),
        ("#071A11", "#35D399"),
    ):
        assert _contrast_ratio(foreground, background) >= 4.5


def test_portaled_dropdowns_have_explicit_dark_surfaces_and_readable_states() -> None:
    # This broad selector caused white dropdown text to leak onto Streamlit's
    # light default portal surface. It must never return.
    assert "p, span, label, div" not in THEME_CSS
    assert ".stApp [data-testid=\"stMarkdownContainer\"] p" not in THEME_CSS
    assert "[data-baseweb=\"popover\"]" in THEME_CSS
    assert "[role=\"option\"]" in THEME_CSS
    assert "--sw-bg-surface: #1C2921" in THEME_CSS
    assert "--sw-bg-hover: #26372D" in THEME_CSS
    assert "--sw-bg-selected: #294535" in THEME_CSS
    assert "--sw-text-main: #F2F5F2" in THEME_CSS
    assert "[role=\"option\"][aria-selected=\"true\"]" in THEME_CSS
    assert "[role=\"option\"][aria-disabled=\"true\"]" in THEME_CSS
    assert "[role=\"option\"]:focus-visible" in THEME_CSS


def test_widget_styles_cover_inputs_uploads_tabs_tables_and_alerts() -> None:
    for selector in (
        "stFileUploader",
        "stTextInput",
        "stNumberInput",
        "stTextArea",
        "stButton",
        "stRadio",
        "stCheckbox",
        "stSlider",
        "stTabs",
        "stExpander",
        "stMetric",
        "stDataFrame",
        "stDataEditor",
        "stAlert",
    ):
        assert selector in THEME_CSS
    assert "[data-baseweb=\"select\"]" in THEME_CSS
    assert "[data-baseweb=\"tag\"]" in THEME_CSS
    assert "button:disabled" in THEME_CSS
    assert "input:disabled" in THEME_CSS
    assert "aria-disabled=\"true\"" in THEME_CSS
    assert "[data-testid=\"stFileUploaderDropzone\"] *" not in THEME_CSS
