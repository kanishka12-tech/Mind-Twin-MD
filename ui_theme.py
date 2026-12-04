"""Botanical high-contrast UI theme and hero layout for MindTwin-MD."""

import base64
from pathlib import Path
import streamlit as st

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

THEMES = {
    "🍋 Fresh Botanical Studio (Crisp White & Lime)": {
        "image": "there_is_hope.jpg",
        "outer_bg": "#E9F6B0",
        "overlay": "rgba(234, 247, 178, 0.94)",
        "card_bg": "#FFFFFF",
        "sidebar_bg": "#F7FAEE",
        "heading": "#13201E",
        "text": "#1B2B28",
        "muted": "#4B5E5A",
        "accent": "#13443C",
        "accent_hover": "#0D332D",
        "lime": "#DAF285",
        "lime_hover": "#CEE96E",
        "mint": "#67C1A7",
        "border": "#D8E4C8",
        "btn_primary_bg": "#DAF285",
        "btn_primary_fg": "#13201E",
    },
    "🌿 Serene Hope (Soft Mint & Botanical)": {
        "image": "there_is_hope.jpg",
        "outer_bg": "#E6F4F1",
        "card_bg": "#FFFFFF",
        "sidebar_bg": "#F2FAF8",
        "heading": "#0D3B40",
        "text": "#132A2E",
        "muted": "#3F6268",
        "accent": "#165E66",
        "accent_hover": "#0F454B",
        "lime": "#B9EBD9",
        "lime_hover": "#9EE0C9",
        "mint": "#2E9B8C",
        "border": "#CBE4E0",
        "btn_primary_bg": "#165E66",
        "btn_primary_fg": "#FFFFFF",
    },
    "🧠 Mindscape Cloud (Clean Slate & White)": {
        "image": "disorder_wordcloud.jpg",
        "outer_bg": "#EEF2F7",
        "card_bg": "#FFFFFF",
        "sidebar_bg": "#F6F8FB",
        "heading": "#111827",
        "text": "#1F2937",
        "muted": "#4B5563",
        "accent": "#1E3A3A",
        "accent_hover": "#112626",
        "lime": "#DDF29C",
        "lime_hover": "#CFE87F",
        "mint": "#4F8A8B",
        "border": "#D5DEE8",
        "btn_primary_bg": "#1E3A3A",
        "btn_primary_fg": "#FFFFFF",
    },
    "🚨 Awareness & Signs (Warm Sand & Pine)": {
        "image": "seeing_the_signs.jpg",
        "outer_bg": "#F9EFEA",
        "card_bg": "#FFFFFF",
        "sidebar_bg": "#FCF7F4",
        "heading": "#4A181D",
        "text": "#23191A",
        "muted": "#614245",
        "accent": "#8E242B",
        "accent_hover": "#6E1A20",
        "lime": "#FDE68A",
        "lime_hover": "#FCD34D",
        "mint": "#D97706",
        "border": "#E9D4CE",
        "btn_primary_bg": "#8E242B",
        "btn_primary_fg": "#FFFFFF",
    },
}


def _img_to_base64(path: Path) -> str:
    if not path.is_file():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def apply_adaptive_theme(theme_name: str):
    """Apply high-contrast light canvas styling so every widget, input, and label stays crisp."""
    cfg = THEMES.get(theme_name, THEMES["🍋 Fresh Botanical Studio (Crisp White & Lime)"])
    b64 = _img_to_base64(ASSETS_DIR / cfg["image"]) if cfg["image"] else ""

    if b64:
        ov = cfg.get("overlay", "rgba(255,255,255,0.90)")
        bg_css = (
            f'background-image: linear-gradient({ov}, {ov}), '
            f'url("data:image/jpeg;base64,{b64}"); '
            "background-size: cover; background-position: center; background-attachment: fixed;"
        )
    else:
        bg_css = f'background-color: {cfg["outer_bg"]};'

    css = f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, .stApp {{
    {bg_css}
    color: {cfg["text"]} !important;
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
}}
header[data-testid="stHeader"] {{
    background: transparent !important;
}}
section[data-testid="stSidebar"] {{
    background-color: {cfg["sidebar_bg"]} !important;
    border-right: 1px solid {cfg["border"]} !important;
}}
section[data-testid="stSidebar"] * {{
    color: {cfg["text"]} !important;
}}
.block-container {{
    background: {cfg["card_bg"]} !important;
    border-radius: 22px !important;
    padding: 1.5rem 2.4rem 2.8rem 2.4rem !important;
    margin-top: 0.75rem !important;
    margin-bottom: 2rem !important;
    box-shadow: 0 14px 40px rgba(19, 68, 60, 0.08) !important;
    border: 1.5px solid {cfg["border"]} !important;
    max-width: 1220px !important;
}}
h1, h2, h3, h4 {{
    color: {cfg["heading"]} !important;
    letter-spacing: -0.02em;
}}
h1 {{ font-size: 2.2rem !important; font-weight: 800 !important; }}
h2 {{ font-size: 1.55rem !important; font-weight: 800 !important; }}
h3 {{ font-size: 1.24rem !important; font-weight: 700 !important; }}
h4 {{ font-size: 1.08rem !important; font-weight: 700 !important; }}
p, li, label, span, div[data-testid="stMarkdownContainer"] p,
div[data-testid="stMarkdownContainer"] li,
div[data-testid="stWidgetLabel"] p,
.stRadio label p, .stCheckbox label p {{
    color: {cfg["text"]} !important;
    font-size: 15.5px !important;
    line-height: 1.58 !important;
}}
div[data-testid="stCaptionContainer"] p {{
    color: {cfg["muted"]} !important;
    font-size: 14px !important;
}}
/* Force light backgrounds and crisp dark text on ALL inputs, selectboxes, expanders, and popovers */
input, textarea,
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div {{
    background-color: #FFFFFF !important;
    color: {cfg["text"]} !important;
    border: 1.5px solid {cfg["border"]} !important;
    border-radius: 10px !important;
}}
input::placeholder, textarea::placeholder {{
    color: {cfg["muted"]} !important;
    opacity: 0.85 !important;
}}
div[data-baseweb="select"] span,
div[data-baseweb="select"] svg,
div[data-baseweb="popover"],
ul[role="listbox"],
ul[role="listbox"] li {{
    background-color: #FFFFFF !important;
    color: {cfg["text"]} !important;
    fill: {cfg["text"]} !important;
}}
ul[role="listbox"] li:hover {{
    background-color: {cfg["lime"]} !important;
    color: {cfg["heading"]} !important;
}}
/* Expanders */
details, div[data-testid="stExpander"] {{
    background-color: #FAFDF6 !important;
    border: 1.5px solid {cfg["border"]} !important;
    border-radius: 14px !important;
    margin-bottom: 0.55rem !important;
}}
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary p,
div[data-testid="stExpander"] summary svg {{
    color: {cfg["heading"]} !important;
    fill: {cfg["heading"]} !important;
    font-weight: 700 !important;
}}
/* Alerts (st.info / st.warning / st.success / st.error) readable high contrast */
div[data-testid="stAlert"] {{
    border-radius: 12px !important;
    border: 1px solid {cfg["border"]} !important;
}}
div[data-testid="stAlert"] p,
div[data-testid="stAlert"] li,
div[data-testid="stAlert"] strong {{
    color: #13201E !important;
}}
/* Metrics */
div[data-testid="stMetric"] {{
    background: #F9FCF2 !important;
    border: 1.5px solid {cfg["border"]} !important;
    border-radius: 14px !important;
    padding: 0.85rem 1rem !important;
}}
div[data-testid="stMetricValue"] {{
    color: {cfg["heading"]} !important;
    font-size: 1.75rem !important;
    font-weight: 800 !important;
}}
div[data-testid="stMetricLabel"] p {{
    color: {cfg["muted"]} !important;
    font-size: 13.5px !important;
    font-weight: 700 !important;
}}
/* Tabs matching clean top pill navbar */
div[data-baseweb="tab-list"] {{
    gap: 8px !important;
    border-bottom: 2px solid {cfg["border"]} !important;
    padding-bottom: 4px !important;
}}
button[data-baseweb="tab"] {{
    background: transparent !important;
    border-radius: 10px !important;
    padding: 0.5rem 1rem !important;
}}
button[data-baseweb="tab"] p {{
    font-size: 15px !important;
    font-weight: 700 !important;
    color: {cfg["muted"]} !important;
}}
button[data-baseweb="tab"][aria-selected="true"] {{
    background-color: {cfg["lime"]} !important;
}}
button[data-baseweb="tab"][aria-selected="true"] p {{
    color: #13201E !important;
}}
/* Primary CTA buttons: lime accent with bold dark text; Secondary buttons: white with pine border & dark text */
.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"],
.stDownloadButton > button {{
    background-color: {cfg["btn_primary_bg"]} !important;
    color: {cfg["btn_primary_fg"]} !important;
    border-radius: 10px !important;
    font-size: 15.5px !important;
    font-weight: 700 !important;
    padding: 0.58rem 1.35rem !important;
    border: 1.5px solid {cfg["accent"]} !important;
}}
.stButton > button[kind="primary"] *,
button[data-testid="stBaseButton-primary"] *,
.stDownloadButton > button * {{
    color: {cfg["btn_primary_fg"]} !important;
}}
.stButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
.stDownloadButton > button:hover {{
    background-color: {cfg["lime_hover"]} !important;
}}
.stButton > button[kind="secondary"],
button[data-testid="stBaseButton-secondary"],
div[data-testid="stFormSubmitButton"] > button {{
    background-color: #FFFFFF !important;
    color: {cfg["accent"]} !important;
    border: 1.5px solid {cfg["accent"]} !important;
    border-radius: 10px !important;
    font-size: 14.5px !important;
    font-weight: 700 !important;
    padding: 0.5rem 1.1rem !important;
}}
.stButton > button[kind="secondary"] *,
button[data-testid="stBaseButton-secondary"] *,
div[data-testid="stFormSubmitButton"] > button * {{
    color: {cfg["accent"]} !important;
}}
.stButton > button[kind="secondary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover,
div[data-testid="stFormSubmitButton"] > button:hover {{
    background-color: {cfg["lime"]} !important;
    color: #13201E !important;
}}
/* DataFrames & Tables */
div[data-testid="stDataFrame"] {{
    background: #FFFFFF !important;
    border: 1.5px solid {cfg["border"]} !important;
    border-radius: 12px !important;
}}
/* Announcement Strip + Hero Template Components */
.mt-announce {{
    background: {cfg["accent"]};
    color: #FFFFFF !important;
    padding: 0.58rem 1.2rem;
    border-radius: 10px;
    text-align: center;
    font-size: 13.5px;
    font-weight: 600;
    letter-spacing: 0.01em;
    margin-bottom: 1.15rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}}
.mt-announce span {{ color: #FFFFFF !important; }}
.mt-nav {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 1rem;
    margin-bottom: 1.2rem;
    border-bottom: 1px solid {cfg["border"]};
}}
.mt-brand {{
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 800;
    font-size: 20px;
    color: {cfg["heading"]} !important;
}}
.mt-logo-dot {{
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: {cfg["lime"]};
    border: 2.5px solid {cfg["accent"]};
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 900;
    color: {cfg["accent"]} !important;
    font-size: 16px;
}}
.mt-nav-links {{
    display: flex;
    gap: 18px;
    align-items: center;
    flex-wrap: wrap;
}}
.mt-nav-pill {{
    background: #F4F9E8;
    color: {cfg["heading"]} !important;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 600;
    border: 1px solid {cfg["border"]};
}}
.mt-eyebrow {{
    color: {cfg["accent"]} !important;
    font-size: 12px !important;
    font-weight: 800 !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    margin-bottom: 0.4rem;
}}
.mt-hero-title {{
    color: {cfg["heading"]} !important;
    font-size: 2.85rem !important;
    font-weight: 800 !important;
    line-height: 1.08 !important;
    letter-spacing: -0.03em !important;
    margin: 0 0 0.85rem 0 !important;
}}
.mt-hero-sub {{
    color: {cfg["muted"]} !important;
    font-size: 16px !important;
    line-height: 1.55 !important;
    margin-bottom: 1.25rem !important;
}}
.mt-cta-row {{
    display: flex;
    align-items: center;
    gap: 14px;
    flex-wrap: wrap;
    margin-bottom: 1.1rem;
}}
.mt-lime-badge {{
    background: {cfg["lime"]};
    color: #13201E !important;
    padding: 0.65rem 1.25rem;
    border-radius: 8px;
    font-weight: 800;
    font-size: 14.5px;
    border: 1.5px solid {cfg["accent"]};
    display: inline-block;
}}
.mt-link-hint {{
    color: {cfg["heading"]} !important;
    font-size: 14px;
    font-weight: 700;
}}
.mt-rating {{
    color: {cfg["text"]} !important;
    font-size: 13.5px;
    font-weight: 600;
    display: flex;
    align-items: center;
    gap: 8px;
}}
.mt-star-box {{
    background: {cfg["lime"]};
    color: {cfg["accent"]} !important;
    padding: 2px 7px;
    border-radius: 5px;
    font-weight: 900;
}}
.mt-hero-visual {{
    padding: 8px 0 12px 8px;
}}
.mt-lime-frame {{
    background: {cfg["lime"]};
    border-radius: 18px;
    padding: 14px;
    box-shadow: 0 12px 26px rgba(19, 68, 60, 0.10);
}}
.mt-lime-frame img {{
    width: 100%;
    max-height: 295px;
    object-fit: cover;
    border-radius: 12px;
    display: block;
}}
.mindtwin-hero {{
    background: linear-gradient(135deg, {cfg["accent"]}, #1E5B50);
    color: #FFFFFF !important;
    padding: 1.2rem 1.5rem;
    border-radius: 16px;
    margin-bottom: 1rem;
    border: 2px solid {cfg["lime"]};
}}
.mindtwin-hero h2, .mindtwin-hero p {{
    color: #FFFFFF !important;
    margin: 0.2rem 0 !important;
}}
.mindtwin-calm-card {{
    background: #FAFDF6;
    border-left: 6px solid {cfg["accent"]};
    padding: 1rem 1.25rem;
    border-radius: 12px;
    margin: 0.8rem 0;
    color: {cfg["text"]} !important;
}}
</style>"""
    st.markdown(css, unsafe_allow_html=True)
    return cfg


def render_lemon_hero(theme_name: str, latest_result=None, active_sensors=None):
    """Render the template-inspired evergreen top announcement strip and clean split hero."""
    cfg = THEMES.get(theme_name, THEMES["🍋 Fresh Botanical Studio (Crisp White & Lime)"])
    hope_b64 = _img_to_base64(ASSETS_DIR / "there_is_hope.jpg")

    announce_html = (
        '<div class="mt-announce">'
        '<span>✦ &nbsp; ✿ &nbsp; ◌</span>'
        '<span>Private, Non-Diagnostic Mental Wellness Space — Guided Check-In, Tailored Relief &amp; Recovery Tracking</span>'
        '<span>◌ &nbsp; ✿ &nbsp; ✦</span>'
        '</div>'
        '<div class="mt-nav">'
        '<div class="mt-brand"><span class="mt-logo-dot">M</span> MindTwin-MD</div>'
        '<div class="mt-nav-links">'
        '<span class="mt-nav-pill">Guided Check-In</span>'
        '<span class="mt-nav-pill">Sleep &amp; Habits</span>'
        '<span class="mt-nav-pill">Calm Breathing</span>'
        '<span class="mt-nav-pill">2-Week Tracker</span>'
        '</div>'
        '</div>'
    )
    st.markdown(announce_html, unsafe_allow_html=True)

    col_left, col_right = st.columns([1.22, 1.0], gap="large")
    with col_left:
        left_html = (
            '<div class="mt-eyebrow">MEET MINDTWIN-MD</div>'
            '<div class="mt-hero-title">Screen gently.<br>Track recovery<br>clearly.</div>'
            '<p class="mt-hero-sub">Check in with your mood, thoughts, sleep, and daily habits in a calm, '
            'private space—and get tailored coping exercises built around how you feel today.</p>'
            '<div class="mt-cta-row">'
            '<span class="mt-lime-badge">Start 25-Q Wellness Check ↓</span>'
            '<span class="mt-link-hint">↗ &nbsp; Confidential self-reflection companion</span>'
            '</div>'
            '<div class="mt-rating">'
            '<span class="mt-star-box">★</span>'
            '<span><b>Personalized Self-Care</b> &nbsp;•&nbsp; Guided Breathing Timers &nbsp;•&nbsp; 14-Day Progress Check-Ins</span>'
            '</div>'
        )
        st.markdown(left_html, unsafe_allow_html=True)

    with col_right:
        img_tag = (
            f'<img src="data:image/jpeg;base64,{hope_b64}" alt="MindTwin-MD serene visual">'
            if hope_b64
            else '<div style="height:240px;"></div>'
        )
        right_html = (
            '<div class="mt-hero-visual">'
            f'<div class="mt-lime-frame">{img_tag}</div>'
            '</div>'
        )
        st.markdown(right_html, unsafe_allow_html=True)
