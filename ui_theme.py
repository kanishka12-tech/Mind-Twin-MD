"""Adaptive background image theming and relaxing typography styles for MindTwin-MD."""

import base64
from pathlib import Path
import streamlit as st

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

THEMES = {
    "🌿 Serene Hope (Teal & Floral)": {
        "image": "there_is_hope.jpg",
        "overlay": "rgba(228, 244, 246, 0.80)",
        "card_bg": "rgba(248, 253, 253, 0.90)",
        "sidebar_bg": "rgba(235, 247, 248, 0.94)",
        "heading": "#0A3A44",
        "text": "#102A33",
        "muted": "#2C5863",
        "accent": "#1B7580",
        "accent_hover": "#145A63",
        "border": "rgba(27, 117, 128, 0.28)",
    },
    "🚨 Awareness & Signs (Warm Slate)": {
        "image": "seeing_the_signs.jpg",
        "overlay": "rgba(252, 244, 243, 0.84)",
        "card_bg": "rgba(255, 251, 250, 0.92)",
        "sidebar_bg": "rgba(250, 242, 242, 0.95)",
        "heading": "#68181D",
        "text": "#1F1A1B",
        "muted": "#5C3A3D",
        "accent": "#A6262C",
        "accent_hover": "#841C21",
        "border": "rgba(166, 38, 44, 0.25)",
    },
    "🧠 Mindscape Cloud (Crisp Indigo)": {
        "image": "disorder_wordcloud.jpg",
        "overlay": "rgba(241, 245, 249, 0.86)",
        "card_bg": "rgba(255, 255, 255, 0.93)",
        "sidebar_bg": "rgba(244, 247, 251, 0.95)",
        "heading": "#1E293B",
        "text": "#0F172A",
        "muted": "#475569",
        "accent": "#334155",
        "accent_hover": "#1E293B",
        "border": "rgba(51, 65, 85, 0.22)",
    },
}


def _img_to_base64(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def apply_adaptive_theme(theme_name: str):
    """Inject calming background image, adaptive high-contrast colors, and larger typography."""
    cfg = THEMES.get(theme_name, THEMES["🌿 Serene Hope (Teal & Floral)"])
    b64 = _img_to_base64(ASSETS_DIR / cfg["image"])

    bg_css = (
        f'background-image: linear-gradient({cfg["overlay"]}, {cfg["overlay"]}), url("data:image/jpeg;base64,{b64}");'
        "background-size: cover; background-position: center; background-attachment: fixed;"
        if b64
        else f'background-color: {cfg["overlay"]};'
    )

    st.markdown(
        f"""
        <style>
        .stApp {{
            {bg_css}
            color: {cfg["text"]};
            font-size: 18px;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {cfg["sidebar_bg"]} !important;
            border-right: 1px solid {cfg["border"]};
        }}
        section[data-testid="stSidebar"] * {{
            color: {cfg["text"]} !important;
            font-size: 16px !important;
        }}
        .block-container {{
            background: {cfg["card_bg"]};
            border-radius: 20px;
            padding: 2rem 2.4rem 3rem 2.4rem !important;
            margin-top: 1.2rem;
            margin-bottom: 2rem;
            box-shadow: 0 10px 32px rgba(15, 35, 42, 0.12);
            border: 1px solid {cfg["border"]};
        }}
        h1 {{
            color: {cfg["heading"]} !important;
            font-size: 2.35rem !important;
            font-weight: 800 !important;
            letter-spacing: -0.02em;
        }}
        h2 {{
            color: {cfg["heading"]} !important;
            font-size: 1.65rem !important;
            font-weight: 700 !important;
        }}
        h3 {{
            color: {cfg["heading"]} !important;
            font-size: 1.32rem !important;
            font-weight: 700 !important;
        }}
        p, li, div[data-testid="stMarkdownContainer"] p,
        div[data-testid="stWidgetLabel"] p,
        .stRadio label span,
        .stCheckbox label span {{
            color: {cfg["text"]} !important;
            font-size: 17px !important;
            line-height: 1.6 !important;
        }}
        div[data-testid="stCaptionContainer"] p {{
            color: {cfg["muted"]} !important;
            font-size: 15px !important;
        }}
        div[data-testid="stMetricValue"] {{
            color: {cfg["heading"]} !important;
            font-size: 1.9rem !important;
            font-weight: 700 !important;
        }}
        div[data-testid="stMetricLabel"] p {{
            font-size: 15.5px !important;
            font-weight: 600 !important;
            color: {cfg["muted"]} !important;
        }}
        button[data-baseweb="tab"] p {{
            font-size: 16.5px !important;
            font-weight: 700 !important;
            color: {cfg["heading"]} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            background-color: {cfg["border"]} !important;
            border-radius: 10px 10px 0 0 !important;
        }}
        .stButton > button[kind="primary"], .stDownloadButton > button {{
            background-color: {cfg["accent"]} !important;
            color: #FFFFFF !important;
            border-radius: 12px !important;
            font-size: 17px !important;
            font-weight: 600 !important;
            padding: 0.6rem 1.3rem !important;
            border: none !important;
        }}
        .stButton > button[kind="primary"]:hover, .stDownloadButton > button:hover {{
            background-color: {cfg["accent_hover"]} !important;
        }}
        .stButton > button p, .stDownloadButton > button p {{
            color: #FFFFFF !important;
        }}
        .mindtwin-hero {{
            background: linear-gradient(135deg, {cfg["accent"]}, {cfg["heading"]});
            color: #FFFFFF !important;
            padding: 1.25rem 1.5rem;
            border-radius: 16px;
            margin-bottom: 1rem;
        }}
        .mindtwin-hero h2, .mindtwin-hero p {{
            color: #FFFFFF !important;
            margin: 0.2rem 0 !important;
        }}
        .mindtwin-calm-card {{
            background: rgba(255, 255, 255, 0.78);
            border-left: 6px solid {cfg["accent"]};
            padding: 1rem 1.25rem;
            border-radius: 12px;
            margin: 0.8rem 0;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
