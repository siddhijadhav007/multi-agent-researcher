from datetime import datetime
import html
import os
import re
import textwrap
from typing import Optional

from dotenv import load_dotenv
import streamlit as st

from pipeline import revise_research_report, run_research_pipeline

load_dotenv()

SAMPLE_TOPICS = [
    "Impact of Agentic AI Workflows on Software Engineering in 2026",
    "Solid-State Battery Commercialization and EV Adoption Trends",
    "Retrieval-Augmented Generation vs Long-Context LLMs in Enterprise",
]

PIPELINE_STAGES = [
    ("01", "Web Search", "Discover authoritative sources"),
    ("02", "URL Scraper", "Extract clean full-page context"),
    ("03", "Report Writer", "Synthesize structured insights"),
    ("04", "Critic Review", "Score accuracy and completeness"),
]

THEME_PALETTES = {
    "light": {
        "name": "Light",
        "bg_canvas": "#F4EBDD",
        "bg_sidebar": "#EDE1CE",
        "bg_header": "rgba(244, 235, 221, 0.88)",
        "bg_card": "#FBF7F0",
        "bg_card_elevated": "#FFFFFF",
        "bg_subtle": "#EFE4D3",
        "bg_hover": "rgba(33, 74, 58, 0.06)",
        "bg_active": "rgba(255, 128, 101, 0.16)",
        "border_subtle": "rgba(33, 74, 58, 0.14)",
        "border_strong": "rgba(33, 74, 58, 0.28)",
        "text_primary": "#214A3A",
        "text_body": "#244236",
        "text_secondary": "#547063",
        "accent_primary": "#FF8065",
        "accent_primary_hover": "#F16E52",
        "accent_primary_text": "#163327",
        "accent_secondary": "#214A3A",
        "accent_secondary_text": "#F4EBDD",
        "accent_soft": "rgba(255, 128, 101, 0.15)",
        "badge_bg": "rgba(33, 74, 58, 0.09)",
        "badge_text": "#214A3A",
        "shadow_sm": "0 2px 10px rgba(33, 74, 58, 0.05)",
        "shadow_md": "0 10px 28px rgba(33, 74, 58, 0.08)",
        "shadow_focus": "0 0 0 3px rgba(255, 128, 101, 0.30)",
        "code_bg": "#EFE5D6",
        "table_header_bg": "#E9DCC8",
        "table_stripe_bg": "rgba(33, 74, 58, 0.03)",
        "success_bg": "rgba(33, 74, 58, 0.10)",
        "success_border": "rgba(33, 74, 58, 0.30)",
        "warning_bg": "rgba(255, 128, 101, 0.14)",
        "warning_border": "rgba(255, 128, 101, 0.45)",
        "error_bg": "rgba(196, 61, 46, 0.10)",
        "error_border": "rgba(196, 61, 46, 0.35)",
        "info_bg": "rgba(33, 74, 58, 0.07)",
        "info_border": "rgba(33, 74, 58, 0.24)",
        "status_ok": "#214A3A",
        "status_err": "#C43D2E",
        "color_scheme": "light",
    },
    "dark": {
        "name": "Dark",
        "bg_canvas": "#1D1B22",
        "bg_sidebar": "#221F28",
        "bg_header": "rgba(29, 27, 34, 0.88)",
        "bg_card": "#26232B",
        "bg_card_elevated": "#2E2A35",
        "bg_subtle": "#312C39",
        "bg_hover": "rgba(117, 96, 128, 0.24)",
        "bg_active": "rgba(255, 185, 31, 0.16)",
        "border_subtle": "rgba(117, 96, 128, 0.34)",
        "border_strong": "rgba(117, 96, 128, 0.58)",
        "text_primary": "#F5F2F8",
        "text_body": "#E3DDE9",
        "text_secondary": "#B4AAC0",
        "accent_primary": "#FFB91F",
        "accent_primary_hover": "#FFC94D",
        "accent_primary_text": "#1D1B22",
        "accent_secondary": "#756080",
        "accent_secondary_text": "#F5F2F8",
        "accent_soft": "rgba(255, 185, 31, 0.15)",
        "badge_bg": "rgba(117, 96, 128, 0.28)",
        "badge_text": "#F5F2F8",
        "shadow_sm": "0 2px 12px rgba(0, 0, 0, 0.30)",
        "shadow_md": "0 12px 32px rgba(0, 0, 0, 0.44)",
        "shadow_focus": "0 0 0 3px rgba(255, 185, 31, 0.28)",
        "code_bg": "#19171E",
        "table_header_bg": "#312C39",
        "table_stripe_bg": "rgba(117, 96, 128, 0.10)",
        "success_bg": "rgba(62, 168, 122, 0.14)",
        "success_border": "rgba(62, 168, 122, 0.36)",
        "warning_bg": "rgba(255, 185, 31, 0.12)",
        "warning_border": "rgba(255, 185, 31, 0.40)",
        "error_bg": "rgba(240, 92, 92, 0.14)",
        "error_border": "rgba(240, 92, 92, 0.38)",
        "info_bg": "rgba(117, 96, 128, 0.22)",
        "info_border": "rgba(117, 96, 128, 0.48)",
        "status_ok": "#FFB91F",
        "status_err": "#F06B6B",
        "color_scheme": "dark",
    },
}


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return slug[:60] or "research-report"


def _parse_critic_summary(feedback: str) -> tuple[Optional[str], Optional[str]]:
    """Extract numeric quality score and verdict from critic markdown."""
    score_match = re.search(
        r"Quality Score[^\d\n]*(\d{1,3}(?:\s*/\s*100)?)",
        feedback,
        flags=re.IGNORECASE,
    )
    score = score_match.group(1).replace(" ", "") if score_match else None
    if score and "/" not in score:
        score = f"{score}/100"

    verdict_match = re.search(
        r"\b(APPROVED|NEEDS_REVISION)\b",
        feedback,
        flags=re.IGNORECASE,
    )
    verdict = verdict_match.group(1).upper() if verdict_match else None
    return score, verdict


def _check_api_keys() -> dict[str, bool]:
    return {
        "Gemini API": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
        "Tavily API": bool(os.getenv("TAVILY_API_KEY")),
    }


def _init_state() -> None:
    if "history" not in st.session_state:
        st.session_state.history = []
    if "selected_index" not in st.session_state:
        st.session_state.selected_index = None
    if "topic_input" not in st.session_state:
        st.session_state.topic_input = ""
    if "theme" not in st.session_state or st.session_state.theme not in THEME_PALETTES:
        st.session_state.theme = "light"


def _set_sample_topic(sample: str) -> None:
    st.session_state.topic_input = sample


def _toggle_theme() -> None:
    st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"


def _set_theme(mode: str) -> None:
    if mode in THEME_PALETTES:
        st.session_state.theme = mode


def _select_history(index: int) -> None:
    if 0 <= index < len(st.session_state.history):
        st.session_state.selected_index = index


def _start_new_research() -> None:
    st.session_state.selected_index = None
    st.session_state.topic_input = ""


def _build_theme_css(theme_name: str) -> str:
    t = THEME_PALETTES[theme_name]
    return f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

            :root {{
                color-scheme: {t['color_scheme']};
                --font-heading: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                --font-body: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;

                --bg-canvas: {t['bg_canvas']};
                --bg-sidebar: {t['bg_sidebar']};
                --bg-header: {t['bg_header']};
                --bg-card: {t['bg_card']};
                --bg-card-elevated: {t['bg_card_elevated']};
                --bg-subtle: {t['bg_subtle']};
                --bg-hover: {t['bg_hover']};
                --bg-active: {t['bg_active']};

                --border-subtle: {t['border_subtle']};
                --border-strong: {t['border_strong']};

                --text-primary: {t['text_primary']};
                --text-body: {t['text_body']};
                --text-secondary: {t['text_secondary']};

                --accent-primary: {t['accent_primary']};
                --accent-primary-hover: {t['accent_primary_hover']};
                --accent-primary-text: {t['accent_primary_text']};
                --accent-secondary: {t['accent_secondary']};
                --accent-secondary-text: {t['accent_secondary_text']};
                --accent-soft: {t['accent_soft']};

                --badge-bg: {t['badge_bg']};
                --badge-text: {t['badge_text']};

                --shadow-sm: {t['shadow_sm']};
                --shadow-md: {t['shadow_md']};
                --shadow-focus: {t['shadow_focus']};

                --code-bg: {t['code_bg']};
                --table-header-bg: {t['table_header_bg']};
                --table-stripe-bg: {t['table_stripe_bg']};

                --success-bg: {t['success_bg']};
                --success-border: {t['success_border']};
                --warning-bg: {t['warning_bg']};
                --warning-border: {t['warning_border']};
                --error-bg: {t['error_bg']};
                --error-border: {t['error_border']};
                --info-bg: {t['info_bg']};
                --info-border: {t['info_border']};
                --status-ok: {t['status_ok']};
                --status-err: {t['status_err']};

                --radius-sm: 10px;
                --radius-md: 14px;
                --radius-lg: 18px;
                --transition-fast: 160ms cubic-bezier(0.4, 0, 0.2, 1);
            }}

            /* ===== Base App Shell & Typography ===== */
            html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {{
                background-color: var(--bg-canvas) !important;
                color: var(--text-body) !important;
                font-family: var(--font-body);
                -webkit-font-smoothing: antialiased;
                -moz-osx-font-smoothing: grayscale;
            }}

            [data-testid="stMain"] {{
                background-color: var(--bg-canvas) !important;
            }}

            [data-testid="stMainBlockContainer"],
            section.main .block-container {{
                max-width: 1180px !important;
                padding-top: 4.5rem !important;
                padding-bottom: 3.5rem !important;
                padding-left: clamp(1rem, 3vw, 2.5rem) !important;
                padding-right: clamp(1rem, 3vw, 2.5rem) !important;
            }}

            h1, h2, h3, h4,
            [data-testid="stHeading"] h1,
            [data-testid="stHeading"] h2,
            [data-testid="stHeading"] h3,
            [data-testid="stMetricValue"] {{
                font-family: var(--font-heading) !important;
                color: var(--text-primary) !important;
                letter-spacing: -0.025em;
            }}

            p, li, label, span, td, th, input, textarea {{
                font-family: var(--font-body);
            }}

            /* Preserve Streamlit Material Symbols icon font */
            [translate="no"],
            [data-testid="stIconMaterial"],
            .material-symbols-rounded {{
                font-family: "Material Symbols Rounded" !important;
            }}

            a {{
                color: var(--accent-primary);
                text-decoration-thickness: 1.5px;
                text-underline-offset: 3px;
            }}

            hr, [data-testid="stDivider"] hr {{
                border-color: var(--border-subtle) !important;
            }}

            /* ===== Top Header & Clean Three-Dot Menu ===== */
            [data-testid="stHeader"] {{
                background-color: var(--bg-header) !important;
                backdrop-filter: blur(12px);
                -webkit-backdrop-filter: blur(12px);
                border-bottom: 1px solid var(--border-subtle) !important;
            }}

            [data-testid="stHeader"] button,
            [data-testid="stHeader"] button *,
            [data-testid="stMainMenuButton"],
            [data-testid="stMainMenuButton"] *,
            [data-testid="stExpandSidebarButton"],
            [data-testid="stExpandSidebarButton"] * {{
                color: var(--text-primary) !important;
                fill: currentColor !important;
                border-radius: var(--radius-sm) !important;
                transition: background-color var(--transition-fast);
            }}

            [data-testid="stHeader"] button:hover,
            [data-testid="stMainMenuButton"]:hover,
            [data-testid="stExpandSidebarButton"]:hover {{
                background-color: var(--bg-hover) !important;
            }}

            [data-testid="stAppDeployButton"],
            .stAppDeployButton {{
                display: none !important;
            }}

            /* Compact Three-Dot Menu (Theme options only) */
            [data-testid="stMainMenuPopover"] {{
                background-color: var(--bg-card) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: var(--radius-md) !important;
                box-shadow: var(--shadow-md) !important;
                color: var(--text-primary) !important;
            }}

            [data-testid="stMainMenuPopover"] [data-testid="stMainMenuItem-rerun"],
            [data-testid="stMainMenuPopover"] [data-testid="stMainMenuItem-autoRerun"],
            [data-testid="stMainMenuPopover"] [data-testid="stMainMenuItem-clearCache"],
            [data-testid="stMainMenuPopover"] [data-testid="stMainMenuItem-print"],
            [data-testid="stMainMenuPopover"] [data-testid="stMainMenuItem-recordScreencast"],
            [data-testid="stMainMenuPopover"] [data-testid="stMainMenuDivider"],
            [data-testid="stMainMenuPopover"] [data-testid="stMainMenuList"] > :not([data-testid="stThemeSwitcher"]),
            [data-testid="stMainMenuPopover"] [data-testid="stMainMenuList"] ~ div {{
                display: none !important;
            }}

            [data-testid="stMainMenuPopover"] > div {{
                padding: 0.375rem !important;
                min-width: auto !important;
            }}

            [data-testid="stMainMenuPopover"] [data-testid="stThemeSwitcher"] {{
                gap: 0.25rem !important;
            }}

            [data-testid="stMainMenuPopover"] [data-testid="stThemeSwitcher"] button {{
                min-width: 3.75rem;
                padding: 0.375rem 0.625rem !important;
                color: var(--text-primary) !important;
                border-radius: 8px !important;
            }}

            [data-testid="stMainMenuPopover"] [data-testid="stThemeSwitcher"] button[aria-checked="true"] {{
                background-color: var(--bg-active) !important;
            }}

            /* ===== Sidebar ===== */
            [data-testid="stSidebar"] {{
                background-color: var(--bg-sidebar) !important;
                border-right: 1px solid var(--border-subtle) !important;
            }}

            [data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
                padding: 1rem 0.95rem 1.5rem !important;
            }}

            [data-testid="stSidebarCollapseButton"] button,
            [data-testid="stSidebarCollapseButton"] button * {{
                color: var(--text-primary) !important;
                fill: currentColor !important;
                border-radius: var(--radius-sm) !important;
            }}

            [data-testid="stSidebarCollapseButton"] button:hover {{
                background-color: var(--bg-hover) !important;
            }}

            .sidebar-brand {{
                display: flex;
                align-items: center;
                gap: 0.7rem;
                padding: 0.25rem 0.15rem 0.85rem;
                border-bottom: 1px solid var(--border-subtle);
                margin-bottom: 0.9rem;
            }}

            .sidebar-brand-mark {{
                width: 36px;
                height: 36px;
                border-radius: 10px;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                background: var(--accent-primary);
                color: var(--accent-primary-text);
                font-family: var(--font-heading);
                font-weight: 800;
                font-size: 0.95rem;
                letter-spacing: -0.02em;
                box-shadow: var(--shadow-sm);
                flex-shrink: 0;
            }}

            .sidebar-brand-title {{
                font-family: var(--font-heading);
                font-weight: 700;
                font-size: 0.98rem;
                color: var(--text-primary);
                line-height: 1.2;
            }}

            .sidebar-brand-sub {{
                font-size: 0.75rem;
                color: var(--text-secondary);
                margin-top: 0.1rem;
            }}

            .sidebar-section-label {{
                font-family: var(--font-heading);
                font-size: 0.7rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: var(--text-secondary);
                margin: 1rem 0 0.45rem;
            }}

            .sidebar-card {{
                background: var(--bg-card);
                border: 1px solid var(--border-subtle);
                border-radius: var(--radius-md);
                padding: 0.75rem 0.85rem;
                box-shadow: var(--shadow-sm);
            }}

            .api-row {{
                display: flex;
                align-items: center;
                justify-content: space-between;
                padding: 0.3rem 0;
                font-size: 0.82rem;
                color: var(--text-body);
            }}

            .api-status-pill {{
                display: inline-flex;
                align-items: center;
                gap: 0.35rem;
                font-size: 0.75rem;
                font-weight: 600;
                color: var(--text-primary);
            }}

            .api-dot {{
                width: 7px;
                height: 7px;
                border-radius: 999px;
                display: inline-block;
            }}

            .pipeline-step {{
                display: flex;
                align-items: flex-start;
                gap: 0.55rem;
                padding: 0.35rem 0;
            }}

            .pipeline-num {{
                font-family: var(--font-heading);
                font-size: 0.68rem;
                font-weight: 700;
                color: var(--accent-primary-text);
                background: var(--accent-primary);
                border-radius: 6px;
                padding: 0.12rem 0.36rem;
                line-height: 1.2;
                margin-top: 0.1rem;
                flex-shrink: 0;
            }}

            .pipeline-title {{
                font-size: 0.81rem;
                font-weight: 600;
                color: var(--text-primary);
                line-height: 1.25;
            }}

            .pipeline-desc {{
                font-size: 0.73rem;
                color: var(--text-secondary);
                line-height: 1.3;
            }}

            /* ===== Custom Top SaaS Navbar ===== */
            .st-key-saas_navbar {{
                background: var(--bg-card);
                border: 1px solid var(--border-subtle);
                border-radius: var(--radius-md);
                padding: 0.55rem 0.9rem;
                margin-bottom: 1.25rem;
                box-shadow: var(--shadow-sm);
            }}

            .navbar-brand-row {{
                display: flex;
                align-items: center;
                gap: 0.65rem;
                flex-wrap: wrap;
            }}

            .navbar-pill {{
                display: inline-flex;
                align-items: center;
                gap: 0.4rem;
                background: var(--badge-bg);
                color: var(--badge-text);
                border: 1px solid var(--border-subtle);
                border-radius: 999px;
                padding: 0.25rem 0.7rem;
                font-family: var(--font-heading);
                font-size: 0.73rem;
                font-weight: 700;
                letter-spacing: 0.04em;
                text-transform: uppercase;
            }}

            .navbar-dot {{
                width: 7px;
                height: 7px;
                border-radius: 999px;
                background: var(--accent-primary);
                display: inline-block;
            }}

            .navbar-meta {{
                font-size: 0.84rem;
                font-weight: 500;
                color: var(--text-secondary);
            }}

            /* Navbar Theme Toggle Button */
            .st-key-nav_theme_toggle button {{
                border-radius: 999px !important;
                background: var(--bg-subtle) !important;
                color: var(--text-primary) !important;
                border: 1px solid var(--border-subtle) !important;
                padding: 0.4rem 0.95rem !important;
                font-weight: 600 !important;
                font-size: 0.82rem !important;
                box-shadow: none !important;
                white-space: nowrap !important;
            }}

            .st-key-nav_theme_toggle button:hover {{
                background: var(--bg-active) !important;
                border-color: var(--accent-primary) !important;
                transform: translateY(-1px);
            }}

            /* ===== Hero Section ===== */
            .hero-block {{
                padding: 0.35rem 0.1rem 1rem;
            }}

            .hero-title {{
                font-family: var(--font-heading);
                font-size: clamp(1.85rem, 3.3vw, 2.65rem);
                font-weight: 800;
                line-height: 1.12;
                letter-spacing: -0.03em;
                color: var(--text-primary);
                margin: 0 0 0.55rem 0;
            }}

            .hero-subtitle {{
                font-family: var(--font-body);
                font-size: clamp(0.95rem, 1.3vw, 1.05rem);
                line-height: 1.6;
                color: var(--text-secondary);
                max-width: 66ch;
                margin: 0;
            }}

            /* ===== Forms, Inputs & TextAreas ===== */
            [data-testid="stForm"] {{
                background: var(--bg-card) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: var(--radius-lg) !important;
                padding: 1.15rem 1.25rem !important;
                box-shadow: var(--shadow-md) !important;
                transition: border-color var(--transition-fast), box-shadow var(--transition-fast);
            }}

            [data-testid="stForm"]:focus-within {{
                border-color: var(--accent-primary) !important;
            }}

            [data-testid="stTextInputRootElement"],
            [data-baseweb="input"],
            [data-baseweb="base-input"] {{
                background-color: var(--bg-card-elevated) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: var(--radius-sm) !important;
                transition: border-color var(--transition-fast), box-shadow var(--transition-fast);
            }}

            [data-testid="stTextInputRootElement"]:focus-within,
            [data-baseweb="input"]:focus-within,
            [data-baseweb="base-input"]:focus-within {{
                border-color: var(--accent-primary) !important;
                box-shadow: var(--shadow-focus) !important;
            }}

            [data-testid="stTextInputField"],
            [data-testid="stTextInput"] input,
            [data-testid="stTextArea"] textarea {{
                background-color: transparent !important;
                color: var(--text-primary) !important;
                caret-color: var(--accent-primary) !important;
                font-size: 0.95rem !important;
            }}

            [data-testid="stTextInput"] input::placeholder,
            [data-testid="stTextArea"] textarea::placeholder {{
                color: var(--text-secondary) !important;
                opacity: 0.78 !important;
            }}

            [data-testid="stTextAreaRootElement"] {{
                background-color: var(--bg-card-elevated) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: var(--radius-md) !important;
            }}

            /* ===== Selectboxes & Dropdown Popovers ===== */
            [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
                background-color: var(--bg-card-elevated) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: var(--radius-sm) !important;
                color: var(--text-primary) !important;
                min-height: 2.65rem;
                transition: border-color var(--transition-fast), box-shadow var(--transition-fast);
            }}

            [data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {{
                border-color: var(--accent-primary) !important;
                box-shadow: var(--shadow-focus) !important;
            }}

            [data-testid="stSelectbox"] svg {{
                color: var(--text-secondary) !important;
                fill: var(--text-secondary) !important;
            }}

            [data-baseweb="popover"],
            [data-baseweb="popover"] > div,
            [data-baseweb="menu"],
            [data-testid="stSelectboxVirtualDropdown"] {{
                background-color: var(--bg-card-elevated) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: var(--radius-sm) !important;
                box-shadow: var(--shadow-md) !important;
                color: var(--text-primary) !important;
            }}

            [data-baseweb="menu"] li[role="option"],
            [data-testid="stSelectboxVirtualDropdown"] li {{
                color: var(--text-primary) !important;
                background-color: transparent !important;
                border-radius: 6px !important;
                margin: 2px 4px !important;
            }}

            [data-baseweb="menu"] li[role="option"]:hover,
            [data-baseweb="menu"] li[aria-selected="true"] {{
                background-color: var(--bg-hover) !important;
            }}

            /* ===== Buttons (Primary, Secondary, Download) ===== */
            [data-testid="stButton"] button,
            [data-testid="stDownloadButton"] button,
            [data-testid="stFormSubmitButton"] button {{
                border-radius: var(--radius-sm) !important;
                font-family: var(--font-body) !important;
                font-weight: 600 !important;
                font-size: 0.9rem !important;
                min-height: 2.65rem;
                transition: all var(--transition-fast) !important;
            }}

            /* Primary CTA Buttons */
            [data-testid="stFormSubmitButton"] button,
            [data-testid="stButton"] button[kind="primary"] {{
                background-color: var(--accent-primary) !important;
                color: var(--accent-primary-text) !important;
                border: 1px solid transparent !important;
                box-shadow: var(--shadow-sm) !important;
                white-space: nowrap !important;
            }}

            [data-testid="stFormSubmitButton"] button p,
            [data-testid="stButton"] button[kind="primary"] p,
            [data-testid="stFormSubmitButton"] button span,
            [data-testid="stButton"] button[kind="primary"] span {{
                color: var(--accent-primary-text) !important;
                font-weight: 700 !important;
                white-space: nowrap !important;
                overflow: visible !important;
                text-overflow: clip !important;
            }}

            [data-testid="stFormSubmitButton"] button:hover,
            [data-testid="stButton"] button[kind="primary"]:hover {{
                background-color: var(--accent-primary-hover) !important;
                transform: translateY(-1px);
                box-shadow: var(--shadow-md) !important;
            }}

            /* Secondary & Download Buttons */
            [data-testid="stButton"] button[kind="secondary"],
            [data-testid="stDownloadButton"] button {{
                background-color: var(--bg-card) !important;
                color: var(--text-primary) !important;
                border: 1px solid var(--border-subtle) !important;
                box-shadow: var(--shadow-sm) !important;
            }}

            [data-testid="stButton"] button[kind="secondary"]:hover,
            [data-testid="stDownloadButton"] button:hover {{
                background-color: var(--bg-card-elevated) !important;
                border-color: var(--accent-primary) !important;
                transform: translateY(-1px);
            }}

            /* Sidebar Theme Pill Buttons & Session List Buttons */
            [data-testid="stSidebar"] [data-testid="stButton"] button {{
                min-height: 2.25rem;
                font-size: 0.82rem !important;
                padding: 0.35rem 0.65rem !important;
            }}

            .st-key-sidebar_history_list button {{
                justify-content: flex-start !important;
                text-align: left !important;
            }}

            /* Sample Topic Cards */
            .section-eyebrow {{
                font-family: var(--font-heading);
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: var(--text-secondary);
                margin: 1.35rem 0 0.65rem 0.1rem;
            }}

            .st-key-sample_topics_grid [data-testid="stButton"] button {{
                background-color: var(--bg-card) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: var(--radius-md) !important;
                padding: 0.95rem 1.05rem !important;
                min-height: 4.8rem !important;
                height: auto !important;
                justify-content: flex-start !important;
                text-align: left !important;
                box-shadow: var(--shadow-sm) !important;
            }}

            .st-key-sample_topics_grid [data-testid="stButton"] button p {{
                white-space: normal !important;
                overflow-wrap: normal !important;
                word-break: normal !important;
                hyphens: none !important;
                line-height: 1.42 !important;
                font-size: 0.86rem !important;
                font-weight: 500 !important;
                color: var(--text-primary) !important;
                text-align: left !important;
            }}

            .st-key-sample_topics_grid [data-testid="stButton"] button:hover {{
                background-color: var(--bg-card-elevated) !important;
                border-color: var(--accent-primary) !important;
                transform: translateY(-2px);
                box-shadow: var(--shadow-md) !important;
            }}

            /* ===== History Bar & Result Header Cards ===== */
            .st-key-history_bar_card,
            .st-key-result_header_card {{
                background: var(--bg-card) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: var(--radius-md) !important;
                padding: 0.9rem 1.15rem !important;
                box-shadow: var(--shadow-sm) !important;
                margin-bottom: 0.75rem;
            }}

            /* ===== Metrics ===== */
            [data-testid="stMetric"] {{
                background: var(--bg-card) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: var(--radius-md) !important;
                padding: 0.95rem 1.15rem !important;
                box-shadow: var(--shadow-sm) !important;
                transition: border-color var(--transition-fast), transform var(--transition-fast);
            }}

            [data-testid="stMetric"]:hover {{
                border-color: var(--border-strong) !important;
            }}

            [data-testid="stMetricLabel"] p {{
                font-family: var(--font-heading) !important;
                font-size: 0.74rem !important;
                font-weight: 700 !important;
                letter-spacing: 0.05em !important;
                text-transform: uppercase !important;
                color: var(--text-secondary) !important;
            }}

            [data-testid="stMetricValue"] {{
                font-size: 1.45rem !important;
                font-weight: 800 !important;
                color: var(--text-primary) !important;
                margin-top: 0.2rem;
            }}

            /* ===== Tabs & Report Reading Surface ===== */
            [data-testid="stTabs"] [role="tablist"] {{
                gap: 0.35rem;
                background: var(--bg-subtle);
                padding: 0.35rem;
                border-radius: var(--radius-md);
                border: 1px solid var(--border-subtle);
                margin-bottom: 0.85rem;
                overflow-x: auto;
            }}

            [data-testid="stTabs"] button[role="tab"] {{
                border-radius: var(--radius-sm) !important;
                padding: 0.5rem 0.95rem !important;
                color: var(--text-secondary) !important;
                font-family: var(--font-body) !important;
                font-weight: 600 !important;
                font-size: 0.86rem !important;
                border: none !important;
                background: transparent !important;
                transition: all var(--transition-fast) !important;
            }}

            [data-testid="stTabs"] button[role="tab"]:hover {{
                color: var(--text-primary) !important;
                background: var(--bg-hover) !important;
            }}

            [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
                background: var(--bg-card-elevated) !important;
                color: var(--text-primary) !important;
                box-shadow: var(--shadow-sm) !important;
            }}

            [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
                background-color: var(--accent-primary) !important;
                height: 3px !important;
                border-radius: 3px !important;
            }}

            [data-testid="stTabs"] [data-baseweb="tab-border"] {{
                display: none !important;
            }}

            [data-testid="stTabPanel"] {{
                background: var(--bg-card) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: var(--radius-lg) !important;
                padding: clamp(1rem, 2.5vw, 1.75rem) !important;
                box-shadow: var(--shadow-sm) !important;
            }}

            /* ===== Markdown Content, Code Blocks & Tables ===== */
            [data-testid="stMarkdownContainer"] {{
                color: var(--text-body) !important;
                line-height: 1.68;
            }}

            [data-testid="stMarkdownContainer"] h1,
            [data-testid="stMarkdownContainer"] h2,
            [data-testid="stMarkdownContainer"] h3 {{
                margin-top: 1.25em;
                margin-bottom: 0.5em;
                color: var(--text-primary) !important;
            }}

            [data-testid="stMarkdownContainer"] blockquote {{
                border-left: 3px solid var(--accent-primary) !important;
                background: var(--accent-soft);
                padding: 0.65rem 1rem;
                border-radius: 0 var(--radius-sm) var(--radius-sm) 0;
                color: var(--text-primary) !important;
            }}

            [data-testid="stMarkdownContainer"] code {{
                background: var(--code-bg) !important;
                color: var(--text-primary) !important;
                border-radius: 6px;
                padding: 0.15em 0.4em;
                font-size: 0.87em;
            }}

            [data-testid="stMarkdownContainer"] pre {{
                background: var(--code-bg) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: var(--radius-sm) !important;
                padding: 0.9rem 1rem !important;
            }}

            [data-testid="stMarkdownContainer"] table,
            [data-testid="stTable"] table,
            [data-testid="stTableStyledTable"] {{
                width: 100% !important;
                border-collapse: separate !important;
                border-spacing: 0 !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: var(--radius-md) !important;
                overflow: hidden;
                margin: 1rem 0 !important;
                background: var(--bg-card-elevated) !important;
            }}

            [data-testid="stMarkdownContainer"] th,
            [data-testid="stTable"] th {{
                background: var(--table-header-bg) !important;
                color: var(--text-primary) !important;
                font-family: var(--font-heading) !important;
                font-weight: 700 !important;
                font-size: 0.82rem !important;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                padding: 0.7rem 0.9rem !important;
                border-bottom: 1px solid var(--border-subtle) !important;
                text-align: left;
            }}

            [data-testid="stMarkdownContainer"] td,
            [data-testid="stTable"] td {{
                padding: 0.65rem 0.9rem !important;
                border-bottom: 1px solid var(--border-subtle) !important;
                color: var(--text-body) !important;
                font-size: 0.9rem !important;
            }}

            [data-testid="stMarkdownContainer"] tr:nth-child(even) td,
            [data-testid="stTable"] tr:nth-child(even) td {{
                background: var(--table-stripe-bg) !important;
            }}

            [data-testid="stMarkdownContainer"] tr:last-child td,
            [data-testid="stTable"] tr:last-child td {{
                border-bottom: none !important;
            }}

            /* ===== Status, Expanders & Progress ===== */
            [data-testid="stStatus"],
            [data-testid="stExpander"] details {{
                background: var(--bg-card) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: var(--radius-md) !important;
                box-shadow: var(--shadow-sm) !important;
            }}

            [data-testid="stExpander"] summary {{
                color: var(--text-primary) !important;
                font-family: var(--font-heading) !important;
                font-weight: 600 !important;
            }}

            [data-testid="stProgress"] [data-testid="stProgressBarTrack"] > div > div {{
                background-color: var(--accent-primary) !important;
            }}

            [data-testid="stProgress"] [data-testid="stProgressBarTrack"] {{
                background-color: var(--bg-subtle) !important;
                border-radius: 999px !important;
            }}

            /* ===== Alerts ===== */
            [data-testid="stAlert"] [data-testid="stAlertContainer"] {{
                border-radius: var(--radius-md) !important;
                border: 1px solid var(--info-border) !important;
                background-color: var(--info-bg) !important;
                color: var(--text-primary) !important;
            }}

            [data-testid="stAlert"] [data-testid="stAlertContent"] p {{
                color: var(--text-primary) !important;
            }}

            /* ===== Responsive Adjustments ===== */
            @media (max-width: 1024px) {{
                [data-testid="stMainBlockContainer"],
                section.main .block-container {{
                    padding-top: 4.25rem !important;
                    padding-left: 1.25rem !important;
                    padding-right: 1.25rem !important;
                }}
            }}

            @media (max-width: 640px) {{
                [data-testid="stMainBlockContainer"],
                section.main .block-container {{
                    padding-top: 4rem !important;
                    padding-left: 0.85rem !important;
                    padding-right: 0.85rem !important;
                }}

                [data-testid="stForm"] {{
                    padding: 0.9rem !important;
                }}

                .st-key-sample_topics_grid [data-testid="stButton"] button {{
                    min-height: 3.6rem !important;
                }}

                [data-testid="stMetric"] {{
                    padding: 0.8rem 0.95rem !important;
                }}

                [data-testid="stTabPanel"] {{
                    padding: 0.95rem !important;
                }}
            }}
        </style>
    """


def _inject_layout_styles() -> None:
    st.html(textwrap.dedent(_build_theme_css(st.session_state.theme)))


def _render_sidebar(keys: dict[str, bool]) -> None:
    palette = THEME_PALETTES[st.session_state.theme]
    is_light = st.session_state.theme == "light"

    with st.sidebar:
        st.html(
            """
            <div class="sidebar-brand">
                <div class="sidebar-brand-mark">AR</div>
                <div>
                    <div class="sidebar-brand-title">AI Research</div>
                    <div class="sidebar-brand-sub">Multi-Agent Studio</div>
                </div>
            </div>
            """
        )

        st.html('<div class="sidebar-section-label">Appearance</div>')
        with st.container(horizontal=True, gap="small", key="sidebar_theme_group"):
            st.button(
                "Light",
                key="sidebar_theme_light",
                icon=":material/light_mode:",
                type="primary" if is_light else "secondary",
                use_container_width=True,
                on_click=_set_theme,
                args=("light",),
            )
            st.button(
                "Dark",
                key="sidebar_theme_dark",
                icon=":material/dark_mode:",
                type="primary" if not is_light else "secondary",
                use_container_width=True,
                on_click=_set_theme,
                args=("dark",),
            )

        st.html('<div class="sidebar-section-label">API Connections</div>')
        api_rows = []
        for name, ok in keys.items():
            dot_color = palette["status_ok"] if ok else palette["status_err"]
            status_text = "Connected" if ok else "Missing"
            api_rows.append(
                f'<div class="api-row">'
                f'<span>{html.escape(name)}</span>'
                f'<span class="api-status-pill">'
                f'<span class="api-dot" style="background:{dot_color};"></span>'
                f'{status_text}'
                f'</span>'
                f'</div>'
            )
        st.html(f'<div class="sidebar-card">{"".join(api_rows)}</div>')

        st.html('<div class="sidebar-section-label">Pipeline Stages</div>')
        stage_rows = [
            f'<div class="pipeline-step">'
            f'<span class="pipeline-num">{num}</span>'
            f'<div>'
            f'<div class="pipeline-title">{html.escape(title)}</div>'
            f'<div class="pipeline-desc">{html.escape(desc)}</div>'
            f'</div>'
            f'</div>'
            for num, title, desc in PIPELINE_STAGES
        ]
        st.html(f'<div class="sidebar-card">{"".join(stage_rows)}</div>')

        if st.session_state.history:
            st.html('<div class="sidebar-section-label">Recent Sessions</div>')
            with st.container(key="sidebar_history_list"):
                st.button(
                    "New Research Topic",
                    key="sidebar_new_research",
                    icon=":material/add:",
                    type="secondary",
                    use_container_width=True,
                    on_click=_start_new_research,
                )
                for idx, entry in enumerate(st.session_state.history[:6]):
                    label = entry["topic"]
                    if len(label) > 34:
                        label = f"{label[:31]}..."
                    is_selected = idx == st.session_state.selected_index
                    st.button(
                        label,
                        key=f"sidebar_hist_{idx}",
                        type="primary" if is_selected else "secondary",
                        use_container_width=True,
                        on_click=_select_history,
                        args=(idx,),
                    )


def _render_navbar() -> None:
    is_light = st.session_state.theme == "light"
    session_count = len(st.session_state.history)
    session_text = (
        f"{session_count} report{'s' if session_count != 1 else ''} in session"
        if session_count
        else "4-Agent Pipeline Ready"
    )

    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
        key="saas_navbar",
    ):
        st.html(
            f"""
            <div class="navbar-brand-row">
                <span class="navbar-pill">
                    <span class="navbar-dot"></span>
                    Research Studio
                </span>
                <span class="navbar-meta">{html.escape(session_text)}</span>
            </div>
            """,
            width="content",
        )
        st.button(
            "Dark Mode" if is_light else "Light Mode",
            key="nav_theme_toggle",
            icon=":material/dark_mode:" if is_light else ":material/light_mode:",
            type="secondary",
            on_click=_toggle_theme,
        )


def _render_sample_topics() -> None:
    st.html('<div class="section-eyebrow">Try a sample topic</div>')
    with st.container(key="sample_topics_grid"):
        cols = st.columns(len(SAMPLE_TOPICS), gap="medium")
        for idx, (col, sample) in enumerate(zip(cols, SAMPLE_TOPICS)):
            with col:
                st.button(
                    sample,
                    key=f"sample_{idx}",
                    use_container_width=True,
                    on_click=_set_sample_topic,
                    args=(sample,),
                )


def _render_history_bar() -> None:
    if not st.session_state.history:
        return

    labels = [
        f"{entry['topic']} ({entry['timestamp']})"
        for entry in st.session_state.history
    ]
    current_idx = st.session_state.selected_index
    if current_idx is None or not (0 <= current_idx < len(labels)):
        current_idx = 0

    with st.container(key="history_bar_card"):
        sel_col, clear_col = st.columns([5, 1], gap="small")
        with sel_col:
            chosen = st.selectbox(
                "Session History",
                options=list(range(len(labels))),
                index=current_idx,
                format_func=lambda idx: labels[idx],
                label_visibility="collapsed",
            )
            if chosen != st.session_state.selected_index:
                st.session_state.selected_index = chosen
                st.rerun()
        with clear_col:
            if st.button("Clear History", key="clear_history_btn", use_container_width=True):
                st.session_state.history = []
                st.session_state.selected_index = None
                st.rerun()


def _execute_pipeline(topic: str) -> None:
    with st.status(f"Researching: {topic}", expanded=True) as status:
        progress_bar = st.progress(0.0)
        log_placeholder = st.empty()
        completed_logs: list[str] = []

        def on_progress(step: int, total: int, title: str, detail: str) -> None:
            progress_bar.progress((step - 1) / total)
            status.update(label=f"Step {step}/{total}: {title}")
            completed_logs.append(f"**Step {step}/{total} — {title}**  \n{detail}")
            log_placeholder.markdown("\n\n".join(completed_logs))

        try:
            result = run_research_pipeline(topic, on_progress=on_progress)
            progress_bar.progress(1.0)
            status.update(label="Research complete!", state="complete", expanded=False)
        except Exception as exc:
            status.update(label="Pipeline failed", state="error", expanded=True)
            st.error(f"Error while running research pipeline: {exc}")
            return

    entry = {
        "topic": topic,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "result": result,
        "revisions": 0,
    }
    st.session_state.history.insert(0, entry)
    st.session_state.selected_index = 0


def _execute_revision(entry: dict) -> None:
    result = entry["result"]
    research_combined = result.get("research_combined") or (
        f"Search Results:\n{result.get('search_results', '')}\n\n"
        f"Scraped Content:\n{result.get('scrape_content', '')}"
    )

    with st.status("Revising report from critic feedback...", expanded=True) as status:
        progress_bar = st.progress(0.0)
        log_placeholder = st.empty()
        completed_logs: list[str] = []

        def on_progress(step: int, total: int, title: str, detail: str) -> None:
            progress_bar.progress((step - 1) / total)
            status.update(label=f"Revision {step}/{total}: {title}")
            completed_logs.append(f"**Step {step}/{total} — {title}**  \n{detail}")
            log_placeholder.markdown("\n\n".join(completed_logs))

        try:
            revised = revise_research_report(
                topic=entry["topic"],
                research_combined=research_combined,
                previous_report=result["report"],
                feedback=result["feedback"],
                on_progress=on_progress,
            )
            progress_bar.progress(1.0)
            status.update(label="Revision complete!", state="complete", expanded=False)
        except Exception as exc:
            status.update(label="Revision failed", state="error", expanded=True)
            st.error(f"Error while revising report: {exc}")
            return

    result["report"] = revised["report"]
    result["feedback"] = revised["feedback"]
    entry["revisions"] += 1
    entry["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _render_result(entry: dict) -> None:
    result = entry["result"]
    score, verdict = _parse_critic_summary(result.get("feedback", ""))

    with st.container(key="result_header_card"):
        st.subheader(entry["topic"])
        revision_note = (
            f" · Revised {entry['revisions']}x" if entry["revisions"] > 0 else ""
        )
        st.caption(f"Completed at {entry['timestamp']}{revision_note}")

    metric_cols = st.columns([1, 1, 1, 1], gap="small")
    with metric_cols[0]:
        st.metric("Quality Score", score or "See Critic Tab")
    with metric_cols[1]:
        st.metric("Critic Verdict", verdict or "See Critic Tab")
    with metric_cols[2]:
        st.download_button(
            label="Download Report (.md)",
            data=result.get("report", ""),
            file_name=f"{_slugify(entry['topic'])}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with metric_cols[3]:
        revise_clicked = st.button(
            "Revise from Feedback",
            key="revise_from_feedback_btn",
            use_container_width=True,
            help="Re-run the writer and critic chains using the current critic feedback.",
        )

    if revise_clicked:
        _execute_revision(entry)
        st.rerun()

    tab_report, tab_critic, tab_search, tab_scrape = st.tabs(
        [
            "Research Report",
            "Critic Feedback",
            "Search Results",
            "Scraped Content",
        ]
    )

    with tab_report:
        st.markdown(result.get("report", "*No report generated.*"))

    with tab_critic:
        st.markdown(result.get("feedback", "*No critic feedback generated.*"))

    with tab_search:
        search_text = result.get("search_results", "")
        if search_text:
            st.markdown(search_text)
        else:
            st.info("No search results returned.")

    with tab_scrape:
        scrape_text = result.get("scrape_content", "")
        if scrape_text:
            st.text_area(
                "Extracted Page Content",
                value=scrape_text,
                height=500,
                disabled=True,
                label_visibility="collapsed",
            )
        else:
            st.info("No scraped content returned.")


def main() -> None:
    st.set_page_config(
        page_title="Research Assistant",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="auto",
    )
    _init_state()
    _inject_layout_styles()

    keys = _check_api_keys()
    missing_keys = [k for k, ok in keys.items() if not ok]

    _render_sidebar(keys)
    _render_navbar()

    st.html(
        """
        <div class="hero-block">
            <h1 class="hero-title">AI Research Assistant</h1>
            <p class="hero-subtitle">
                Enter a topic to run multi-agent web search, URL scraping, structured report generation, and critic review.
            </p>
        </div>
        """
    )

    if missing_keys:
        st.warning(f"Missing required API keys in .env: {', '.join(missing_keys)}")

    with st.form("research_form", clear_on_submit=False):
        input_col, button_col = st.columns([3, 1.25], gap="small")
        with input_col:
            topic = st.text_input(
                "Research Topic",
                key="topic_input",
                placeholder="e.g., Quantum error correction breakthroughs in 2026",
                label_visibility="collapsed",
            )
        with button_col:
            submitted = st.form_submit_button(
                "Start Research",
                type="primary",
                use_container_width=True,
            )

    if submitted:
        cleaned_topic = topic.strip()
        if not cleaned_topic:
            st.warning("Please enter a research topic before starting.")
        elif missing_keys:
            st.error(f"Missing required API keys in .env: {', '.join(missing_keys)}")
        else:
            _execute_pipeline(cleaned_topic)

    has_active_result = (
        st.session_state.selected_index is not None
        and 0 <= st.session_state.selected_index < len(st.session_state.history)
    )

    if has_active_result:
        _render_history_bar()
        _render_result(st.session_state.history[st.session_state.selected_index])
    else:
        _render_sample_topics()


if __name__ == "__main__":
    main()
