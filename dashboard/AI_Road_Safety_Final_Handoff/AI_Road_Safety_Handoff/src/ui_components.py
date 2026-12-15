import streamlit as st
from src.config import FATAL_LIMITATION_NOTICE, MANDATORY_DISCLAIMER

NAV_MODULES = [
    ("overview", "01", "Command Overview"),
    ("geo", "02", "Geospatial Intel"),
    ("explorer", "03", "Data Explorer"),
    ("temporal", "04", "Weather & Temporal"),
    ("models", "05", "Model Evaluation"),
    ("predict", "06", "Prediction Studio"),
    ("xai", "07", "Explainable AI"),
    ("emergency", "08", "Emergency Routing"),
    ("reports", "09", "Reports & Export"),
    ("about", "10", "Methodology & Limits"),
]


def inject_command_center_theme():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap');

        :root {
            --bg-void: #060A12;
            --bg-surface: #0C1322;
            --bg-elevated: #111B2E;
            --border-subtle: rgba(56, 189, 248, 0.16);
            --border-strong: rgba(56, 189, 248, 0.38);
            --accent-cyan: #00E5FF;
            --accent-emerald: #10B981;
            --accent-amber: #F59E0B;
            --accent-crimson: #FF3B5C;
            --text-primary: #F1F5F9;
            --text-secondary: #94A3B8;
            --text-muted: #64748B;
        }

        html, body, [class*="css"] {
            font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: var(--bg-void);
            color: var(--text-primary);
        }

        .stApp {
            background: radial-gradient(circle at 15% 0%, #0E1729 0%, #060A12 55%);
        }

        #MainMenu, footer, header[data-testid="stHeader"] {visibility: hidden;}
        section[data-testid="stSidebar"] {display: none;}
        .block-container {
            padding-top: 1.1rem !important;
            padding-bottom: 2.5rem !important;
            padding-left: 2rem !important;
            padding-right: 2rem !important;
            max-width: 100% !important;
        }

        @keyframes fadeSlideUp {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @keyframes pulseIndicator {
            0%, 100% { opacity: 1; }
            50% { opacity: 0.4; }
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.01ms !important;
                transition-duration: 0.01ms !important;
            }
        }

        .rg-topbar {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 14px 22px;
            background: linear-gradient(90deg, rgba(12,19,34,0.96) 0%, rgba(17,27,46,0.92) 100%);
            border: 1px solid var(--border-subtle);
            border-left: 3px solid var(--accent-cyan);
            border-radius: 6px;
            margin-bottom: 14px;
            animation: fadeSlideUp 0.35s ease-out;
        }
        .rg-brand-title {
            font-family: 'JetBrains Mono', monospace;
            font-weight: 700;
            font-size: 1.15rem;
            letter-spacing: 0.08em;
            color: #FFFFFF;
        }
        .rg-brand-sub {
            font-size: 0.78rem;
            color: var(--text-secondary);
            letter-spacing: 0.03em;
        }
        .rg-status-pill {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            padding: 5px 12px;
            border-radius: 4px;
            background: rgba(255, 59, 92, 0.12);
            border: 1px solid rgba(255, 59, 92, 0.4);
            color: #FDA4AF;
        }
        .rg-dot-red {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: var(--accent-crimson);
            animation: pulseIndicator 2s infinite;
        }

        div[data-testid="stHorizontalBlock"] button[kind="secondary"],
        div[data-testid="stHorizontalBlock"] button[kind="primary"] {
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.74rem !important;
            letter-spacing: 0.02em !important;
            border-radius: 4px !important;
            padding: 0.42rem 0.5rem !important;
            transition: all 0.18s ease !important;
        }
        div[data-testid="stHorizontalBlock"] button[kind="secondary"] {
            background-color: var(--bg-surface) !important;
            border: 1px solid var(--border-subtle) !important;
            color: var(--text-secondary) !important;
        }
        div[data-testid="stHorizontalBlock"] button[kind="secondary"]:hover {
            border-color: var(--accent-cyan) !important;
            color: #FFFFFF !important;
            transform: translateY(-1px);
        }
        div[data-testid="stHorizontalBlock"] button[kind="primary"] {
            background: rgba(0, 229, 255, 0.14) !important;
            border: 1px solid var(--accent-cyan) !important;
            color: var(--accent-cyan) !important;
            font-weight: 700 !important;
        }

        .rg-metric-card {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-top: 2px solid var(--accent-cyan);
            border-radius: 5px;
            padding: 16px 18px;
            animation: fadeSlideUp 0.45s ease-out;
            transition: border-color 0.2s ease, transform 0.2s ease;
        }
        .rg-metric-card:hover {
            border-color: var(--border-strong);
            transform: translateY(-2px);
        }
        .rg-metric-card.warn { border-top-color: var(--accent-amber); }
        .rg-metric-card.crit { border-top-color: var(--accent-crimson); }
        .rg-metric-card.ok   { border-top-color: var(--accent-emerald); }

        .rg-metric-label {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--text-secondary);
            margin-bottom: 6px;
        }
        .rg-metric-value {
            font-family: 'JetBrains Mono', monospace;
            font-size: 1.85rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.15;
        }
        .rg-metric-delta {
            font-size: 0.78rem;
            color: var(--text-muted);
            margin-top: 6px;
        }

        .rg-section-header {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            border-bottom: 1px solid var(--border-subtle);
            padding-bottom: 8px;
            margin: 18px 0 14px 0;
        }
        .rg-section-title {
            font-size: 1.05rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            color: #F8FAFC;
        }
        .rg-section-tag {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            color: var(--accent-cyan);
            text-transform: uppercase;
        }

        .rg-map-legend {
            display: flex;
            flex-wrap: wrap;
            gap: 20px;
            align-items: center;
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-radius: 5px;
            padding: 8px 16px;
            margin-bottom: 10px;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.76rem;
            color: #CBD5E1;
        }
        .rg-leg-item { display: inline-flex; align-items: center; gap: 7px; }
        .rg-swatch { width: 11px; height: 11px; border-radius: 2px; display: inline-block; }

        .rg-alert-critical {
            background: linear-gradient(90deg, rgba(255,59,92,0.14) 0%, rgba(12,19,34,0.9) 100%);
            border: 1px solid rgba(255,59,92,0.35);
            border-left: 4px solid var(--accent-crimson);
            border-radius: 5px;
            padding: 12px 16px;
            font-size: 0.86rem;
            color: #FECDD3;
            margin: 12px 0;
        }
        .rg-disclaimer-footer {
            background: var(--bg-surface);
            border: 1px solid var(--border-subtle);
            border-left: 3px solid var(--accent-cyan);
            border-radius: 5px;
            padding: 13px 18px;
            font-size: 0.82rem;
            color: var(--text-secondary);
            margin-top: 28px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_top_navigation() -> str:
    if "active_module" not in st.session_state:
        st.session_state.active_module = "overview"

    st.markdown(
        """
        <div class="rg-topbar">
            <div>
                <div class="rg-brand-title">ROADGUARD AI // GEOSPATIAL RISK COMMAND</div>
                <div class="rg-brand-sub">NYC Collision Severity Modeling &amp; Spatial Triage Intelligence</div>
            </div>
            <div class="rg-status-pill">
                <span class="rg-dot-red"></span>
                <span>RF MODEL v1.0 | MACRO F1: 0.3627 | FATAL RECALL: 0.00</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(len(NAV_MODULES))
    for idx, (mod_key, code, label) in enumerate(NAV_MODULES):
        is_active = st.session_state.active_module == mod_key
        if cols[idx].button(
            f"{code} {label}",
            key=f"nav_{mod_key}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_module = mod_key
            st.rerun()

    return st.session_state.active_module


def render_page_banner(code: str, title: str, subtitle: str):
    st.markdown(
        f"""
        <div style="margin: 14px 0 10px 0; animation: fadeSlideUp 0.3s ease-out;">
            <div style="font-family:'JetBrains Mono',monospace; font-size:0.74rem; color:#00E5FF; letter-spacing:0.1em;">
                MODULE {code}
            </div>
            <div style="font-size:1.65rem; font-weight:700; color:#F8FAFC; letter-spacing:-0.01em;">
                {title}
            </div>
            <div style="font-size:0.9rem; color:#94A3B8; margin-top:2px;">
                {subtitle}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, tag: str = ""):
    st.markdown(
        f"""
        <div class="rg-section-header">
            <span class="rg-section-title">{title}</span>
            <span class="rg-section-tag">{tag}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_map_legend():
    st.markdown(
        """
        <div class="rg-map-legend">
            <span style="color:#94A3B8; font-weight:600;">SPATIAL RISK LEGEND:</span>
            <span class="rg-leg-item"><span class="rg-swatch" style="background:#FF3B5C;"></span> HIGH PRIORITY RISK</span>
            <span class="rg-leg-item"><span class="rg-swatch" style="background:#F59E0B;"></span> MEDIUM PRIORITY RISK</span>
            <span class="rg-leg-item"><span class="rg-swatch" style="background:#00E5FF;"></span> LOW / BASELINE RISK</span>
            <span style="margin-left:auto; color:#64748B;">COLUMN HEIGHT = COMPOSITE PRIORITY SCORE</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_telemetry_kpi(label: str, value: str, subtext: str, tone: str = "cyan"):
    tone_cls = {"cyan": "", "amber": "warn", "crimson": "crit", "emerald": "ok"}.get(tone, "")
    st.markdown(
        f"""
        <div class="rg-metric-card {tone_cls}">
            <div class="rg-metric-label">{label}</div>
            <div class="rg-metric-value">{value}</div>
            <div class="rg-metric-delta">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_fatal_limitation_banner():
    st.markdown(
        f"""
        <div class="rg-alert-critical">
            <strong>SCIENTIFIC INTEGRITY NOTICE:</strong> {FATAL_LIMITATION_NOTICE}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_mandatory_footer():
    st.markdown(
        f"""
        <div class="rg-disclaimer-footer">
            <strong>MANDATORY SAFETY DISCLAIMER:</strong> {MANDATORY_DISCLAIMER}
        </div>
        """,
        unsafe_allow_html=True,
    )