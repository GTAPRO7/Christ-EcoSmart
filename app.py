import base64
import glob
import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

from database import fetch_telemetry_by_hours, now_ist
from simulator import (
    ZONES,
    ensure_seeded,
    generate_live_tick,
    generate_static_scenario_df,
    get_campus_status,
)


def _logo_b64(path: str) -> str:
    """Return a base64-encoded data-URI for an image file."""
    try:
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode()
        ext = path.rsplit(".", 1)[-1].lower()
        mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png", "svg": "svg+xml"}.get(ext, "jpeg")
        return f"data:image/{mime};base64,{data}"
    except FileNotFoundError:
        return ""

# ─── PAGE CONFIG ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CHRIST Eco-Smart | Campus Telemetry",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_seeded()

# ─── THEME SYSTEM ─────────────────────────────────────────────────────────────
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False          # Light mode is the default

DARK_THEME: dict = {
    "bg":          "#0F172A",
    "sidebar_bg":  "#1E293B",
    "card_bg":     "#1E293B",
    "card_border": "#334155",
    "text":        "#E2E8F0",
    "subtext":     "#94A3B8",
    "primary":     "#10B981",
    "accent":      "#F59E0B",
    "danger":      "#EF4444",
    "ok":          "#22C55E",
    "plotly_tpl":  "plotly_dark",
    "chart_bg":    "#1E293B",   # explicit (not transparent) so legend is always readable
    "plot_bg":     "#0F1E2E",
}

LIGHT_THEME: dict = {
    "bg":          "#F8FAFC",
    "sidebar_bg":  "#FFFFFF",
    "card_bg":     "#FFFFFF",
    "card_border": "#E2E8F0",
    "text":        "#0F172A",
    "subtext":     "#64748B",
    "primary":     "#059669",
    "accent":      "#D97706",
    "danger":      "#DC2626",
    "ok":          "#16A34A",
    "plotly_tpl":  "plotly_white",
    "chart_bg":    "#FFFFFF",
    "plot_bg":     "#F8FAFC",
}


def T() -> dict:
    return DARK_THEME if st.session_state.dark_mode else LIGHT_THEME


def apply_css() -> None:
    t = T()

    # Dark-mode overrides only applied when dark_mode is active.
    # In light mode, config.toml handles the base; we only inject custom card/tab styles.
    dark_block = ""
    if st.session_state.dark_mode:
        dark_block = f"""
html, body {{
    background-color: {t["bg"]} !important;
    color: {t["text"]} !important;
}}
.stApp, .stApp > div {{
    background-color: {t["bg"]} !important;
}}
[data-testid="stAppViewContainer"],
[data-testid="stAppViewContainer"] > section {{
    background-color: {t["bg"]} !important;
}}
[data-testid="stMain"],
[data-testid="stMain"] > div,
[data-testid="stMain"] > div > div {{
    background-color: {t["bg"]} !important;
}}
[data-testid="block-container"] {{
    background-color: {t["bg"]} !important;
}}
section.main, .main {{
    background-color: {t["bg"]} !important;
}}
[data-testid="stHeader"],
[data-testid="stToolbar"],
[data-testid="stDecoration"],
header[data-testid="stHeader"] {{
    background-color: {t["bg"]} !important;
    color: {t["text"]} !important;
}}
[data-testid="stHeader"] button,
[data-testid="stHeader"] svg {{
    color: {t["text"]} !important;
    fill: {t["text"]} !important;
}}
[data-baseweb="select"],
[data-baseweb="select"] > div {{
    background-color: {t["card_bg"]} !important;
    color: {t["text"]} !important;
    border-color: {t["card_border"]} !important;
}}
[data-baseweb="tag"] {{
    background-color: {t["primary"]} !important;
    color: #FFFFFF !important;
}}
[data-baseweb="tag"] span,
[data-baseweb="tag"] svg {{
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
    background-color: transparent !important;
}}
[data-testid="stMultiSelect"] svg,
[data-testid="stSelectbox"] svg,
[data-baseweb="select"] svg {{
    fill: {t["subtext"]} !important;
    color: {t["subtext"]} !important;
    background-color: transparent !important;
}}
[data-baseweb="popover"],
[data-baseweb="menu"],
ul[role="listbox"] {{
    background-color: {t["sidebar_bg"]} !important;
    border: 1px solid {t["card_border"]} !important;
}}
li[role="option"] {{
    background-color: {t["sidebar_bg"]} !important;
    color: {t["text"]} !important;
}}
li[role="option"]:hover {{
    background-color: {t["card_border"]} !important;
}}
[data-testid="stAlert"],
[data-testid="stAlert"] > div {{
    background-color: {t["card_bg"]} !important;
    border: 1px solid {t["card_border"]} !important;
    color: {t["text"]} !important;
}}
[data-testid="stAlert"] p,
[data-testid="stAlert"] div,
[data-testid="stAlert"] span {{
    color: {t["text"]} !important;
}}
[data-testid="stDataFrame"] {{
    filter: invert(0.90) hue-rotate(180deg) contrast(1.05);
    border-radius: 10px !important;
    overflow: hidden !important;
}}
.stApp code {{
    background-color: {t["card_bg"]} !important;
    color: {t["primary"]} !important;
    border: 1px solid {t["card_border"]} !important;
    padding: 1px 6px !important;
    border-radius: 5px !important;
}}
.stButton > button,
.stDownloadButton > button {{
    background-color: {t["card_bg"]} !important;
    color: {t["text"]} !important;
    border: 1px solid {t["card_border"]} !important;
}}
.stButton > button:hover,
.stDownloadButton > button:hover {{
    border-color: {t["primary"]} !important;
    color: {t["primary"]} !important;
}}
[data-testid="stCaptionContainer"] p,
.stRadio label, .stCheckbox label, .stSlider label {{
    color: {t["text"]} !important;
}}
"""

    st.markdown(
        f"""
<style>
{dark_block}

/* ── Layout spacing ────────────────────────────────────────── */
[data-testid="stMainBlockContainer"],
[data-testid="block-container"],
.block-container {{
    padding-top: 1.5rem !important;
}}

/* ── Sidebar ───────────────────────────────────────────────── */
section[data-testid="stSidebar"] {{
    background-color: {t["sidebar_bg"]} !important;
    border-right: 1px solid {t["card_border"]};
}}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] span {{
    color: {t["text"]} !important;
}}

/* ── Typography ────────────────────────────────────────────── */
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
    color: {t["text"]} !important;
    font-weight: 700;
}}
.stApp p, .stMarkdown p {{ color: {t["text"]}; }}
.stCaption {{ color: {t["subtext"]} !important; }}

/* ── Tabs ──────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {{
    background: {t["sidebar_bg"]} !important;
    border-radius: 10px !important;
    padding: 4px !important;
    gap: 2px !important;
    border: 1px solid {t["card_border"]};
}}
.stTabs [data-baseweb="tab"] {{
    color: {t["subtext"]} !important;
    font-weight: 500 !important;
    border-radius: 7px !important;
    padding: 6px 14px !important;
}}
.stTabs [aria-selected="true"] {{
    background: transparent !important;
    color: {t["primary"]} !important;
    font-weight: 700 !important;
}}
.stTabs [aria-selected="true"] p,
.stTabs [aria-selected="true"] span {{
    color: {t["primary"]} !important;
}}
.stTabs [data-baseweb="tab-highlight"] {{
    background-color: {t["primary"]} !important;
}}

/* ── Alerts ────────────────────────────────────────────────── */
[data-testid="stAlert"] {{ border-radius: 8px !important; }}

/* ── Buttons ───────────────────────────────────────────────── */
.stButton > button {{
    border-radius: 8px !important;
    font-weight: 600 !important;
}}

/* ── Divider ───────────────────────────────────────────────── */
hr {{ border-color: {t["card_border"]} !important; }}

/* ── Scrollbar ─────────────────────────────────────────────── */
::-webkit-scrollbar {{ width: 5px; height: 5px; }}
::-webkit-scrollbar-track {{ background: {t["sidebar_bg"]}; }}
::-webkit-scrollbar-thumb {{ background: {t["card_border"]}; border-radius: 4px; }}
::-webkit-scrollbar-thumb:hover {{ background: {t["subtext"]}; }}

/* ── Hide Streamlit chrome ─────────────────────────────────── */
footer {{ visibility: hidden; }}
#MainMenu {{ visibility: hidden; }}

/* ── Recommendation cards ──────────────────────────────────── */
.rec-card {{
    background: {t["card_bg"]};
    border: 1px solid {t["card_border"]};
    border-radius: 12px;
    padding: 14px 18px;
    margin-bottom: 10px;
    color: {t["text"]};
}}
.rec-high   {{ border-left: 4px solid {t["danger"]}; }}
.rec-medium {{ border-left: 4px solid {t["accent"]}; }}
.rec-low    {{ border-left: 4px solid {t["primary"]}; }}
.rec-ok     {{ border-left: 4px solid {t["ok"]}; }}
.priority-badge {{
    display: inline-block;
    font-size: 0.65rem;
    font-weight: 700;
    padding: 2px 10px;
    border-radius: 20px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}}
.badge-high   {{ background: {t["danger"]}22; color: {t["danger"]}; }}
.badge-medium {{ background: {t["accent"]}22; color: {t["accent"]}; }}
.badge-low    {{ background: {t["primary"]}22; color: {t["primary"]}; }}
.badge-ok     {{ background: {t["ok"]}22; color: {t["ok"]}; }}
.savings-banner {{
    background: {t["primary"]}18;
    border: 1px solid {t["primary"]}55;
    border-radius: 10px;
    padding: 14px 18px;
    margin-top: 12px;
}}
</style>
""",
        unsafe_allow_html=True,
    )


apply_css()

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
hdr_col, btn_col = st.sidebar.columns([3, 1])
with hdr_col:
    st.markdown("### CHRIST Eco-Smart")
    st.caption("Campus Intelligence Platform")
with btn_col:
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button(
        "☀️" if st.session_state.dark_mode else "🌙",
        key="theme_btn",
        help="Toggle dark / light mode",
    ):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

st.sidebar.divider()

mode = st.sidebar.radio(
    "Operating Mode",
    options=["Live System Clock", "Historical & Scenario Analysis"],
    index=0,
)

if mode == "Live System Clock":
    live_stream = st.sidebar.toggle(
        "Live Telemetry Stream (3s)",
        value=True,
        help="Streams new sensor readings every 3 seconds into SQLite.",
    )
    time_horizon = "Live Data (Dynamic)"
    scenario = "None (Actual Telemetry)"
else:
    time_horizon = st.sidebar.selectbox(
        "Time Horizon",
        options=["Live Data (Dynamic)", "Past 24 Hours", "Past 7 Days (1 Week)"],
        index=0,
    )
    scenario = st.sidebar.selectbox(
        "Scenario",
        options=[
            "None (Actual Telemetry)",
            "9:00 AM Lecture Peak",
            "1:00 PM Cafeteria Rush",
            "5:30 PM Energy Anomaly",
            "After-Hours / Empty Campus",
        ],
        index=0,
    )
    live_stream = (time_horizon == "Live Data (Dynamic)") and (
        scenario == "None (Actual Telemetry)"
    )

all_zone_names = [z["Zone_Name"] for z in ZONES]
selected_zones = st.sidebar.multiselect(
    "Campus Zones",
    options=all_zone_names,
    default=all_zone_names,
)

overcrowd_threshold = st.sidebar.slider(
    "Overcrowding Alert Threshold (%)",
    min_value=60,
    max_value=95,
    value=85,
    step=5,
)

st.sidebar.divider()
st.sidebar.markdown(
    "**Sensor Fusion Formula**  \n"
    "`0.55(Cam) + 0.30(PIR) + 0.10(CO2) + 0.05(Acoustic)`"
)
st.sidebar.caption(
    "Privacy-first: No Wi-Fi tracking. No facial recognition. "
    "All vision processing is edge-local."
)

# ─── PAGE HEADER ──────────────────────────────────────────────────────────────
def _find_logo() -> str:
    """Locate logo.* inside the images folder (handles any Unicode prefix in folder name)."""
    base = os.path.dirname(os.path.abspath(__file__))
    hits = glob.glob(os.path.join(base, "*mages", "logo.*"))
    return hits[0] if hits else ""


_LOGO_PATH = _find_logo()
_logo_src = _logo_b64(_LOGO_PATH)

# Mode sub-label for the header card
if mode == "Live System Clock":
    _mode_txt = f"Live System Clock — {'Streaming (3 s)' if live_stream else 'Paused'} · Rolling 30-Min Window"
elif scenario != "None (Actual Telemetry)":
    _mode_txt = f"Scenario Snapshot: {scenario}"
elif time_horizon == "Live Data (Dynamic)":
    _mode_txt = "Historical Analysis · Live Data (Streaming)"
else:
    _mode_txt = f"Historical Analysis · {time_horizon}"

_t = T()   # current theme at render time

# Colour tokens that adapt to theme
_card_bg      = _t["card_bg"]
_card_border  = _t["card_border"]
_text         = _t["text"]
_subtext      = _t["subtext"]
_primary      = _t["primary"]
_accent       = _t["accent"]

# Badge & divider colours mirror the CHRIST brand (gold / navy)
_CHRIST_NAVY  = "#0B2C6B"
_CHRIST_GOLD  = "#B8963E"

_logo_html = (
    f'<img src="{_logo_src}" style="height:96px;width:96px;object-fit:contain;border-radius:50%;background:#FFFFFF;padding:5px;box-shadow:0 2px 6px rgba(0,0,0,0.10);" alt="CHRIST Logo">'
    if _logo_src else
    '<div style="width:96px;height:96px;border-radius:50%;background:#0B2C6B;display:flex;align-items:center;justify-content:center;color:#B8963E;font-weight:900;font-size:1.5rem;">C</div>'
)

_title_color = _CHRIST_NAVY if not _t["bg"].startswith("#0F") else "#F1F5F9"
_wordmark_color = _CHRIST_NAVY if not _t["bg"].startswith("#0F") else "#E2E8F0"

_header_html = (
    f'<div style="background:{_card_bg};border:1px solid {_card_border};border-bottom:3px solid {_CHRIST_GOLD};'
    f'border-radius:14px;padding:24px 32px;display:flex;align-items:center;gap:0;margin-bottom:18px;'
    f'box-shadow:0 2px 12px {_CHRIST_GOLD}22;">'
    f'<div style="display:flex;align-items:center;gap:16px;padding-right:30px;border-right:2px solid {_CHRIST_GOLD};flex-shrink:0;">'
    f'{_logo_html}'
    f'<div style="line-height:1.15;">'
    f'<div style="font-size:1.85rem;font-weight:900;color:{_wordmark_color};letter-spacing:0.04em;font-family:Georgia,serif;">CHRIST</div>'
    f'<div style="font-size:0.68rem;font-weight:700;color:{_CHRIST_GOLD};letter-spacing:0.06em;border-top:1px solid {_CHRIST_GOLD};padding-top:3px;margin-top:2px;">(DEEMED TO BE UNIVERSITY)</div>'
    f'<div style="font-size:0.62rem;font-weight:600;color:{_subtext};letter-spacing:0.08em;margin-top:2px;">BANGALORE &middot; INDIA</div>'
    f'</div>'
    f'</div>'
    f'<div style="padding-left:30px;flex:1;min-width:0;">'
    f'<span style="display:inline-block;font-size:0.68rem;font-weight:700;letter-spacing:0.12em;text-transform:uppercase;'
    f'color:{_CHRIST_GOLD};background:{_CHRIST_GOLD}18;border:1px solid {_CHRIST_GOLD}66;border-radius:20px;padding:3px 12px;margin-bottom:8px;">'
    f'CAMPUS INTELLIGENCE PLATFORM</span>'
    f'<div style="font-size:1.8rem;font-weight:800;color:{_title_color};line-height:1.2;margin-bottom:4px;letter-spacing:-0.01em;">'
    f'Eco-Smart Campus Dashboard</div>'
    f'<div style="font-size:0.92rem;font-weight:600;color:{_CHRIST_GOLD};margin-bottom:6px;">'
    f'CHRIST (Deemed to be University) &middot; Bangalore</div>'
    f'<div style="font-size:0.84rem;color:{_subtext};line-height:1.45;">'
    f'Real-time crowd density, environmental sensing, and energy optimisation across campus zones. &nbsp;|&nbsp; '
    f'<strong style="color:{_text};">{_mode_txt}</strong></div>'
    f'</div>'
    f'</div>'
)

st.markdown(_header_html, unsafe_allow_html=True)

if not selected_zones:
    st.warning("Please select at least one campus zone from the sidebar.")
    st.stop()

# ─── DASHBOARD RENDERER ───────────────────────────────────────────────────────
refresh_interval = "3s" if live_stream else None

ZONE_COLORS = ["#10B981", "#F59E0B", "#8B5CF6", "#EC4899", "#06B6D4"]


@st.fragment(run_every=refresh_interval)
def render_dashboard():
    t = T()
    current_ist = now_ist()
    status_label = get_campus_status(current_ist)

    st.caption(
        f"**Campus Clock (IST):** "
        f"{current_ist.strftime('%A, %d %b %Y | %I:%M:%S %p IST')}  •  "
        f"**Status:** {status_label}  •  "
        f"**Refresh:** {'Every 3 s (live)' if live_stream else 'Manual'}"
    )

    # ── Load data ─────────────────────────────────────────────────────────────
    if scenario != "None (Actual Telemetry)":
        df_all = generate_static_scenario_df(
            scenario,
            time_horizon=time_horizon,
            overcrowd_threshold=float(overcrowd_threshold),
        )
    elif time_horizon == "Live Data (Dynamic)":
        if live_stream:
            generate_live_tick(overcrowd_threshold=float(overcrowd_threshold))
        df_all = fetch_telemetry_by_hours(0.5)
    elif time_horizon == "Past 24 Hours":
        df_all = fetch_telemetry_by_hours(24.0)
    else:
        df_all = fetch_telemetry_by_hours(168.0)

    if df_all.empty:
        st.info("No telemetry records found for this window.")
        return

    df = df_all[df_all["Zone_Name"].isin(selected_zones)].copy()
    timestamps = sorted(df["Timestamp"].unique())
    latest_ts = timestamps[-1]
    prev_ts = timestamps[-2] if len(timestamps) > 1 else latest_ts

    latest_df = df[df["Timestamp"] == latest_ts].copy()
    prev_df   = df[df["Timestamp"] == prev_ts].copy()

    ts_agg = (
        df.groupby("Timestamp", as_index=False)
        .agg(
            Estimated_Footfall=("Estimated_Footfall", "sum"),
            Seating_Utilization_Pct=("Seating_Utilization_Pct", "mean"),
            Total_Power_kW=("Total_Power_kW", "sum"),
            HVAC_Power_kW=("HVAC_Power_kW", "sum"),
            Lighting_Power_kW=("Lighting_Power_kW", "sum"),
            Active_Anomalies=("Anomaly_Type", lambda s: (s != "None").sum()),
        )
        .sort_values("Timestamp")
    )

    # ── KPI Cards ─────────────────────────────────────────────────────────────
    curr_footfall  = int(latest_df["Estimated_Footfall"].sum())
    prev_footfall  = int(prev_df["Estimated_Footfall"].sum())
    curr_util      = round(float(latest_df["Seating_Utilization_Pct"].mean()), 1)
    prev_util      = round(float(prev_df["Seating_Utilization_Pct"].mean()), 1)
    curr_power     = round(float(latest_df["Total_Power_kW"].sum()), 1)
    prev_power     = round(float(prev_df["Total_Power_kW"].sum()), 1)
    curr_anomalies = int((latest_df["Anomaly_Type"] != "None").sum())
    prev_anomalies = int((prev_df["Anomaly_Type"] != "None").sum())

    def _build_sparkline_svg(values: list, color: str) -> str:
        """Return a transparent inline SVG sparkline with subtle gradient fill."""
        vals = [float(v) for v in values] if values and len(values) >= 2 else [0.0, 0.0]
        w, h, pad = 220, 40, 4
        vmin, vmax = min(vals), max(vals)
        span = vmax - vmin
        n = len(vals)
        pts = []
        for i, v in enumerate(vals):
            x = round(pad + (i / (n - 1)) * (w - 2 * pad), 1)
            y = round(h / 2, 1) if span == 0 else round(h - pad - ((v - vmin) / span) * (h - 2 * pad), 1)
            pts.append((x, y))
        line_pts = " ".join(f"{x},{y}" for x, y in pts)
        area_pts = f"{pts[0][0]},{h} {line_pts} {pts[-1][0]},{h}"
        return (
            f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" '
            f'style="width:100%;height:40px;display:block;overflow:visible;">'
            f'<polygon points="{area_pts}" fill="{color}" fill-opacity="0.16"/>'
            f'<polyline points="{line_pts}" fill="none" stroke="{color}" '
            f'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
            f'</svg>'
        )

    def _render_kpi_card(
        col,
        label: str,
        value_str: str,
        delta_text: str,
        delta_val: float,
        inverse: bool,
        series: list,
    ) -> None:
        if delta_val == 0:
            pill_color = t["subtext"]
            spark_color = t["primary"] if not inverse else t["subtext"]
            arrow = "•"
        else:
            is_good = (delta_val < 0) if inverse else (delta_val > 0)
            pill_color = t["ok"] if is_good else t["danger"]
            spark_color = t["ok"] if is_good else t["danger"]
            arrow = "↑" if delta_val > 0 else "↓"

        spark_svg = _build_sparkline_svg(series, spark_color)
        card_html = (
            f'<div style="background:{t["card_bg"]};border:1px solid {t["card_border"]};'
            f'border-radius:12px;padding:16px 18px;transition:box-shadow 0.2s ease;">'
            f'<div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;'
            f'letter-spacing:0.08em;color:{t["subtext"]};margin-bottom:6px;">{label}</div>'
            f'<div style="font-size:1.85rem;font-weight:800;color:{t["primary"]};'
            f'line-height:1.15;margin-bottom:8px;">{value_str}</div>'
            f'<div style="display:inline-block;font-size:0.75rem;font-weight:700;'
            f'color:{pill_color};background:{pill_color}22;border-radius:20px;'
            f'padding:2px 10px;margin-bottom:10px;">{arrow} {delta_text}</div>'
            f'<div>{spark_svg}</div>'
            f'</div>'
        )
        col.markdown(card_html, unsafe_allow_html=True)

    k1, k2, k3, k4 = st.columns(4)
    _render_kpi_card(
        k1,
        "Total Active Footfall",
        f"{curr_footfall:,}",
        f"{curr_footfall - prev_footfall:+d} vs prev",
        curr_footfall - prev_footfall,
        inverse=False,
        series=ts_agg["Estimated_Footfall"].tail(24).tolist(),
    )
    _render_kpi_card(
        k2,
        "Avg Seating Utilization",
        f"{curr_util:.1f}%",
        f"{curr_util - prev_util:+.1f}%",
        curr_util - prev_util,
        inverse=curr_util >= overcrowd_threshold,
        series=ts_agg["Seating_Utilization_Pct"].tail(24).tolist(),
    )
    _render_kpi_card(
        k3,
        "Total Power Load",
        f"{curr_power:.1f} kW",
        f"{curr_power - prev_power:+.1f} kW",
        curr_power - prev_power,
        inverse=True,
        series=ts_agg["Total_Power_kW"].tail(24).tolist(),
    )
    _render_kpi_card(
        k4,
        "Active Anomalies",
        f"{curr_anomalies}",
        f"{curr_anomalies - prev_anomalies:+d} alerts",
        curr_anomalies - prev_anomalies,
        inverse=True,
        series=ts_agg["Active_Anomalies"].tail(24).tolist(),
    )

    # ── Shared Plotly layout ───────────────────────────────────────────────────
    # font=dict(color=...) applies to ALL text: axes, legends, annotations
    chart_layout = dict(
        template=t["plotly_tpl"],
        paper_bgcolor=t["chart_bg"],
        plot_bgcolor=t["plot_bg"],
        font=dict(color=t["text"], size=12),
        title_font=dict(color=t["text"], size=15),
        legend=dict(
            font=dict(color=t["text"]),
            bgcolor=t["chart_bg"],
            bordercolor=t["card_border"],
            borderwidth=1,
        ),
        margin=dict(l=10, r=10, t=35, b=10),
    )
    # Variant without plot_bgcolor — for treemap, polar, pie, etc.
    chart_layout_np = {k: v for k, v in chart_layout.items() if k != "plot_bgcolor"}

    # ── TABS ──────────────────────────────────────────────────────────────────
    (tab_live, tab_heatmap, tab_forecast,
     tab_reco, tab_sensors, tab_reg, tab_data) = st.tabs([
        "Campus Monitor",
        "Zone Heatmap",
        "Smart Forecast",
        "AI Recommendations",
        "Sensor Comparison",
        "Regression Analysis",
        "Data Explorer",
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 1 — CAMPUS MONITOR
    # ══════════════════════════════════════════════════════════════════════════
    with tab_live:
        # ── Row 1: dual-axis time series + zone capacity bars ─────────────────
        col_left, col_right = st.columns([6, 4])

        with col_left:
            st.subheader("Crowd Density vs. Power Consumption")
            fig_dual = make_subplots(specs=[[{"secondary_y": True}]])
            fig_dual.add_trace(
                go.Bar(
                    x=ts_agg["Timestamp"], y=ts_agg["Estimated_Footfall"],
                    name="Footfall",
                    marker_color=t["primary"] + "88",
                ),
                secondary_y=False,
            )
            fig_dual.add_trace(
                go.Scatter(
                    x=ts_agg["Timestamp"], y=ts_agg["Total_Power_kW"],
                    name="Power (kW)", mode="lines",
                    line=dict(color=t["accent"], width=2.5),
                ),
                secondary_y=True,
            )
            fig_dual.update_layout(
                height=350,
                hovermode="x unified",
                legend=dict(
                    orientation="h", yanchor="bottom", y=1.02,
                    xanchor="right", x=1,
                    font=dict(color=t["text"]),
                    bgcolor=t["chart_bg"],
                ),
                **{k: v for k, v in chart_layout.items() if k != "legend"},
            )
            fig_dual.update_yaxes(
                title_text="Footfall", secondary_y=False,
                title_font=dict(color=t["text"]), tickfont=dict(color=t["text"]),
            )
            fig_dual.update_yaxes(
                title_text="Power (kW)", secondary_y=True,
                title_font=dict(color=t["text"]), tickfont=dict(color=t["text"]),
            )
            st.plotly_chart(fig_dual, use_container_width=True)

        with col_right:
            st.subheader("Zone Capacity Status")
            zone_sorted = latest_df.sort_values("Seating_Utilization_Pct", ascending=True)
            bar_colors = [
                t["danger"] if v >= overcrowd_threshold
                else t["accent"] if v >= 65
                else t["ok"]
                for v in zone_sorted["Seating_Utilization_Pct"]
            ]
            fig_cap = go.Figure(
                go.Bar(
                    x=zone_sorted["Seating_Utilization_Pct"],
                    y=zone_sorted["Zone_Name"],
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{v:.1f}%" for v in zone_sorted["Seating_Utilization_Pct"]],
                    textposition="outside",
                    textfont=dict(color=t["text"]),
                    customdata=zone_sorted[["Estimated_Footfall", "Max_Seating_Capacity", "HVAC_Mode"]],
                    hovertemplate=(
                        "<b>%{y}</b><br>"
                        "Utilization: %{x:.1f}%<br>"
                        "Footfall: %{customdata[0]} / %{customdata[1]}<br>"
                        "HVAC: %{customdata[2]}<extra></extra>"
                    ),
                )
            )
            fig_cap.add_vline(
                x=overcrowd_threshold, line_dash="dash", line_color=t["danger"],
                annotation_text=f"Limit ({overcrowd_threshold}%)",
                annotation_font_color=t["danger"],
            )
            fig_cap.update_layout(
                height=350,
                xaxis=dict(range=[0, 115], title="Seating Utilization (%)", tickfont=dict(color=t["text"])),
                yaxis=dict(tickfont=dict(color=t["text"])),
                yaxis_title="",
                **{k: v for k, v in chart_layout.items() if k != "legend"},
            )
            st.plotly_chart(fig_cap, use_container_width=True)

        # ── Row 2: Smart Alerts ────────────────────────────────────────────────
        st.subheader("Smart Alerts & Rule Engine Feed")
        anomalies_df = latest_df[latest_df["Anomaly_Type"] != "None"].sort_values(
            "Risk_Score", ascending=False
        )
        if anomalies_df.empty:
            st.success("All selected zones are operating within optimal thresholds.")
        else:
            for _, row in anomalies_df.iterrows():
                if row["Anomaly_Type"] == "Overcrowding":
                    st.error(
                        f"**Overcrowding (Risk {row['Risk_Score']}/10) — {row['Zone_Name']}:** "
                        f"Occupancy at {row['Seating_Utilization_Pct']}% "
                        f"({row['Estimated_Footfall']}/{row['Max_Seating_Capacity']} people)."
                    )
                elif row["Anomaly_Type"] == "Energy_Waste":
                    st.warning(
                        f"**Energy Waste (Risk {row['Risk_Score']}/10) — {row['Zone_Name']}:** "
                        f"Occupancy only {row['Seating_Utilization_Pct']}%, "
                        f"yet HVAC is {row['HVAC_Mode']} drawing {row['HVAC_Power_kW']} kW. "
                        f"Recommend ECO_MODE."
                    )
                else:
                    st.warning(
                        f"**Air Quality Warning (Risk {row['Risk_Score']}/10) — {row['Zone_Name']}:** "
                        f"CO2 at {row['CO2_Level_ppm']} ppm (AQI: {row['Air_Quality_Index_AQI']})."
                    )

        # ── Row 3: Energy breakdown — Pie + Stacked Bar ────────────────────────
        st.subheader("Energy Breakdown")
        e_col1, e_col2 = st.columns(2)

        with e_col1:
            hvac_sum  = round(float(latest_df["HVAC_Power_kW"].sum()), 1)
            light_sum = round(float(latest_df["Lighting_Power_kW"].sum()), 1)
            fig_donut = go.Figure(
                go.Pie(
                    labels=["HVAC", "Lighting"],
                    values=[hvac_sum, light_sum],
                    hole=0.55,
                    marker_colors=[t["primary"], t["accent"]],
                    textinfo="label+percent",
                    textfont=dict(color=t["text"]),
                    hovertemplate="<b>%{label}</b><br>%{value:.1f} kW  (%{percent})<extra></extra>",
                )
            )
            fig_donut.add_annotation(
                text=f"{hvac_sum + light_sum:.1f} kW",
                showarrow=False,
                font=dict(size=16, color=t["text"]),
            )
            fig_donut.update_layout(title="HVAC vs Lighting Share", height=300, **chart_layout_np)
            st.plotly_chart(fig_donut, use_container_width=True)

        with e_col2:
            energy_melt = latest_df[["Zone_Name", "HVAC_Power_kW", "Lighting_Power_kW"]].melt(
                id_vars="Zone_Name", var_name="Component", value_name="kW"
            )
            energy_melt["Component"] = energy_melt["Component"].map(
                {"HVAC_Power_kW": "HVAC", "Lighting_Power_kW": "Lighting"}
            )
            fig_e_bar = px.bar(
                energy_melt, x="Zone_Name", y="kW",
                color="Component", barmode="stack", height=300,
                color_discrete_map={"HVAC": t["primary"], "Lighting": t["accent"]},
                title="Energy per Zone — Stacked (kW)",
            )
            fig_e_bar.update_layout(
                xaxis_title="Zone", yaxis_title="Power (kW)", **chart_layout
            )
            st.plotly_chart(fig_e_bar, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 2 — ZONE HEATMAP
    # ══════════════════════════════════════════════════════════════════════════
    with tab_heatmap:
        st.subheader("Campus Zone Density Heatmap")
        col_hm1, col_hm2 = st.columns([3, 2])

        with col_hm1:
            fig_tree = px.treemap(
                latest_df,
                path=["Zone_Type", "Zone_Name"],
                values="Max_Seating_Capacity",
                color="Seating_Utilization_Pct",
                color_continuous_scale=[
                    [0.00, t["ok"]],
                    [0.50, "#FBBF24"],
                    [0.80, t["accent"]],
                    [1.00, t["danger"]],
                ],
                range_color=[0, 100],
                custom_data=["Estimated_Footfall", "Max_Seating_Capacity", "CO2_Level_ppm", "HVAC_Mode"],
                title="Zone Occupancy Map  (Area = Capacity · Colour = Utilization %)",
            )
            fig_tree.update_traces(
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "Utilization: %{color:.1f}%<br>"
                    "Footfall: %{customdata[0]} / %{customdata[1]}<br>"
                    "CO2: %{customdata[2]} ppm<br>"
                    "HVAC: %{customdata[3]}<extra></extra>"
                ),
                textfont=dict(size=13, color="#ffffff"),
            )
            fig_tree.update_layout(height=390, coloraxis_colorbar=dict(title="Util %"), **chart_layout_np)
            st.plotly_chart(fig_tree, use_container_width=True)

        with col_hm2:
            st.subheader("Multi-Sensor Zone Fingerprint")
            categories = ["Occupancy %", "CO2", "Noise", "Power", "AQI"]
            fig_radar = go.Figure()
            for i, (_, row) in enumerate(latest_df.iterrows()):
                vals = [
                    float(row["Seating_Utilization_Pct"]),
                    min(100.0, max(0.0, (float(row["CO2_Level_ppm"]) - 400) / 8.0)),
                    min(100.0, max(0.0, (float(row["Ambient_Noise_dB"]) - 25) / 0.65)),
                    min(100.0, float(row["Total_Power_kW"]) / 1.5),
                    min(100.0, float(row["Air_Quality_Index_AQI"]) / 2.2),
                ]
                vals_closed = vals + [vals[0]]
                col_r = ZONE_COLORS[i % len(ZONE_COLORS)]
                fig_radar.add_trace(go.Scatterpolar(
                    r=vals_closed,
                    theta=categories + [categories[0]],
                    name=row["Zone_Name"].replace(" (Library)", ""),
                    line=dict(color=col_r, width=2),
                    fill="toself", fillcolor=col_r + "1A",
                ))
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True, range=[0, 100],
                        tickfont=dict(color=t["subtext"], size=9),
                        gridcolor=t["card_border"],
                    ),
                    angularaxis=dict(tickfont=dict(color=t["text"], size=10)),
                    bgcolor=t["card_bg"],
                ),
                height=390,
                legend=dict(
                    orientation="v", font=dict(size=10, color=t["text"]),
                    bgcolor=t["chart_bg"], bordercolor=t["card_border"],
                ),
                **{k: v for k, v in chart_layout_np.items() if k != "legend"},
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        # ── Cross-zone environmental matrix heatmap ────────────────────────────
        st.subheader("Cross-Zone Environmental Matrix")
        hm_metrics = [
            "Seating_Utilization_Pct", "CO2_Level_ppm",
            "Ambient_Noise_dB", "Total_Power_kW",
            "Temperature_Celsius", "Air_Quality_Index_AQI",
        ]
        hm_labels = ["Utilization %", "CO2 (ppm)", "Noise (dB)", "Power (kW)", "Temp (C)", "AQI"]
        hm_base = latest_df.set_index("Zone_Name")[hm_metrics]
        hm_norm = hm_base.apply(lambda col: (col - col.min()) / (col.max() - col.min() + 1e-6))
        hm_text = [[f"{v:.1f}" for v in row] for row in hm_base.values]

        fig_hm = go.Figure(go.Heatmap(
            z=hm_norm.values, x=hm_labels, y=hm_norm.index.tolist(),
            colorscale=[[0, t["ok"]], [0.5, t["accent"]], [1.0, t["danger"]]],
            showscale=True, text=hm_text,
            texttemplate="%{text}",
            hovertemplate="<b>%{y}</b><br>%{x}: %{text}<extra></extra>",
        ))
        fig_hm.update_layout(
            height=270, xaxis_title="Sensor Metric", yaxis_title="",
            xaxis=dict(tickfont=dict(color=t["text"])),
            yaxis=dict(tickfont=dict(color=t["text"])),
            **chart_layout,
        )
        st.plotly_chart(fig_hm, use_container_width=True)

        # ── Box plot: utilization distribution over time ───────────────────────
        if len(timestamps) > 2:
            st.subheader("Utilization Distribution by Zone — Box Plot")
            fig_box = px.box(
                df, x="Zone_Name", y="Seating_Utilization_Pct",
                color="Zone_Name",
                color_discrete_sequence=ZONE_COLORS,
                title="Seating Utilization % — Spread Across All Timestamps in Window",
                height=360,
                points="outliers",
                labels={"Seating_Utilization_Pct": "Utilization (%)", "Zone_Name": "Zone"},
            )
            fig_box.add_hline(
                y=overcrowd_threshold, line_dash="dash", line_color=t["danger"],
                annotation_text=f"Alert threshold ({overcrowd_threshold}%)",
                annotation_font_color=t["danger"],
            )
            fig_box.update_layout(showlegend=False, **chart_layout)
            st.plotly_chart(fig_box, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 3 — SMART FORECAST
    # ══════════════════════════════════════════════════════════════════════════
    with tab_forecast:
        st.subheader("Footfall Forecasting — Next 2 Hours")
        st.caption(
            "Polynomial (degree-2) regression on 8 hours of historical telemetry. "
            "Solid = actual · Dotted = projected · Shaded = ±1 sigma residuals."
        )

        if scenario != "None (Actual Telemetry)":
            st.info(
                f"Forecasting always uses actual telemetry (not the '{scenario}' snapshot). "
                f"The chart reflects real recorded patterns from the database."
            )

        df_hist = fetch_telemetry_by_hours(8.0)

        if df_hist.empty or len(df_hist["Timestamp"].unique()) < 5:
            st.info(
                "Not enough historical data yet. "
                "Enable Live Telemetry Stream for a few minutes to populate the forecast."
            )
        else:
            df_hf = df_hist[df_hist["Zone_Name"].isin(selected_zones)].copy()
            df_hf["Timestamp"] = pd.to_datetime(df_hf["Timestamp"])
            df_hf["Bucket"] = df_hf["Timestamp"].dt.floor("15min")

            df_z_agg = (
                df_hf.groupby(["Bucket", "Zone_Name"], as_index=False)
                .agg(Estimated_Footfall=("Estimated_Footfall", "mean"))
            )
            last_ts = df_hf["Timestamp"].max()
            n_steps = 8
            future_buckets = pd.date_range(
                start=last_ts + pd.Timedelta("15min"), periods=n_steps, freq="15min"
            )

            # Pre-compute all zone forecasts
            zone_fc_data = []
            for zi, zname in enumerate(selected_zones):
                zdata = df_z_agg[df_z_agg["Zone_Name"] == zname].sort_values("Bucket").copy()
                if len(zdata) < 4:
                    continue
                t0 = zdata["Bucket"].iloc[0]
                zdata["t_min"] = (zdata["Bucket"] - t0).dt.total_seconds() / 60.0
                X_fc = zdata["t_min"].values.reshape(-1, 1)
                y_fc = zdata["Estimated_Footfall"].values
                poly = PolynomialFeatures(degree=2, include_bias=False)
                Xp = poly.fit_transform(X_fc)
                mdl = LinearRegression().fit(Xp, y_fc)
                resid_std = max(1.0, float(np.std(y_fc - mdl.predict(Xp))))
                fut_t = np.array([
                    (last_ts + pd.Timedelta(minutes=15 * (i + 1)) - t0).total_seconds() / 60.0
                    for i in range(n_steps)
                ])
                y_fut = np.clip(mdl.predict(poly.transform(fut_t.reshape(-1, 1))), 0, None)
                z_cap = next(
                    (z["Max_Seating_Capacity"] for z in ZONES if z["Zone_Name"] == zname), 400
                )
                zone_fc_data.append({
                    "name": zname, "cap": z_cap,
                    "color": ZONE_COLORS[zi % len(ZONE_COLORS)],
                    "hist_x": zdata["Bucket"].tolist(),
                    "hist_y": zdata["Estimated_Footfall"].tolist(),
                    "fut_x": list(future_buckets),
                    "fut_y": y_fut.tolist(),
                    "resid_std": resid_std,
                })

            # Build chart
            fig_fc = go.Figure()
            for zfc in zone_fc_data:
                col_fc = zfc["color"]
                y_fut_arr = np.array(zfc["fut_y"])
                band_upper = (y_fut_arr + zfc["resid_std"]).tolist()
                band_lower = np.clip(y_fut_arr - zfc["resid_std"], 0, None).tolist()

                fig_fc.add_trace(go.Scatter(
                    x=zfc["hist_x"], y=zfc["hist_y"],
                    name=f"{zfc['name']} (actual)",
                    mode="lines+markers",
                    line=dict(color=col_fc, width=2),
                    marker=dict(size=4),
                ))
                fig_fc.add_trace(go.Scatter(
                    x=zfc["fut_x"], y=zfc["fut_y"],
                    name=f"{zfc['name']} (forecast)",
                    mode="lines+markers",
                    line=dict(color=col_fc, width=2, dash="dot"),
                    marker=dict(size=5, symbol="diamond"),
                ))
                fig_fc.add_trace(go.Scatter(
                    x=zfc["fut_x"] + zfc["fut_x"][::-1],
                    y=band_upper + band_lower[::-1],
                    fill="toself", fillcolor=col_fc + "22",
                    line=dict(color="rgba(0,0,0,0)"),
                    showlegend=False, hoverinfo="skip",
                ))

            fig_fc.add_vline(
                x=last_ts.timestamp() * 1000,
                line_dash="dash", line_color=t["subtext"],
                annotation_text="Actual | Forecast",
                annotation_font_color=t["subtext"],
            )
            fig_fc.update_layout(
                height=430,
                xaxis_title="Time (IST)", yaxis_title="Estimated Footfall",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(color=t["text"]), bgcolor=t["chart_bg"]),
                **{k: v for k, v in chart_layout.items() if k != "legend"},
            )
            st.plotly_chart(fig_fc, use_container_width=True)

            # Summary table
            st.subheader("2-Hour Forecast Summary")
            fc_summary = []
            for zfc in zone_fc_data:
                y_fut_arr = np.array(zfc["fut_y"])
                peak_pred = int(np.max(y_fut_arr))
                peak_util = round(min(peak_pred / zfc["cap"] * 100, 100.0), 1)
                trend = (
                    "Rising"  if y_fut_arr[-1] > y_fut_arr[0] * 1.05 else
                    "Falling" if y_fut_arr[-1] < y_fut_arr[0] * 0.95 else
                    "Stable"
                )
                risk_flag = (
                    "Overcrowding Risk" if peak_util >= overcrowd_threshold else
                    "Moderate Load"     if peak_util >= 65 else
                    "Low Load"
                )
                curr_ff = int(latest_df[latest_df["Zone_Name"] == zfc["name"]]["Estimated_Footfall"].sum())
                fc_summary.append({
                    "Zone": zfc["name"],
                    "Current Footfall": curr_ff,
                    "Peak (2h forecast)": peak_pred,
                    "Peak Utilization": f"{peak_util:.1f}%",
                    "Trend": trend,
                    "Risk Assessment": risk_flag,
                })
            if fc_summary:
                _fc_df = pd.DataFrame(fc_summary)
                _ths = "".join(
                    f'<th style="text-align:left;padding:10px 14px;font-size:0.75rem;'
                    f'text-transform:uppercase;letter-spacing:0.06em;color:{t["subtext"]};'
                    f'border-bottom:1px solid {t["card_border"]};">{col}</th>'
                    for col in _fc_df.columns
                )
                _rows_html = ""
                for _, _r in _fc_df.iterrows():
                    _tds = "".join(
                        f'<td style="padding:10px 14px;font-size:0.86rem;color:{t["text"]};'
                        f'border-bottom:1px solid {t["card_border"]}55;">{_r[col]}</td>'
                        for col in _fc_df.columns
                    )
                    _rows_html += f"<tr>{_tds}</tr>"
                st.markdown(
                    f'<div style="background:{t["card_bg"]};border:1px solid {t["card_border"]};'
                    f'border-radius:10px;overflow-x:auto;margin-top:6px;">'
                    f'<table style="width:100%;border-collapse:collapse;">'
                    f'<thead><tr>{_ths}</tr></thead>'
                    f'<tbody>{_rows_html}</tbody>'
                    f'</table></div>',
                    unsafe_allow_html=True,
                )

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 4 — AI RECOMMENDATIONS
    # ══════════════════════════════════════════════════════════════════════════
    with tab_reco:
        st.subheader("AI Facility Management Recommendations")
        st.caption(
            "Real-time rule engine analysing live sensor readings. "
            "Actions are ranked by risk score with estimated energy savings."
        )

        total_savings_kw = 0.0

        for _, row in latest_df.sort_values("Risk_Score", ascending=False).iterrows():
            zone      = row["Zone_Name"]
            util      = float(row["Seating_Utilization_Pct"])
            hvac_mode = str(row["HVAC_Mode"])
            hvac_kw   = float(row["HVAC_Power_kW"])
            light_pct = int(row["Lighting_Intensity_Pct"])
            light_kw  = float(row["Lighting_Power_kW"])
            co2       = int(row["CO2_Level_ppm"])
            aqi       = int(row["Air_Quality_Index_AQI"])
            footfall  = int(row["Estimated_Footfall"])
            cap       = int(row["Max_Seating_Capacity"])

            issues: list[str] = []
            priority = "ok"

            if util >= overcrowd_threshold:
                issues.append(
                    f"<b>Overcrowding:</b> {footfall}/{cap} people ({util:.0f}%). "
                    "Dispatch security, open overflow zone, or restrict entry."
                )
                priority = "high"

            if util < 20 and hvac_mode == "ON":
                sv = round(hvac_kw * 0.45, 1)
                total_savings_kw += sv
                issues.append(
                    f"<b>HVAC Waste:</b> Only {util:.0f}% occupied but HVAC is ON "
                    f"({hvac_kw:.1f} kW). Switch to ECO_MODE — save ~{sv} kW."
                )
                if priority == "ok":
                    priority = "medium"

            if light_pct > 75 and util < 35:
                sv2 = round(light_kw * 0.40, 1)
                total_savings_kw += sv2
                issues.append(
                    f"<b>Lighting Waste:</b> Lights at {light_pct}% but only {util:.0f}% occupied. "
                    f"Dim to 40% — save ~{sv2} kW."
                )
                if priority == "ok":
                    priority = "low"

            if co2 > 1000:
                issues.append(
                    f"<b>Poor Air Quality:</b> CO2 at {co2} ppm exceeds 1000 ppm. "
                    "Activate fresh-air intake / increase ventilation."
                )
                if co2 > 1200:
                    priority = "high"
                elif priority == "ok":
                    priority = "medium"

            if aqi > 130:
                issues.append(
                    f"<b>High AQI ({aqi}):</b> Consider HEPA filtration "
                    "or reducing occupancy."
                )
                if priority == "ok":
                    priority = "medium"

            if util > 65 and hvac_mode == "ECO_MODE":
                issues.append(
                    f"<b>Thermal Comfort Risk:</b> Zone is {util:.0f}% full but HVAC "
                    "is in ECO_MODE. Upgrade to full HVAC ON."
                )
                if priority == "ok":
                    priority = "low"

            p_label   = {"high": "HIGH", "medium": "MEDIUM", "low": "LOW", "ok": "OPTIMAL"}[priority]
            card_cls  = f"rec-{'ok' if priority == 'ok' else priority}"
            badge_cls = f"badge-{'ok' if priority == 'ok' else priority}"
            issues_li = "".join(
                f"<li style='margin:5px 0; color:{t['text']};'>{iss}</li>" for iss in issues
            ) if issues else f"<li style='color:{t['ok']};'>All systems nominal. No action required.</li>"

            st.markdown(
                f"""
<div class="rec-card {card_cls}">
  <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
    <span style="font-weight:700;font-size:1.05rem;color:{t['text']};">{zone}</span>
    <span class="priority-badge {badge_cls}">{p_label}</span>
  </div>
  <div style="color:{t['subtext']};font-size:0.8rem;margin-bottom:8px;line-height:1.6;">
    {footfall}/{cap} people &nbsp;|&nbsp;
    {util:.0f}% capacity &nbsp;|&nbsp;
    HVAC: {hvac_mode} &nbsp;|&nbsp;
    Lighting: {light_pct}% &nbsp;|&nbsp;
    CO2: {co2} ppm
  </div>
  <ul style="margin:0;padding-left:20px;list-style:disc;">{issues_li}</ul>
</div>
""",
                unsafe_allow_html=True,
            )

        if total_savings_kw > 0:
            st.markdown(
                f"""
<div class="savings-banner">
  <strong style="color:{t['primary']};">Estimated Energy Savings:</strong>
  <span style="color:{t['text']};"> Implementing all recommendations could reduce power load by
  <strong style="color:{t['primary']};">{total_savings_kw:.1f} kW</strong>
  (~{total_savings_kw * 0.5:.0f} kg CO2/hr reduction).</span>
</div>
""",
                unsafe_allow_html=True,
            )
        else:
            st.success("Campus is running efficiently. No energy savings opportunities detected.")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 5 — SENSOR COMPARISON
    # ══════════════════════════════════════════════════════════════════════════
    with tab_sensors:
        st.subheader("Privacy-First Infrastructure Sensors vs. Wi-Fi Proxy")
        st.caption(
            "Wi-Fi is shown for reference only — it is **excluded from the fusion formula** "
            "as it severely underestimates real footfall (users on mobile data are invisible). "
            "The 4-sensor environmental fusion is the operational ground truth."
        )

        sensor_melt = latest_df.melt(
            id_vars=["Zone_Name"],
            value_vars=["Edge_Camera_Headcount", "Doorway_PIR_Net_Count",
                        "Active_WiFi_Connections", "Estimated_Footfall"],
            var_name="Sensor_Source", value_name="Headcount",
        )
        label_map = {
            "Edge_Camera_Headcount":   "Edge Camera (55%)",
            "Doorway_PIR_Net_Count":   "Doorway PIR (30%)",
            "Active_WiFi_Connections": "Wi-Fi (deprecated)",
            "Estimated_Footfall":      "Fused Estimate",
        }
        color_map = {
            "Edge Camera (55%)":   t["primary"],
            "Doorway PIR (30%)":   "#8B5CF6",
            "Wi-Fi (deprecated)":  t["subtext"],
            "Fused Estimate":      t["accent"],
        }
        sensor_melt["Sensor_Source"] = sensor_melt["Sensor_Source"].map(label_map)

        fig_sensor = px.bar(
            sensor_melt, x="Zone_Name", y="Headcount",
            color="Sensor_Source", barmode="group", height=380,
            color_discrete_map=color_map,
        )
        fig_sensor.update_layout(
            xaxis_title="Campus Zone",
            yaxis_title="Headcount / Connections",
            legend=dict(
                title="Sensor Source",
                font=dict(color=t["text"]),
                bgcolor=t["chart_bg"],
                bordercolor=t["card_border"],
            ),
            **{k: v for k, v in chart_layout.items() if k != "legend"},
        )
        st.plotly_chart(fig_sensor, use_container_width=True)

        # ── CO2 & Noise bar charts ─────────────────────────────────────────────
        st.subheader("Environmental Sensor Readings")
        env1, env2 = st.columns(2)

        with env1:
            fig_co2 = px.bar(
                latest_df, x="Zone_Name", y="CO2_Level_ppm",
                color="CO2_Level_ppm",
                color_continuous_scale=[[0, t["ok"]], [0.6, t["accent"]], [1.0, t["danger"]]],
                range_color=[400, 1300],
                title="CO2 Levels by Zone (ppm) — Fusion Weight: 10%",
                height=290,
            )
            fig_co2.add_hline(y=1000, line_dash="dash", line_color=t["danger"],
                annotation_text="WHO limit 1000 ppm", annotation_font_color=t["danger"])
            fig_co2.update_layout(**chart_layout)
            st.plotly_chart(fig_co2, use_container_width=True)

        with env2:
            fig_noise = px.bar(
                latest_df, x="Zone_Name", y="Ambient_Noise_dB",
                color="Ambient_Noise_dB",
                color_continuous_scale=[[0, t["ok"]], [0.6, t["accent"]], [1.0, t["danger"]]],
                range_color=[30, 90],
                title="Ambient Noise by Zone (dB) — Fusion Weight: 5%",
                height=290,
            )
            fig_noise.add_hline(y=70, line_dash="dash", line_color=t["accent"],
                annotation_text="Comfort threshold 70 dB", annotation_font_color=t["accent"])
            fig_noise.update_layout(**chart_layout)
            st.plotly_chart(fig_noise, use_container_width=True)

        # ── Violin plots — distribution of CO2 & noise over time ──────────────
        if len(timestamps) > 3:
            st.subheader("CO2 & Noise Distribution — Violin Plots")
            v_col1, v_col2 = st.columns(2)

            with v_col1:
                fig_vio_co2 = px.violin(
                    df, x="Zone_Name", y="CO2_Level_ppm",
                    color="Zone_Name",
                    color_discrete_sequence=ZONE_COLORS,
                    box=True, points="outliers",
                    title="CO2 Level Distribution per Zone (ppm)",
                    height=360,
                    labels={"CO2_Level_ppm": "CO2 (ppm)", "Zone_Name": "Zone"},
                )
                fig_vio_co2.add_hline(y=1000, line_dash="dash", line_color=t["danger"],
                    annotation_text="WHO limit", annotation_font_color=t["danger"])
                fig_vio_co2.update_layout(showlegend=False, **chart_layout)
                st.plotly_chart(fig_vio_co2, use_container_width=True)

            with v_col2:
                fig_vio_noise = px.violin(
                    df, x="Zone_Name", y="Ambient_Noise_dB",
                    color="Zone_Name",
                    color_discrete_sequence=ZONE_COLORS,
                    box=True, points="outliers",
                    title="Ambient Noise Distribution per Zone (dB)",
                    height=360,
                    labels={"Ambient_Noise_dB": "Noise (dB)", "Zone_Name": "Zone"},
                )
                fig_vio_noise.add_hline(y=70, line_dash="dash", line_color=t["accent"],
                    annotation_text="70 dB threshold", annotation_font_color=t["accent"])
                fig_vio_noise.update_layout(showlegend=False, **chart_layout)
                st.plotly_chart(fig_vio_noise, use_container_width=True)

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 6 — REGRESSION ANALYSIS
    # ══════════════════════════════════════════════════════════════════════════
    with tab_reg:
        st.subheader("Resource Correlation & Statistical Outlier Detection")
        c1, c2, c3 = st.columns(3)
        with c1:
            x_col = st.selectbox(
                "Predictor (X-Axis)",
                options=["Estimated_Footfall", "Seating_Utilization_Pct",
                         "CO2_Level_ppm", "Ambient_Noise_dB"],
                index=0,
            )
        with c2:
            y_col = st.selectbox(
                "Target Resource (Y-Axis)",
                options=["Total_Power_kW", "HVAC_Power_kW",
                         "Lighting_Power_kW", "Temperature_Celsius"],
                index=0,
            )
        with c3:
            sigma_cutoff = st.slider(
                "Outlier Sensitivity (Std Dev)",
                min_value=1.0, max_value=3.0, value=1.5, step=0.25,
            )

        reg_df = df[[x_col, y_col, "Zone_Name", "Timestamp", "Anomaly_Type"]].dropna().copy()
        if len(reg_df) >= 5:
            X_r   = reg_df[[x_col]].values
            y_r   = reg_df[y_col].values
            mdl_r = LinearRegression().fit(X_r, y_r)
            reg_df["Predicted"] = mdl_r.predict(X_r)
            reg_df["Residual"]  = reg_df[y_col] - reg_df["Predicted"]
            std_r = reg_df["Residual"].std() or 1.0
            reg_df["Status"] = np.where(
                reg_df["Residual"].abs() > sigma_cutoff * std_r,
                "Statistical Outlier", "Normal Operating Range",
            )
            r2 = mdl_r.score(X_r, y_r)

            st.caption(
                f"Linear Model: `{y_col} = {mdl_r.coef_[0]:.3f} x {x_col} "
                f"+ {mdl_r.intercept_:.2f}` | "
                f"**R2:** `{r2:.3f}` | "
                f"**Outliers:** `{(reg_df['Status'] == 'Statistical Outlier').sum()}`"
            )

            # ── Scatter with regression line ───────────────────────────────────
            fig_reg = px.scatter(
                reg_df, x=x_col, y=y_col, color="Status",
                color_discrete_map={
                    "Normal Operating Range": t["primary"],
                    "Statistical Outlier":    t["danger"],
                },
                hover_data=["Zone_Name", "Timestamp", "Anomaly_Type"],
                height=390,
            )
            x_line = np.linspace(reg_df[x_col].min(), reg_df[x_col].max(), 50)
            y_line = mdl_r.predict(x_line.reshape(-1, 1))
            fig_reg.add_trace(go.Scatter(
                x=x_line, y=y_line, mode="lines",
                name="Regression Line",
                line=dict(color=t["accent"], dash="dash", width=2),
            ))
            fig_reg.update_layout(**chart_layout)
            st.plotly_chart(fig_reg, use_container_width=True)

            # ── Histogram of residuals ─────────────────────────────────────────
            st.subheader("Residual Distribution — Normality Check")
            fig_hist = px.histogram(
                reg_df, x="Residual", nbins=25,
                color="Status",
                color_discrete_map={
                    "Normal Operating Range": t["primary"],
                    "Statistical Outlier":    t["danger"],
                },
                title="Distribution of Model Residuals (should be bell-shaped near zero)",
                height=300,
                marginal="box",
                barmode="overlay",
                opacity=0.8,
                labels={"Residual": f"Residual ({y_col})"},
            )
            fig_hist.add_vline(
                x=0, line_dash="dash", line_color=t["subtext"],
                annotation_text="Zero error",
                annotation_font_color=t["subtext"],
            )
            fig_hist.update_layout(xaxis_title=f"Residual ({y_col})", yaxis_title="Count", **chart_layout)
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("Not enough data points. Select a wider time horizon in the sidebar.")

    # ══════════════════════════════════════════════════════════════════════════
    # TAB 7 — DATA EXPLORER
    # ══════════════════════════════════════════════════════════════════════════
    with tab_data:
        st.subheader(f"Telemetry Logs ({len(df):,} rows | 21-Column Schema)")
        dl_col, info_col = st.columns([2, 3])
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        with dl_col:
            st.download_button(
                label="Export Filtered Telemetry (CSV)",
                data=csv_bytes,
                file_name="christ_ecosmart_telemetry.csv",
                mime="text/csv",
            )
        with info_col:
            zone_preview = ", ".join(selected_zones[:3])
            if len(selected_zones) > 3:
                zone_preview += " ..."
            st.caption(
                f"Schema: 21 columns  |  Zones: {zone_preview}  |  Latest tick: {latest_ts}"
            )
        st.dataframe(
            df.sort_values("Timestamp", ascending=False),
            use_container_width=True,
            hide_index=True,
        )


render_dashboard()
