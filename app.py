"""
VisionGuard dashboard — a Streamlit UI over outputs/results.json.

Four pages: Overview (dataset-wide stats + the static-filter bug story),
Session Explorer (per-session drill-down with annotated video), Pipeline
(how the 6-stage filter works), and Compare (two sessions side by side).
"""

import json
import os
import subprocess

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_PATH = os.path.join(BASE_DIR, "outputs", "results.json")
VIDEOS_DIR = os.path.join(BASE_DIR, "outputs", "videos")
FRAMES_DIR = os.path.join(BASE_DIR, "outputs", "frames")
DATA_DIR = os.path.join(BASE_DIR, "data")

# ── Color system ─────────────────────────────────────────────────────────
BG = "#0a0a0a"
CARD_BG = "#141414"
BORDER = "#2a2a2a"
ACCENT = "#ff6b2b"
ACCENT_LIGHT = "#ff9a6b"
TEXT_PRIMARY = "#ffffff"
TEXT_SECONDARY = "#888888"
GREEN = "#22c55e"
ORANGE = "#f97316"
RED = "#ef4444"

STAGE_NAMES = ["Original", "Geo Filter", "Flicker", "Jump", "Static"]
STAGE_COLUMNS = ["total_raw", "after_geo", "after_flicker", "after_jump", "after_static"]

# Snapshot of the static-filter bug fix (before/after detections kept for the
# 4 worst-affected sessions). Hardcoded because it documents a specific
# historical event — results.json only reflects the current, post-fix state.
BUG_FIX_SESSIONS = [
    {"session_id": "fcaf46ee_t001", "task": "copy_documents", "before": 132, "after": 2549},
    {"session_id": "42bba884_t012", "task": "organize_galley", "before": 889, "after": 4051},
    {"session_id": "887c633e_t028", "task": "tie_wristband", "before": 519, "after": 1925},
    {"session_id": "ce045be4_t019", "task": "pack_wooden_boards", "before": 1582, "after": 4625},
]

st.set_page_config(
    page_title="VisionGuard",
    page_icon="👁",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS injection ────────────────────────────────────────────────────────
st.markdown(
    """
<style>
/* Base */
.stApp { background-color: #0a0a0a; }
section[data-testid="stSidebar"] {
    background-color: #0f0f0f;
    border-right: 1px solid #2a2a2a;
}

/* Cards */
.vg-card {
    background: #141414;
    border: 1px solid #2a2a2a;
    border-radius: 8px;
    padding: 24px;
    margin-bottom: 16px;
}

/* Metric cards */
.vg-metric {
    background: #141414;
    border: 1px solid #2a2a2a;
    border-left: 3px solid #ff6b2b;
    border-radius: 8px;
    padding: 20px;
    text-align: center;
}
.vg-metric-value {
    font-size: 2.5rem;
    font-weight: 700;
    color: #ff6b2b;
    line-height: 1;
}
.vg-metric-label {
    font-size: 0.85rem;
    color: #888888;
    margin-top: 6px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}

/* Section headers */
.vg-section-title {
    font-size: 0.75rem;
    font-weight: 600;
    color: #888888;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 16px;
    padding-bottom: 8px;
    border-bottom: 1px solid #2a2a2a;
}

/* Legend dots */
.vg-dot-green {
    display: inline-block;
    width: 10px; height: 10px;
    background: #22c55e;
    border-radius: 50%;
    margin-right: 6px;
}
.vg-dot-red {
    display: inline-block;
    width: 10px; height: 10px;
    background: #ef4444;
    border-radius: 50%;
    margin-right: 6px;
}

/* Bug fix highlight box */
.vg-bug-box {
    background: #1a0f00;
    border: 1px solid #ff6b2b;
    border-radius: 8px;
    padding: 20px;
}

/* Sidebar nav */
.vg-nav-item {
    padding: 10px 16px;
    border-radius: 6px;
    cursor: pointer;
    color: #888888;
    margin-bottom: 4px;
}
.vg-nav-item:hover {
    background: #1a1a1a;
    color: #ffffff;
}

/* Override streamlit defaults */
.stSelectbox > div > div {
    background-color: #141414;
    border-color: #2a2a2a;
}
div[data-testid="metric-container"] {
    background: #141414;
    border: 1px solid #2a2a2a;
    border-left: 3px solid #ff6b2b;
    border-radius: 8px;
    padding: 16px;
}
div[data-testid="metric-container"] label {
    color: #888888 !important;
}
div[data-testid="metric-container"] div {
    color: #ff6b2b !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# Small supplementary polish (kept separate from the exact block above):
# colors the expander disclosure icon orange and tidies the code block used
# for the pipeline ASCII diagram.
st.markdown(
    """
<style>
[data-testid="stExpander"] summary svg { color: #ff6b2b; }
[data-testid="stExpander"] summary { color: #ffffff; }
[data-testid="stExpander"] details {
    background: #141414;
    border: 1px solid #2a2a2a;
    border-radius: 8px;
}
pre code { color: #cccccc !important; }
</style>
""",
    unsafe_allow_html=True,
)


# ── Data loading ─────────────────────────────────────────────────────────
@st.cache_data
def load_results():
    with open(RESULTS_PATH) as f:
        data = json.load(f)
    df = pd.DataFrame(data["sessions"])
    df["final"] = df["total_raw"] - df["total_removed"]
    return df, data["aggregate"]


@st.cache_data
def load_meta(session_id):
    path = os.path.join(DATA_DIR, session_id, "meta.json")
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


# ── Shared helpers ───────────────────────────────────────────────────────
def plotly_layout(**overrides):
    layout = dict(
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_SECONDARY, family="monospace"),
        title_font=dict(color=TEXT_PRIMARY, size=13),
        xaxis=dict(gridcolor=BORDER, linecolor=BORDER, tickfont=dict(color=TEXT_SECONDARY)),
        yaxis=dict(gridcolor=BORDER, linecolor=BORDER, tickfont=dict(color=TEXT_SECONDARY)),
        margin=dict(l=40, r=20, t=40, b=40),
    )
    layout.update(overrides)
    return layout


def removal_color(pct):
    if pct < 10:
        return GREEN
    if pct <= 20:
        return ORANGE
    return RED


def stage_values(row):
    return [row[c] for c in STAGE_COLUMNS]


def stage_bar_chart(row, color=ACCENT, height=280):
    values = stage_values(row)
    fig = go.Figure(
        go.Bar(
            y=STAGE_NAMES,
            x=values,
            orientation="h",
            marker_color=color,
            text=values,
            textposition="outside",
            textfont=dict(color=TEXT_PRIMARY),
        )
    )
    fig.update_layout(**plotly_layout(height=height))
    fig.update_yaxes(autorange="reversed")
    return fig


def format_session_label(row):
    return f"{row['label']} — {row['session_id']}"


def session_options(df):
    sorted_df = df.sort_values("label")
    options = sorted_df["session_id"].tolist()
    labels = {r["session_id"]: format_session_label(r) for _, r in sorted_df.iterrows()}
    return options, labels


# ── Sidebar ──────────────────────────────────────────────────────────────
def render_sidebar(df):
    with st.sidebar:
        st.markdown(
            f"<div style='font-size:1.6rem; font-weight:800; color:{ACCENT}; letter-spacing:0.02em;'>"
            "👁 VISIONGUARD</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='font-size:0.8rem; color:{TEXT_SECONDARY}; margin-top:2px; margin-bottom:16px;'>"
            "Post-detection filtering for reliable hand tracking</div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")

        page = st.radio(
            "Navigation",
            ["🏠 Overview", "🔍 Session Explorer", "⚙️ Pipeline", "⚖️ Compare"],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown("<div class='vg-section-title'>SELECT SESSION</div>", unsafe_allow_html=True)
        options, labels = session_options(df)
        session_id = st.selectbox(
            "Session",
            options,
            format_func=lambda sid: labels[sid],
            label_visibility="collapsed",
        )

    return page, session_id


# ── Page 1: Overview ─────────────────────────────────────────────────────
def page_overview(df, aggregate):
    st.markdown("<div class='vg-section-title'>OVERVIEW</div>", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sessions Processed", f"{aggregate['session_count']}")
    c2.metric("Total Detections", f"{aggregate['total_detections_processed']:,}")
    c3.metric("Mean Removal Rate", f"{aggregate['mean_pct_removed']:.2f}%")
    c4.metric("Bug Found & Fixed", "1")

    st.markdown("<br>", unsafe_allow_html=True)
    left, right = st.columns([3, 2])

    with left:
        st.markdown(
            "<div class='vg-section-title'>FALSE POSITIVE REMOVAL RATE BY SESSION</div>",
            unsafe_allow_html=True,
        )
        plot_df = df.sort_values("label")
        colors = [removal_color(p) for p in plot_df["pct_removed"]]

        fig = go.Figure(
            go.Bar(
                x=plot_df["label"],
                y=plot_df["pct_removed"],
                marker_color=colors,
                customdata=plot_df[["session_id", "total_raw"]],
                hovertemplate=(
                    "<b>%{x}</b><br>Session: %{customdata[0]}<br>"
                    "Raw detections: %{customdata[1]}<br>"
                    "Removed: %{y:.2f}%<extra></extra>"
                ),
            )
        )
        mean_pct = aggregate["mean_pct_removed"]
        fig.add_hline(
            y=mean_pct,
            line_dash="dash",
            line_color=TEXT_SECONDARY,
            annotation_text=f"mean {mean_pct:.2f}%",
            annotation_font_color=TEXT_SECONDARY,
        )
        fig.update_layout(**plotly_layout(height=460))
        fig.update_xaxes(tickangle=-45)
        fig.update_yaxes(title="% removed")
        st.plotly_chart(fig, width="stretch", theme=None)

    with right:
        st.markdown(
            f"<div style='color:{ACCENT}; font-weight:700; font-size:0.95rem; "
            "letter-spacing:0.05em; margin-bottom:12px;'>BUG FOUND &amp; FIXED</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "<div class='vg-bug-box'>"
            "<p style='color:#cccccc; font-size:0.88rem; line-height:1.55; margin:0;'>"
            "The static-detection filter originally dropped entire tracks on a single "
            "brief pause. Four sessions lost 70-95% of their detections. Fixed to trim "
            "only the static frames — mirroring how the jump filter already worked."
            "</p></div>",
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        header_cell = (
            f"padding:6px 4px; border-bottom:1px solid {BORDER}; color:{TEXT_SECONDARY}; "
            "text-transform:uppercase; font-size:0.7rem; letter-spacing:0.05em;"
        )
        body_cell = f"padding:7px 4px; border-bottom:1px solid {BORDER}; font-size:0.85rem;"
        rows_html = ""
        for r in BUG_FIX_SESSIONS:
            recovered = r["after"] - r["before"]
            rows_html += (
                f"<tr>"
                f"<td style='{body_cell} text-align:left;'>{r['session_id']}</td>"
                f"<td style='{body_cell} text-align:left;'>{r['task']}</td>"
                f"<td style='{body_cell} text-align:right;'>{r['before']:,}</td>"
                f"<td style='{body_cell} text-align:right;'>{r['after']:,}</td>"
                f"<td style='{body_cell} text-align:right; color:{GREEN}; font-weight:700;'>"
                f"+{recovered:,}</td>"
                f"</tr>"
            )
        st.markdown(
            "<table style='width:100%; border-collapse:collapse;'>"
            "<thead><tr>"
            f"<th style='{header_cell} text-align:left;'>Session</th>"
            f"<th style='{header_cell} text-align:left;'>Task</th>"
            f"<th style='{header_cell} text-align:right;'>Before</th>"
            f"<th style='{header_cell} text-align:right;'>After</th>"
            f"<th style='{header_cell} text-align:right;'>Recovered</th>"
            "</tr></thead>"
            f"<tbody>{rows_html}</tbody></table>",
            unsafe_allow_html=True,
        )

        st.markdown(
            f"<div style='color:{ACCENT}; margin-top:12px; font-weight:600; font-size:0.9rem;'>"
            "Mean removal rate: 24.4% → 6.1% after fix</div>",
            unsafe_allow_html=True,
        )


# ── Page 2: Session Explorer ─────────────────────────────────────────────
def page_explorer(df, session_id):
    row = df[df["session_id"] == session_id].iloc[0]

    st.markdown(
        f"<div style='font-size:1.9rem; font-weight:700; line-height:1.2;'>{row['label']}</div>"
        f"<div style='color:{TEXT_SECONDARY}; margin-bottom:20px;'>{session_id}</div>",
        unsafe_allow_html=True,
    )

    left, right = st.columns([5, 3])

    with left:
        st.markdown("<div class='vg-section-title'>ANNOTATED OUTPUT</div>", unsafe_allow_html=True)
        video_path = os.path.join(VIDEOS_DIR, f"{session_id}_annotated.mp4")

        if os.path.exists(video_path):
            st.video(video_path)
            st.markdown(
                f"<span class='vg-dot-green'></span><span style='color:{GREEN}; font-weight:600;'>"
                "KEPT (real hands)</span>&nbsp;&nbsp;&nbsp;&nbsp;"
                f"<span class='vg-dot-red'></span><span style='color:{RED}; font-weight:600;'>"
                "FILTERED OUT</span>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div style='color:{TEXT_SECONDARY}; font-size:0.8rem; margin-top:6px;'>"
                "Green = survived all 6 filters | Red = rejected by geometric or temporal filter"
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                "<div class='vg-card' style='text-align:center; padding:56px 24px;'>"
                "<div style='font-size:2.5rem;'>🎥</div>"
                f"<div style='color:{TEXT_SECONDARY}; margin-top:12px;'>"
                "No annotated video for this session yet.</div>"
                "</div>",
                unsafe_allow_html=True,
            )
            if st.button("Generate Annotated Video", type="primary"):
                with st.spinner("Running VisionGuard pipeline..."):
                    result = subprocess.run(
                        ["python3", "visualize.py", session_id],
                        cwd=BASE_DIR,
                        capture_output=True,
                        text=True,
                    )
                if result.returncode == 0:
                    st.success("Done! Video generated.")
                    st.rerun()
                else:
                    st.error(f"visualize.py failed:\n{result.stderr[-2000:]}")

        samples_path = os.path.join(FRAMES_DIR, f"{session_id}_samples.png")
        if os.path.exists(samples_path):
            st.image(
                samples_path,
                caption="5 sample frames — each showing raw detections (red) vs kept detections (green)",
                width="stretch",
            )

    with right:
        st.markdown(
            f"<div class='vg-card' style='border-left:3px solid {ACCENT};'>"
            f"<div style='color:{TEXT_SECONDARY}; font-size:0.75rem; text-transform:uppercase; "
            f"letter-spacing:0.05em;'>Task</div>"
            f"<div style='font-size:1.3rem; font-weight:700; margin-top:2px;'>{row['label']}</div>"
            f"<div style='color:{TEXT_SECONDARY}; font-size:0.85rem; margin-top:10px;'>"
            f"ID: {session_id}</div>"
            f"<div style='color:{TEXT_SECONDARY}; font-size:0.85rem;'>"
            f"Duration: {row['duration_s']:.1f} seconds</div>"
            "</div>",
            unsafe_allow_html=True,
        )

        m1, m2 = st.columns(2)
        m1.metric("Raw Detections", f"{row['total_raw']:,}")
        m2.metric("Final Detections", f"{row['final']:,}")
        m3, m4 = st.columns(2)
        m3.metric("Removed Count", f"{row['total_removed']:,}")
        m4.metric("Tracks Found", f"{row['track_count']}")

        st.markdown("<div class='vg-section-title'>PIPELINE BREAKDOWN</div>", unsafe_allow_html=True)
        fig = stage_bar_chart(row)
        st.plotly_chart(fig, width="stretch", theme=None)

        st.markdown("<div class='vg-section-title'>REMOVAL SUMMARY</div>", unsafe_allow_html=True)
        st.markdown(
            "<div style='text-align:center;'>"
            f"<div class='vg-metric-value'>{row['total_removed']:,}</div>"
            "<div class='vg-metric-label'>detections filtered out</div>"
            f"<div class='vg-metric-value' style='margin-top:18px;'>{row['pct_removed']:.2f}%</div>"
            "<div class='vg-metric-label'>false positive rate</div>"
            "</div>",
            unsafe_allow_html=True,
        )


# ── Page 3: Pipeline ─────────────────────────────────────────────────────
PIPELINE_DIAGRAM = """Raw Detections (5287)
     │
     ▼
┌─ GEOMETRIC FILTERS (single frame) ────────────┐
│  1. Duplicate Merge    → removes overlapping   │
│  2. Size Filter        → removes too small/big │
│  3. Shape Filter       → removes elongated     │
└────────────────────────────────────────────────┘
     │
     ▼
┌─ TRACK BUILDING ──────────────────────────────┐
│  Greedy nearest-neighbor association           │
│  Links boxes across frames into tracks         │
└────────────────────────────────────────────────┘
     │
     ▼
┌─ TEMPORAL FILTERS (per track) ────────────────┐
│  4. Flicker Filter     → removes < 3 frame     │
│  5. Jump Filter        → trims impossible moves│
│  6. Static Filter      → trims frozen boxes    │
└────────────────────────────────────────────────┘
     │
     ▼
Clean Detections (5036)"""

FILTERS_CONTENT = [
    {
        "title": "FILTER 1 — Duplicate Merge",
        "stage": "GEOMETRIC",
        "what": "When two boxes heavily overlap on the same hand, only the higher-confidence "
        "one is kept. Merging happens before any temporal analysis.",
        "threshold": "IoU >= 0.30",
        "example": "Frame 51 had 3 detections for the same left hand. Dedup reduced it to 1 "
        "before further filtering.",
    },
    {
        "title": "FILTER 2 — Size Filter",
        "stage": "GEOMETRIC",
        "what": "Boxes too small to be a real hand (noise artifacts) or too large (impossible "
        "at working distance) are dropped immediately.",
        "threshold": "3,000 px² ≤ area ≤ 600,000 px²",
        "example": "Real hand boxes ranged 4,234–531,344 px² with median 72,584 px². "
        "Threshold set conservatively outside this range.",
    },
    {
        "title": "FILTER 3 — Shape Filter",
        "stage": "GEOMETRIC",
        "what": "Hands are roughly square. Boxes that are very wide or very tall are scene "
        "structure or motion blur, not hands.",
        "threshold": "0.2 ≤ aspect ratio (w/h) ≤ 5.0",
        "example": "Frame 28 had a box 230×38px (ratio 6.1) — clearly not a hand. "
        "Correctly dropped.",
    },
    {
        "title": "FILTER 4 — Flicker Filter",
        "stage": "TEMPORAL",
        "what": "A real hand entering the scene creates a sustained track. A single-frame "
        "detection with nothing before or after is detector noise.",
        "threshold": "track length ≥ 3 frames",
        "example": "46 of 84 raw tracks were 1-2 frames long. All 46 dropped as noise.",
    },
    {
        "title": "FILTER 5 — Jump Filter",
        "stage": "TEMPORAL",
        "what": "A hand cannot teleport. If a box jumps further than physically possible "
        "between frames, that frame is trimmed from the track.",
        "threshold": "≤ 300 px per frame",
        "example": "Applied per-frame within tracks — only the impossible frame is removed, "
        "not the whole track.",
    },
    {
        "title": "FILTER 6 — Static Filter",
        "stage": "TEMPORAL",
        "what": "The camera is always moving (head-mounted). A box that stays perfectly "
        "frozen while the camera moves is scene structure, not a hand. Only the frozen "
        "frames are trimmed — the rest of the track survives.",
        "threshold": "≥ 15px drift over 15-frame window",
        "example": None,
        "note": "Originally dropped entire tracks — bug found during development and fixed. "
        "See Overview page.",
    },
]


def page_pipeline():
    st.markdown(
        "<div style='font-size:1.9rem; font-weight:700;'>HOW VISIONGUARD WORKS</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='color:{TEXT_SECONDARY}; margin-bottom:20px;'>"
        "A 6-stage false-positive filter combining geometric and temporal analysis</div>",
        unsafe_allow_html=True,
    )

    st.code(PIPELINE_DIAGRAM, language=None)

    st.markdown("<br>", unsafe_allow_html=True)

    for f in FILTERS_CONTENT:
        with st.expander(f["title"]):
            st.markdown(
                f"<span style='background:#1a1a1a; color:{TEXT_SECONDARY}; padding:3px 10px; "
                f"border-radius:10px; font-size:0.7rem; letter-spacing:0.05em; font-weight:600;'>"
                f"{f['stage']}</span>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<div style='margin-top:14px; line-height:1.5;'>{f['what']}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(f"**Threshold:** `{f['threshold']}`")
            if f.get("example"):
                st.markdown(
                    f"<div style='margin-top:8px; font-style:italic; color:{TEXT_SECONDARY};'>"
                    f"{f['example']}</div>",
                    unsafe_allow_html=True,
                )
            if f.get("note"):
                st.markdown(
                    f"<div style='margin-top:8px; color:{ACCENT};'>{f['note']}</div>",
                    unsafe_allow_html=True,
                )


# ── Page 4: Compare ──────────────────────────────────────────────────────
def page_compare(df):
    st.markdown(
        "<div style='font-size:1.9rem; font-weight:700;'>COMPARE SESSIONS</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<div style='color:{TEXT_SECONDARY}; margin-bottom:16px;'>"
        "Select two sessions to compare side by side</div>",
        unsafe_allow_html=True,
    )

    options, labels = session_options(df)
    default_left = "0c54a47b_t010" if "0c54a47b_t010" in options else options[0]
    default_right = "fcaf46ee_t001" if "fcaf46ee_t001" in options else options[-1]

    col_left, col_vs, col_right = st.columns([5, 1, 5])
    with col_left:
        session_left = st.selectbox(
            "Session A",
            options,
            index=options.index(default_left),
            format_func=lambda sid: labels[sid],
            key="compare_left",
        )
    with col_vs:
        st.markdown(
            f"<div style='text-align:center; font-size:1.8rem; font-weight:800; "
            f"color:{TEXT_SECONDARY}; margin-top:30px;'>VS</div>",
            unsafe_allow_html=True,
        )
    with col_right:
        session_right = st.selectbox(
            "Session B",
            options,
            index=options.index(default_right),
            format_func=lambda sid: labels[sid],
            key="compare_right",
        )

    row_left = df[df["session_id"] == session_left].iloc[0]
    row_right = df[df["session_id"] == session_right].iloc[0]

    c1, c2 = st.columns(2)
    for col, row, color in [(c1, row_left, ACCENT), (c2, row_right, ACCENT_LIGHT)]:
        with col:
            meta = load_meta(row["session_id"])
            job = meta.get("job", "—")

            st.markdown(
                f"<div style='font-size:1.4rem; font-weight:700;'>{row['label']}</div>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"<span style='background:#1a1a1a; color:{color}; padding:3px 10px; "
                f"border-radius:10px; font-size:0.75rem; font-weight:600;'>{job}</span>",
                unsafe_allow_html=True,
            )
            st.markdown("<br>", unsafe_allow_html=True)

            m1, m2, m3 = st.columns(3)
            m1.metric("Raw", f"{row['total_raw']:,}")
            m2.metric("Final", f"{row['final']:,}")
            m3.metric("Removed%", f"{row['pct_removed']:.2f}%")

            fig = stage_bar_chart(row, color=color, height=260)
            st.plotly_chart(fig, width="stretch", theme=None)

            st.markdown(
                f"<div style='color:{TEXT_SECONDARY}; font-size:0.85rem;'>"
                f"Tracks: <span style='color:{TEXT_PRIMARY}; font-weight:600;'>"
                f"{row['track_count']}</span> &nbsp;|&nbsp; Longest track: "
                f"<span style='color:{TEXT_PRIMARY}; font-weight:600;'>"
                f"{row['longest_track']}</span> frames</div>",
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        "<div class='vg-section-title'>SIDE-BY-SIDE STAGE COMPARISON</div>",
        unsafe_allow_html=True,
    )

    fig = go.Figure()
    fig.add_bar(name=row_left["label"], x=STAGE_NAMES, y=stage_values(row_left), marker_color=ACCENT)
    fig.add_bar(
        name=row_right["label"], x=STAGE_NAMES, y=stage_values(row_right), marker_color=ACCENT_LIGHT
    )
    layout = plotly_layout(height=420)
    layout["barmode"] = "group"
    layout["legend"] = dict(font=dict(color=TEXT_SECONDARY), bgcolor="rgba(0,0,0,0)")
    fig.update_layout(**layout)
    st.plotly_chart(fig, width="stretch", theme=None)


# ── Main ─────────────────────────────────────────────────────────────────
def main():
    df, aggregate = load_results()
    page, sidebar_session = render_sidebar(df)

    if page == "🏠 Overview":
        page_overview(df, aggregate)
    elif page == "🔍 Session Explorer":
        page_explorer(df, sidebar_session)
    elif page == "⚙️ Pipeline":
        page_pipeline()
    elif page == "⚖️ Compare":
        page_compare(df)


if __name__ == "__main__":
    main()
