"""Streamlit Dashboard for the Offline Multimodal Attendance & Engagement Agent."""

from __future__ import annotations

import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.audio.processor import LiveMicrophoneMonitor
from src.core.session_manager import ClassroomSessionOrchestrator
from src.models import AudioSnapshot, SuggestionPriority

st.set_page_config(
    page_title="Multimodal Attendance & Engagement Agent",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Page spacing & typography */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }

    /* Hero header */
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #111827 55%, #064E3B 100%);
        border: 1px solid rgba(16, 185, 129, 0.28);
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 16px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 800;
        color: #F8FAFC;
        margin: 0 0 4px 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.92rem;
        color: #94A3B8;
        margin: 0;
    }
    .privacy-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 14px;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.14);
        color: #34D399;
        font-size: 0.78rem;
        font-weight: 700;
        border: 1px solid rgba(52, 211, 153, 0.35);
        letter-spacing: 0.03em;
    }

    /* Scenario feature cards */
    .feature-card {
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-top: 3px solid #38BDF8;
        border-radius: 12px;
        padding: 15px 18px;
        background: linear-gradient(180deg, rgba(30, 41, 59, 0.72) 0%, rgba(15, 23, 42, 0.85) 100%);
        height: 100%;
    }
    .feature-card.green { border-top-color: #10B981; }
    .feature-card.amber { border-top-color: #F59E0B; }
    .feature-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 4px;
    }
    .feature-title {
        font-size: 1.02rem;
        font-weight: 700;
        color: #F1F5F9;
        margin-bottom: 6px;
    }
    .feature-desc {
        font-size: 0.84rem;
        color: #CBD5E1;
        line-height: 1.45;
        margin: 0;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 14px 16px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.18);
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.80rem;
        color: #94A3B8;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.65rem;
        font-weight: 800;
        color: #F8FAFC;
    }

    /* Pill-style tabs */
    div[data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(17, 24, 39, 0.7);
        padding: 6px;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.15);
    }
    button[data-baseweb="tab"] {
        border-radius: 8px !important;
        padding: 8px 16px !important;
        font-weight: 600 !important;
        color: #94A3B8 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: rgba(16, 185, 129, 0.18) !important;
        color: #34D399 !important;
        border: 1px solid rgba(16, 185, 129, 0.35) !important;
    }

    /* Suggestion cards */
    .suggestion-card {
        border-left: 4px solid #38BDF8;
        border-top: 1px solid rgba(148, 163, 184, 0.14);
        border-right: 1px solid rgba(148, 163, 184, 0.14);
        border-bottom: 1px solid rgba(148, 163, 184, 0.14);
        background: rgba(30, 41, 59, 0.72);
        padding: 14px 18px;
        border-radius: 10px;
        margin-bottom: 10px;
    }
    .suggestion-high {
        border-left-color: #EF4444;
        background: rgba(127, 29, 29, 0.22);
    }
    .suggestion-moderate {
        border-left-color: #F59E0B;
        background: rgba(120, 53, 15, 0.22);
    }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.73rem;
        font-weight: 700;
        background: rgba(148, 163, 184, 0.16);
        color: #E2E8F0;
        margin-right: 6px;
    }
    .section-box {
        background: #111827;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_state() -> None:
    if "orchestrator" not in st.session_state:
        st.session_state.orchestrator = ClassroomSessionOrchestrator()
    if "live_running" not in st.session_state:
        st.session_state.live_running = False
    if "last_frame_rgb" not in st.session_state:
        st.session_state.last_frame_rgb = None
    if "mic_status" not in st.session_state:
        st.session_state.mic_status = "Idle"
    if "demo_preloaded" not in st.session_state:
        st.session_state.orchestrator.run_simulated_classroom(
            duration_s=120.0,
            step_s=1.0,
            title="CS-101 Sample Classroom Session",
        )
        st.session_state.demo_preloaded = True


_init_state()
orch: ClassroomSessionOrchestrator = st.session_state.orchestrator


def _apply_sidebar_config() -> tuple[str, int, bool, float, str]:
    with st.sidebar:
        st.markdown(
            '<div class="privacy-pill">● 100% OFFLINE • PRIVACY-FIRST</div>',
            unsafe_allow_html=True,
        )
        st.markdown("### Control Center")
        session_title = st.text_input("Session Title", value="CS-101 Interactive Lecture")
        mode = st.radio(
            "Input Source",
            [
                "Live Webcam + Microphone",
                "Recorded Video / Audio",
                "Simulated Offline Classroom",
            ],
            index=0,
        )

        with st.expander("Attendance & Engagement Rules", expanded=True):
            sustained_s = st.slider(
                "Sustained Presence (s)",
                min_value=2.0,
                max_value=20.0,
                value=float(orch.config.attendance.sustained_presence_seconds),
                step=0.5,
                help="Minimum sustained presence before attendance is confirmed.",
            )
            interval_s = st.slider(
                "Interval Bucket (s)",
                min_value=10,
                max_value=120,
                value=int(orch.config.engagement.interval_seconds),
                step=5,
            )
            blur_faces = st.toggle(
                "Privacy Blur on Faces",
                value=orch.config.privacy.blur_faces_in_ui,
            )

        with st.expander("Hardware & Local LLM", expanded=False):
            camera_idx = int(
                st.number_input("Camera Index", min_value=0, max_value=5, value=0, step=1)
            )
            use_mic = st.toggle("Enable Live Mic VAD", value=True)
            sample_fps = st.slider(
                "Analysis Rate (FPS)", min_value=1.0, max_value=6.0, value=2.5, step=0.5
            )
            ollama_on = st.toggle(
                "Local Ollama Refinement",
                value=orch.config.privacy.ollama_enabled,
                help="Optional localhost-only LLM refinement (http://localhost:11434).",
            )
            if ollama_on:
                orch.config.privacy.ollama_model = st.text_input(
                    "Ollama Model", value=orch.config.privacy.ollama_model
                )

        orch.config.attendance.sustained_presence_seconds = sustained_s
        orch.config.engagement.interval_seconds = interval_s
        orch.config.privacy.blur_faces_in_ui = blur_faces
        orch.config.privacy.ollama_enabled = ollama_on

    return mode, camera_idx, use_mic, sample_fps, session_title


def _render_hero_and_scenarios(orch_ref: ClassroomSessionOrchestrator) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <div>
                <div class="hero-title">🎓 Multimodal Attendance & Engagement Agent</div>
                <p class="hero-sub">
                    Privacy-preserving classroom intelligence fusing offline computer vision,
                    audio signal processing, and assistive teaching analytics.
                </p>
            </div>
            <div style="text-align:right;">
                <div class="privacy-pill">OFFLINE ENGINE • NO RAW BIOMETRICS STORED</div>
                <div style="font-size:0.78rem; color:#94A3B8; margin-top:4px;">
                    Active Session: <strong style="color:#E2E8F0;">{orch_ref.metadata.title}</strong>
                    ({orch_ref.metadata.source_mode})
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="feature-card green">
                <div class="feature-kicker">Scenario 1</div>
                <div class="feature-title">Automated Sustained Attendance</div>
                <p class="feature-desc">
                    Tracks participants across frames and confirms attendance only after
                    <strong>sustained presence</strong>, filtering single-frame walk-bys.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-kicker">Scenario 2</div>
                <div class="feature-title">Multimodal Engagement Dynamics</div>
                <p class="feature-desc">
                    Fuses <strong>head pose focus</strong>, <strong>ROI motion</strong>,
                    <strong>inactivity</strong>, and <strong>audio VAD</strong> to surface drops, peaks, and pacing.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="feature-card amber">
                <div class="feature-kicker">Scenario 3</div>
                <div class="feature-title">AI Teaching Suggestions</div>
                <p class="feature-desc">
                    Generates context-aware, non-enforcing pedagogical prompts backed by
                    live multimodal evidence and instructor feedback.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_kpis(orch_ref: ClassroomSessionOrchestrator) -> None:
    counts = orch_ref.attendance.counts()
    history = orch_ref.engagement.class_history
    latest_eng = history[-1].engagement_score if history else 0.0
    avg_eng = (
        sum(h.engagement_score for h in history) / len(history) if history else 0.0
    )
    pending_sugs = sum(1 for s in orch_ref.agent.suggestions if s.status == "Pending")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Confirmed Present", counts["confirmed_present"])
    c2.metric("Verifying Presence", counts["verifying"])
    c3.metric("Transient Filtered", counts["transient_ignored"])
    c4.metric("Avg Engagement", f"{avg_eng:.1f}%", delta=f"Latest {latest_eng:.1f}%")
    c5.metric("AI Insights", len(orch_ref.agent.suggestions), delta=f"{pending_sugs} pending")


def _format_status(status: str) -> str:
    mapping = {
        "Present": "🟢 Present",
        "Verifying": "🟡 Verifying",
        "Transient": "⚪ Transient",
        "Departed": "🟠 Departed",
    }
    return mapping.get(status, status)


def _format_event(tag: str) -> str:
    mapping = {
        "Interaction Peak": "🟢 Interaction Peak",
        "Attention Drop": "🔴 Attention Drop",
        "Pacing Warning": "🟠 Pacing Warning",
        "Normal": "🔵 Normal",
    }
    return mapping.get(tag, tag)


def _build_timeline_figure(history) -> go.Figure:
    df_hist = pd.DataFrame(
        [
            {
                "Time (s)": h.timestamp_s,
                "Engagement (%)": h.engagement_score,
                "Head Pose (%)": round(h.avg_head_pose * 100.0, 1),
                "Movement (%)": round(h.avg_movement * 100.0, 1),
                "Audio Activity (%)": round(h.audio_activity * 100.0, 1),
            }
            for h in history
        ]
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_hist["Time (s)"],
            y=df_hist["Engagement (%)"],
            mode="lines+markers",
            name="Fused Engagement",
            line=dict(color="#10B981", width=3),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_hist["Time (s)"],
            y=df_hist["Head Pose (%)"],
            mode="lines",
            name="Head Pose Focus",
            line=dict(color="#38BDF8", width=2, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_hist["Time (s)"],
            y=df_hist["Movement (%)"],
            mode="lines",
            name="Movement",
            line=dict(color="#A78BFA", width=1.8, dash="dashdot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_hist["Time (s)"],
            y=df_hist["Audio Activity (%)"],
            mode="lines",
            name="Audio VAD",
            line=dict(color="#F59E0B", width=2, dash="dash"),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17, 24, 39, 0.85)",
        plot_bgcolor="rgba(11, 17, 32, 0.75)",
        title=dict(text="Multimodal Engagement & Signal Timeline", font=dict(size=15)),
        xaxis_title="Session Time (s)",
        yaxis_title="Score (%)",
        yaxis=dict(range=[0, 105], gridcolor="rgba(148,163,184,0.12)"),
        xaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
        height=340,
        margin=dict(l=20, r=20, t=50, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _build_interval_bar(intervals) -> go.Figure:
    df_iv = pd.DataFrame(
        [
            {
                "Interval": iv.label,
                "Avg Engagement": iv.avg_engagement,
                "Detected Event": iv.event_tag,
                "Trend Delta": iv.trend_delta,
                "Speech Ratio": iv.speech_ratio,
            }
            for iv in intervals
        ]
    )
    bar_fig = px.bar(
        df_iv,
        x="Interval",
        y="Avg Engagement",
        color="Detected Event",
        hover_data=["Trend Delta", "Speech Ratio"],
        color_discrete_map={
            "Normal": "#38BDF8",
            "Interaction Peak": "#10B981",
            "Attention Drop": "#EF4444",
            "Pacing Warning": "#F59E0B",
        },
        title="Interval Dynamics (Drops, Peaks & Pacing)",
    )
    bar_fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(17, 24, 39, 0.85)",
        plot_bgcolor="rgba(11, 17, 32, 0.75)",
        yaxis=dict(range=[0, 105], gridcolor="rgba(148,163,184,0.12)"),
        height=295,
        margin=dict(l=15, r=15, t=45, b=20),
    )
    return bar_fig


def _render_overview_tab(orch_ref: ClassroomSessionOrchestrator) -> None:
    history = orch_ref.engagement.class_history
    records = orch_ref.attendance.get_records(include_transient=True)
    intervals = orch_ref.engagement.compute_intervals()
    suggestions = orch_ref.agent.suggestions

    if not history and not records:
        st.info(
            "Start a live session, analyze a recorded video, or run a simulation to populate all features."
        )
        return

    col_left, col_right = st.columns([1.35, 1.0], gap="large")

    with col_left:
        if history:
            st.plotly_chart(
                _build_timeline_figure(history),
                width="stretch",
                key="overview_timeline_chart",
            )
        if intervals:
            st.plotly_chart(
                _build_interval_bar(intervals),
                width="stretch",
                key="overview_interval_bar",
            )

    with col_right:
        st.markdown("#### Sustained-Presence Attendance")
        if records:
            att_df = pd.DataFrame(
                [
                    {
                        "ID": r.participant_id,
                        "Label": r.display_label,
                        "Status": _format_status(r.status.value),
                        "Confirmed": r.confirmed_at_wall or "-",
                        "Presence (s)": r.cumulative_presence_s,
                    }
                    for r in records
                ]
            )
            st.dataframe(att_df, width="stretch", hide_index=True, height=220)
        else:
            st.caption("No participants detected yet.")

        st.markdown("#### Latest AI Teaching Suggestions")
        if suggestions:
            for sug in reversed(suggestions[-3:]):
                css_cls = "suggestion-card"
                if sug.priority == SuggestionPriority.HIGH:
                    css_cls += " suggestion-high"
                elif sug.priority == SuggestionPriority.MODERATE:
                    css_cls += " suggestion-moderate"
                st.markdown(
                    f"""
                    <div class="{css_cls}">
                        <div style="margin-bottom:4px;">
                            <span class="badge">{sug.priority.value}</span>
                            <span class="badge">{sug.category}</span>
                            <strong style="color:#F8FAFC;">{sug.title}</strong>
                            <span style="color:#94A3B8; font-size:0.8rem;"> • {sug.timestamp_s}s</span>
                        </div>
                        <p style="margin:4px 0 4px 0; font-size:0.86rem; color:#E2E8F0;">{sug.recommendation}</p>
                        <small style="color:#94A3B8;">{sug.rationale}</small>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.caption("Suggestions appear automatically when engagement shifts are detected.")


def _render_attendance_tab(orch_ref: ClassroomSessionOrchestrator) -> None:
    st.markdown("### Scenario 1: Automated Sustained-Presence Attendance Logs")
    records = orch_ref.attendance.get_records(include_transient=True)

    if not records:
        st.info(
            "No participants tracked yet. Start a live session, upload a recording, or run the simulated classroom demo."
        )
        return

    rows = [
        {
            "Participant ID": r.participant_id,
            "Display Label": r.display_label,
            "Status": _format_status(r.status.value),
            "First Seen": r.first_seen_wall,
            "Confirmed At": r.confirmed_at_wall or "Not Confirmed",
            "Last Seen": r.last_seen_wall,
            "Presence (s)": r.cumulative_presence_s,
            "Consistency": f"{r.presence_ratio * 100:.0f}%",
        }
        for r in records
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    col_a, col_b, col_c = st.columns([2, 1, 1])
    with col_a:
        with st.expander("Assign Optional Local Session Label"):
            pid_choices = [r.participant_id for r in records]
            sel_pid = st.selectbox("Select Participant ID", pid_choices)
            new_name = st.text_input("Session Label (stored locally only)", value="")
            if st.button("Update Label") and new_name.strip():
                orch_ref.attendance.rename_participant(sel_pid, new_name)
                st.success(f"Updated {sel_pid} -> {new_name.strip()}")
                st.rerun()
    with col_b:
        st.download_button(
            "Download Attendance CSV",
            data=orch_ref.export_attendance_csv(),
            file_name=f"{orch_ref.metadata.session_id}_attendance.csv",
            mime="text/csv",
            width="stretch",
        )
    with col_c:
        st.download_button(
            "Export Session JSON",
            data=orch_ref.export_session_json(),
            file_name=f"{orch_ref.metadata.session_id}_report.json",
            mime="application/json",
            width="stretch",
        )


def _render_engagement_tab(orch_ref: ClassroomSessionOrchestrator) -> None:
    st.markdown("### Scenario 2: Multimodal Engagement & Session Dynamics")
    history = orch_ref.engagement.class_history
    if not history:
        st.info("Engagement trends will appear once frames/ticks are processed.")
        return

    st.plotly_chart(
        _build_timeline_figure(history),
        width="stretch",
        key="engagement_tab_timeline",
    )

    intervals = orch_ref.engagement.compute_intervals()
    if intervals:
        st.markdown("#### Interval Breakdown (Attention Drops, Peaks & Pacing)")
        df_iv = pd.DataFrame(
            [
                {
                    "Interval": iv.label,
                    "Avg Engagement": iv.avg_engagement,
                    "Trend Delta": iv.trend_delta,
                    "Head Pose": iv.avg_head_pose,
                    "Avg Inactivity (s)": iv.avg_inactivity_s,
                    "Speech Ratio": iv.speech_ratio,
                    "Event": _format_event(iv.event_tag),
                }
                for iv in intervals
            ]
        )
        col_chart, col_tbl = st.columns([1.15, 1.35], gap="large")
        with col_chart:
            st.plotly_chart(
                _build_interval_bar(intervals),
                width="stretch",
                key="engagement_tab_bar",
            )
        with col_tbl:
            st.dataframe(df_iv, width="stretch", hide_index=True)

    analytics = orch_ref.engagement.compute_participant_analytics(
        orch_ref.attendance.get_records(include_transient=False)
    )
    if analytics:
        st.markdown("#### Student / Participant Session Analytics")
        df_part = pd.DataFrame(
            [
                {
                    "ID": a.participant_id,
                    "Label": a.display_label,
                    "Attendance": _format_status(a.attendance_status),
                    "Presence (s)": a.cumulative_presence_s,
                    "Avg Engagement (%)": a.avg_engagement,
                    "Peak Engagement (%)": a.peak_engagement,
                    "Avg Head Pose": a.avg_head_pose,
                    "Max Inactivity (s)": a.max_inactivity_s,
                    "Dominant State": a.dominant_state,
                }
                for a in analytics
            ]
        )
        st.dataframe(df_part, width="stretch", hide_index=True)


def _render_suggestions_tab(orch_ref: ClassroomSessionOrchestrator) -> None:
    st.markdown("### Scenario 3: AI-Driven Context-Aware Teaching Suggestions")
    st.caption(
        "Assistive decision-support only — suggestions highlight observed classroom dynamics "
        "and never enforce instructional decisions."
    )

    suggestions = orch_ref.agent.suggestions
    if not suggestions:
        st.info(
            "No teaching suggestions triggered yet. As session dynamics evolve, context-aware recommendations will appear here."
        )
        return

    for sug in reversed(suggestions):
        css_cls = "suggestion-card"
        if sug.priority == SuggestionPriority.HIGH:
            css_cls += " suggestion-high"
        elif sug.priority == SuggestionPriority.MODERATE:
            css_cls += " suggestion-moderate"

        with st.container():
            st.markdown(
                f"""
                <div class="{css_cls}">
                    <div style="margin-bottom:6px;">
                        <span class="badge">{sug.priority.value}</span>
                        <span class="badge">{sug.category}</span>
                        <span class="badge">{sug.status}</span>
                        <strong style="color:#F8FAFC; font-size:1.0rem;">{sug.title}</strong>
                        <span style="color:#94A3B8; font-size:0.82rem;"> • {sug.wall_time} ({sug.timestamp_s}s)</span>
                    </div>
                    <p style="margin:6px 0; color:#E2E8F0; font-size:0.92rem;">{sug.recommendation}</p>
                    <small style="color:#94A3B8;">
                        <strong>Rationale:</strong> {sug.rationale} | <strong>Source:</strong> {sug.source}
                    </small>
                </div>
                """,
                unsafe_allow_html=True,
            )
            c1, c2, c3 = st.columns([3, 1, 1])
            with c1:
                st.caption(f"Triggering Evidence: {sug.evidence}")
            with c2:
                if st.button("Helpful", key=f"help_{sug.suggestion_id}", width="stretch"):
                    orch_ref.agent.update_feedback(sug.suggestion_id, "Helpful")
                    orch_ref.finalize_and_save()
                    st.rerun()
            with c3:
                if st.button("Dismiss", key=f"dis_{sug.suggestion_id}", width="stretch"):
                    orch_ref.agent.update_feedback(sug.suggestion_id, "Dismissed")
                    orch_ref.finalize_and_save()
                    st.rerun()


def _render_history_tab(orch_ref: ClassroomSessionOrchestrator) -> None:
    st.markdown("### Offline Session Archive (Local SQLite)")
    sessions = orch_ref.db.list_sessions()
    if not sessions:
        st.info("No archived sessions saved in data/smartbridge.db yet.")
        return

    df_ses = pd.DataFrame(sessions)
    st.dataframe(df_ses, width="stretch", hide_index=True)

    sel_id = st.selectbox(
        "Inspect Archived Session",
        options=[s["session_id"] for s in sessions],
        format_func=lambda sid: next(
            (
                f"{s['title']} ({s['started_at']}) [{s['source_mode']}]"
                for s in sessions
                if s["session_id"] == sid
            ),
            sid,
        ),
    )
    if sel_id:
        bundle = orch_ref.db.load_session_bundle(sel_id)
        if bundle:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Archived Attendance**")
                st.dataframe(pd.DataFrame(bundle["attendance"]), width="stretch", hide_index=True)
            with c2:
                st.markdown("**Archived Intervals**")
                st.dataframe(pd.DataFrame(bundle["intervals"]), width="stretch", hide_index=True)
            st.markdown("**Archived Suggestions**")
            st.dataframe(pd.DataFrame(bundle["suggestions"]), width="stretch", hide_index=True)


def _run_live_mode(
    orch_ref: ClassroomSessionOrchestrator,
    camera_idx: int,
    use_mic: bool,
    sample_fps: float,
    session_title: str,
) -> None:
    with st.container(border=True):
        col_ctrl1, col_ctrl2, col_ctrl3, col_status = st.columns([1.1, 1.1, 1.1, 2.7])
        start_clicked = col_ctrl1.button(
            "▶ Start Live Session",
            type="primary",
            disabled=st.session_state.live_running,
            width="stretch",
        )
        stop_clicked = col_ctrl2.button(
            "⏹ Stop & Save",
            disabled=not st.session_state.live_running,
            width="stretch",
        )
        demo_clicked = col_ctrl3.button(
            "↻ Reload Sample Demo",
            disabled=st.session_state.live_running,
            width="stretch",
        )

        if stop_clicked:
            st.session_state.live_running = False
            orch_ref.finalize_and_save()
            col_status.success("Live session stopped and saved offline.")

        if demo_clicked:
            orch_ref.run_simulated_classroom(
                duration_s=120.0, step_s=1.0, title=f"{session_title} (Sample Demo)"
            )
            col_status.success("Sample classroom session loaded into all views below.")

        if start_clicked:
            orch_ref.reset_session(title=session_title, source_mode="Live Webcam + Mic")
            st.session_state.live_running = True
            st.rerun()

        if not st.session_state.live_running:
            col_status.info(
                "Ready for live webcam & mic capture — or explore the preloaded sample session below."
            )

    if not st.session_state.live_running:
        if st.session_state.last_frame_rgb is not None:
            st.image(
                st.session_state.last_frame_rgb,
                caption="Last Captured Live Frame",
                width="stretch",
            )
        return

    col_cam, col_live_panel = st.columns([1.25, 1.0], gap="large")
    with col_cam:
        video_slot = st.empty()
        signals_slot = st.empty()
    with col_live_panel:
        live_kpis_slot = st.empty()
        live_att_slot = st.empty()
        live_chart_slot = st.empty()
        live_sug_slot = st.empty()

    cap = (
        cv2.VideoCapture(camera_idx, cv2.CAP_DSHOW)
        if hasattr(cv2, "CAP_DSHOW")
        else cv2.VideoCapture(camera_idx)
    )
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(camera_idx)
    if not cap.isOpened():
        st.session_state.live_running = False
        st.error(
            f"Could not open webcam at index {camera_idx}. "
            "Verify camera permissions/hardware or switch to Recorded Video / Simulated Classroom mode."
        )
        return

    mic = LiveMicrophoneMonitor(orch_ref.config.audio) if use_mic else None
    mic_ok = mic.start() if mic else False
    st.session_state.mic_status = (
        "Microphone active (offline VAD)"
        if mic_ok
        else (f"Mic fallback ({mic.last_error})" if mic else "Microphone disabled")
    )
    col_status.info(f"Live capture active • {st.session_state.mic_status}")

    start_mono = time.monotonic()
    interval_sleep = 1.0 / max(1.0, sample_fps)

    try:
        while st.session_state.live_running:
            ok, frame = cap.read()
            if not ok:
                st.warning("Camera frame read failed; stopping live capture.")
                st.session_state.live_running = False
                break

            ts = round(time.monotonic() - start_mono, 2)
            wall = datetime.now().strftime("%H:%M:%S")

            if mic_ok and mic is not None:
                audio_snap = mic.read_snapshot(ts)
            else:
                audio_snap = AudioSnapshot(
                    timestamp_s=ts,
                    rms_energy=0.0,
                    zcr=0.0,
                    speech_band_ratio=0.0,
                    voice_active=False,
                    activity_score=0.1,
                    interaction_label="Mic Off",
                )

            annotated, tick, _ = orch_ref.process_frame_step(
                frame_bgr=frame,
                audio_snapshot=audio_snap,
                timestamp_s=ts,
                wall_time=wall,
            )
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            st.session_state.last_frame_rgb = rgb
            video_slot.image(
                rgb,
                caption=f"Privacy-Preserving Live Feed ({wall})",
                width="stretch",
            )

            with signals_slot.container(border=True):
                st.markdown("**Live Multimodal Signals**")
                s1, s2 = st.columns(2)
                with s1:
                    st.progress(
                        min(1.0, max(0.0, tick.avg_head_pose)),
                        text=f"Head Pose Focus: {tick.avg_head_pose * 100:.0f}%",
                    )
                    st.progress(
                        min(1.0, max(0.0, tick.avg_movement)),
                        text=f"Movement Activity: {tick.avg_movement * 100:.0f}%",
                    )
                with s2:
                    st.progress(
                        min(1.0, max(0.0, tick.audio_activity)),
                        text=f"Audio ({tick.audio_label}): {tick.audio_activity * 100:.0f}%",
                    )
                    inact_norm = min(1.0, tick.avg_inactivity_s / 20.0)
                    st.progress(
                        inact_norm,
                        text=f"Avg Inactivity: {tick.avg_inactivity_s:.1f}s",
                    )

            counts = orch_ref.attendance.counts()
            with live_kpis_slot.container():
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Present", counts["confirmed_present"])
                m2.metric("Verifying", counts["verifying"])
                m3.metric("Transient", counts["transient_ignored"])
                m4.metric("Engagement", f"{tick.engagement_score:.0f}%")

            records = orch_ref.attendance.get_records(include_transient=True)
            with live_att_slot.container(border=True):
                st.markdown("**Live Attendance Roster**")
                if records:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "ID": r.participant_id,
                                    "Status": _format_status(r.status.value),
                                    "Presence (s)": r.cumulative_presence_s,
                                    "Confirmed": r.confirmed_at_wall or "Verifying...",
                                }
                                for r in records
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                        height=150,
                    )
                else:
                    st.caption("Waiting for participants in frame...")

            recent_hist = orch_ref.engagement.class_history[-40:]
            if len(recent_hist) >= 2:
                live_chart_slot.line_chart(
                    pd.DataFrame(
                        {
                            "Engagement %": [h.engagement_score for h in recent_hist],
                            "Head Pose %": [round(h.avg_head_pose * 100, 1) for h in recent_hist],
                            "Audio %": [round(h.audio_activity * 100, 1) for h in recent_hist],
                        }
                    ),
                    height=170,
                )

            with live_sug_slot.container():
                st.markdown("**Live AI Teaching Suggestions**")
                if orch_ref.agent.suggestions:
                    latest_sug = orch_ref.agent.suggestions[-1]
                    st.info(
                        f"**[{latest_sug.priority.value}] {latest_sug.title}** — {latest_sug.recommendation}"
                    )
                else:
                    st.caption("Monitoring session dynamics for pedagogical insights...")

            time.sleep(interval_sleep)
    finally:
        cap.release()
        if mic is not None:
            mic.stop()
        orch_ref.finalize_and_save()


def _run_recorded_mode(
    orch_ref: ClassroomSessionOrchestrator,
    sample_fps: float,
    session_title: str,
) -> None:
    with st.container(border=True):
        c1, c2 = st.columns(2)
        video_file = c1.file_uploader(
            "Upload Classroom Video (.mp4, .avi, .mov, .mkv)",
            type=["mp4", "avi", "mov", "mkv"],
        )
        wav_file = c2.file_uploader(
            "Optional Synchronized Audio (.wav)",
            type=["wav"],
        )

        if video_file is not None and st.button(
            "Analyze Recorded Session Offline", type="primary"
        ):
            with tempfile.TemporaryDirectory() as tmpdir:
                v_path = Path(tmpdir) / video_file.name
                v_path.write_bytes(video_file.read())

                a_path: Optional[str] = None
                if wav_file is not None:
                    w_path = Path(tmpdir) / wav_file.name
                    w_path.write_bytes(wav_file.read())
                    a_path = str(w_path)

                prog = st.progress(0.0, text="Processing recorded feed offline...")
                preview = st.empty()

                def _cb(frac: float, annotated_frame):
                    prog.progress(
                        min(1.0, max(0.0, frac)),
                        text=f"Processing offline... {frac * 100:.0f}%",
                    )
                    if annotated_frame is not None:
                        rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                        st.session_state.last_frame_rgb = rgb
                        preview.image(rgb, caption="Latest Processed Frame", width="stretch")

                orch_ref.process_recorded_video(
                    video_path=str(v_path),
                    wav_path=a_path,
                    sample_fps=sample_fps,
                    title=session_title,
                    progress_cb=_cb,
                )
                prog.empty()
                st.success("Recorded session analyzed and saved to local SQLite archive!")


def _run_simulated_mode(
    orch_ref: ClassroomSessionOrchestrator, session_title: str
) -> None:
    with st.container(border=True):
        st.info(
            "Simulated mode runs a deterministic multi-phase classroom scenario offline "
            "(4 participants, 1 transient walk-by filtered out, Q&A interaction peak, pacing warning, "
            "and attention drop recovery)."
        )
        dur = st.slider(
            "Simulation Duration (seconds)", min_value=45, max_value=180, value=120, step=15
        )
        if st.button("Run Offline Classroom Simulation", type="primary"):
            orch_ref.run_simulated_classroom(
                duration_s=float(dur), step_s=1.0, title=session_title
            )
            st.success("Simulated classroom session completed and saved locally!")


def main() -> None:
    mode, camera_idx, use_mic, sample_fps, session_title = _apply_sidebar_config()

    _render_hero_and_scenarios(orch)
    st.write("")

    if mode == "Live Webcam + Microphone":
        _run_live_mode(orch, camera_idx, use_mic, sample_fps, session_title)
    elif mode == "Recorded Video / Audio":
        _run_recorded_mode(orch, sample_fps, session_title)
    else:
        _run_simulated_mode(orch, session_title)

    st.write("")
    _render_kpis(orch)
    st.write("")

    tab_all, tab_att, tab_eng, tab_sug, tab_hist = st.tabs(
        [
            "📊 All Features Overview",
            "🪪 Attendance Logs",
            "📈 Engagement & Analytics",
            "💡 AI Teaching Suggestions",
            "🗂️ Offline Archive",
        ]
    )
    with tab_all:
        _render_overview_tab(orch)
    with tab_att:
        _render_attendance_tab(orch)
    with tab_eng:
        _render_engagement_tab(orch)
    with tab_sug:
        _render_suggestions_tab(orch)
    with tab_hist:
        _render_history_tab(orch)


if __name__ == "__main__":
    main()
