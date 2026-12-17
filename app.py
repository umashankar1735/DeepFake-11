from __future__ import annotations

import html
from pathlib import Path
import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from detector import (
    BASE_DIR,
    analyze_image_bytes,
    analyze_video_bytes,
    get_engine_status,
)

st.set_page_config(
    page_title="DeepFakeDetect++ — Forensic Media Authenticity",
    page_icon="🛡️",
    layout="wide",
)

_e = html.escape
FRAMES_DIR = BASE_DIR / "extracted_frames"
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def _card_container():
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def _safe_dataframe(df):
    try:
        st.dataframe(df, use_container_width=True, hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True)


def _safe_image(img, caption=""):
    try:
        st.image(img, caption=caption, use_container_width=True)
    except TypeError:
        st.image(img, caption=caption, use_column_width=True)


def _inject_styles():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }
        .block-container {
            padding-top: 3.75rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1280px !important;
        }
        button[kind="primary"], [data-testid="baseButton-primary"] {
            background: linear-gradient(135deg, #e11d48 0%, #be123c 100%) !important;
            border: 1px solid #e11d48 !important;
            color: #ffffff !important;
            font-weight: 700 !important;
            border-radius: 10px !important;
            box-shadow: 0 4px 12px rgba(225, 29, 72, 0.25) !important;
        }
        [data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 16px !important;
            border-color: rgba(148, 163, 184, 0.2) !important;
            background: rgba(17, 24, 39, 0.65) !important;
        }
        .df-header {
            display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
            gap: 14px; padding: 16px 20px; margin-top: 4px; margin-bottom: 14px;
            border-radius: 16px; border: 1px solid rgba(225, 29, 72, 0.28);
            background: linear-gradient(135deg, rgba(225, 29, 72, 0.12) 0%, rgba(17, 24, 39, 0.92) 60%, rgba(37, 99, 235, 0.1) 100%);
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.28);
        }
        .df-brand { display: flex; align-items: center; gap: 13px; }
        .df-logo {
            width: 46px; height: 46px; border-radius: 12px;
            background: linear-gradient(135deg, #e11d48 0%, #f43f5e 100%);
            color: #ffffff; display: flex; align-items: center; justify-content: center;
            font-size: 22px; flex-shrink: 0;
            box-shadow: 0 4px 14px rgba(225, 29, 72, 0.35);
        }
        .df-title-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
        .df-title {
            font-size: 1.35rem; font-weight: 800; letter-spacing: 0.01em;
            margin: 0 !important; padding: 0 !important; line-height: 1.15 !important; color: #f8fafc;
        }
        .df-badge {
            display: inline-flex; align-items: center; padding: 3px 10px; border-radius: 999px;
            font-size: 11px; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase;
            background: rgba(225, 29, 72, 0.18); color: #fda4af; border: 1px solid rgba(244, 63, 94, 0.4);
        }
        .df-subtitle { font-size: 0.82rem; color: #cbd5e1; margin: 4px 0 0 0 !important; }
        .df-pills { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
        .df-pill {
            display: inline-flex; align-items: center; gap: 6px; padding: 5px 11px;
            border-radius: 10px; font-size: 12px; font-weight: 600; color: #e2e8f0;
            border: 1px solid rgba(148, 163, 184, 0.25); background: rgba(15, 23, 42, 0.65);
            white-space: nowrap;
        }
        .df-step-grid {
            display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px; margin-bottom: 16px; align-items: stretch;
        }
        .df-step-card {
            border: 1px solid rgba(148, 163, 184, 0.2); border-radius: 15px; padding: 13px 15px;
            background: rgba(17, 24, 39, 0.72);
            display: flex; flex-direction: column; justify-content: space-between; min-height: 106px;
        }
        .acc-rose { border-top: 4px solid #e11d48; }
        .acc-blue { border-top: 4px solid #3b82f6; }
        .acc-amber { border-top: 4px solid #f59e0b; }
        .acc-emerald { border-top: 4px solid #10b981; }
        .df-step-k {
            font-size: 10.5px; font-weight: 700; letter-spacing: 0.06em;
            text-transform: uppercase; color: #94a3b8; margin-bottom: 4px;
        }
        .df-step-v { font-size: 0.96rem; font-weight: 700; color: #f8fafc; margin-bottom: 6px; }
        .df-step-s { font-size: 11.5px; color: #cbd5e1; opacity: 0.88; }
        .df-verdict-box {
            border-radius: 16px; padding: 18px 20px; margin-bottom: 14px;
            display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 16px;
        }
        .df-verdict-fake {
            border: 1px solid rgba(244, 63, 94, 0.48);
            background: linear-gradient(135deg, rgba(225, 29, 72, 0.18) 0%, rgba(17, 24, 39, 0.95) 100%);
        }
        .df-verdict-real {
            border: 1px solid rgba(16, 185, 129, 0.48);
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.16) 0%, rgba(17, 24, 39, 0.95) 100%);
        }
        .df-verdict-warn {
            border: 1px solid rgba(245, 158, 11, 0.48);
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.16) 0%, rgba(17, 24, 39, 0.95) 100%);
        }
        .df-v-title { font-size: 1.5rem; font-weight: 800; letter-spacing: 0.02em; margin: 0; }
        .df-v-sub { font-size: 0.85rem; color: #cbd5e1; margin-top: 4px; }
        .df-v-nums { display: flex; gap: 14px; flex-wrap: wrap; }
        .df-metric-chip {
            border: 1px solid rgba(148, 163, 184, 0.25); border-radius: 12px; padding: 9px 14px;
            background: rgba(15, 23, 42, 0.72); min-width: 128px;
        }
        .df-m-k { font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #94a3b8; }
        .df-m-v { font-family: 'JetBrains Mono', monospace; font-size: 1.25rem; font-weight: 700; color: #f8fafc; }
        .df-feat-grid {
            display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 14px; margin-top: 10px; margin-bottom: 12px;
        }
        .df-feat-card {
            border: 1px solid rgba(148, 163, 184, 0.18); border-radius: 14px; padding: 14px 16px;
            background: rgba(17, 24, 39, 0.6);
        }
        @media (max-width: 1024px) {
            .df-step-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
            .df-feat-grid { grid-template-columns: 1fr; }
        }
        @media (max-width: 640px) {
            .df-step-grid { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header(engine_info, sample_count):
    st.markdown(
        (
            '<div class="df-header">'
            '<div class="df-brand">'
            '<div class="df-logo">🛡️</div>'
            '<div>'
            '<div class="df-title-row">'
            '<div class="df-title">DEEP FAKE DETECT++</div>'
            '<span class="df-badge">Team Quantumania</span>'
            '</div>'
            '<p class="df-subtitle">Face-localized ResNet-18 + Error Level &amp; 2D Spectral Forensics · Trained on DFDC / FaceForensics++ samples</p>'
            '</div>'
            '</div>'
            '<div class="df-pills">'
            f'<span class="df-pill">🧠 {_e(engine_info["engine_label"])}</span>'
            f'<span class="df-pill">🎞️ {sample_count} Benchmark Frames</span>'
            '<span class="df-pill">📊 Suspicion Scale 1–100</span>'
            '</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def _render_workflow_cards():
    st.markdown(
        (
            '<div class="df-step-grid">'
            '<div class="df-step-card acc-rose">'
            '<div class="df-step-k">Step 01 · Input</div>'
            '<div class="df-step-v">📤 Upload Photo or Video</div>'
            '<div class="df-step-s">Drop JPG/PNG/MP4 media or test any preloaded DFDC benchmark frame.</div>'
            '</div>'
            '<div class="df-step-card acc-blue">'
            '<div class="df-step-k">Step 02 · Vision</div>'
            '<div class="df-step-v">🎯 Face Localization + CNN</div>'
            '<div class="df-step-s">Detects primary facial region and passes aligned 128×128 crop to ResNet-18.</div>'
            '</div>'
            '<div class="df-step-card acc-amber">'
            '<div class="df-step-k">Step 03 · Forensics</div>'
            '<div class="df-step-v">🔬 ELA &amp; 2D FFT Spectrum</div>'
            '<div class="df-step-s">Inspects JPEG compression residuals, noise variance &amp; frequency artifacts.</div>'
            '</div>'
            '<div class="df-step-card acc-emerald">'
            '<div class="df-step-k">Step 04 · Verdict</div>'
            '<div class="df-step-v">📈 Suspicion Rating (1–100)</div>'
            '<div class="df-step-s">Aggregates frame votes &amp; probabilities into an interpretable authenticity score.</div>'
            '</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def _render_verdict_banner(label, suspicion, confidence, subtitle_text, elapsed_ms, reason_note=""):
    if label == "FAKE":
        cls, color, icon = "df-verdict-fake", "#fb7185", "🚨"
    elif label == "REAL":
        cls, color, icon = "df-verdict-real", "#34d399", "✅"
    else:
        cls, color, icon = "df-verdict-warn", "#fbbf24", "⚠️"
    note_html = (
        f'<div class="df-v-sub" style="margin-top:6px;color:#fde68a;">{_e(reason_note)}</div>'
        if reason_note
        else ""
    )
    st.markdown(
        (
            f'<div class="df-verdict-box {cls}">'
            '<div>'
            f'<div class="df-v-title" style="color:{color};">{icon} Prediction: {_e(label)}</div>'
            f'<div class="df-v-sub">{_e(subtitle_text)} · Analyzed in {elapsed_ms:.0f} ms</div>'
            f'{note_html}'
            '</div>'
            '<div class="df-v-nums">'
            '<div class="df-metric-chip"><div class="df-m-k">Suspicion Rating</div>'
            f'<div class="df-m-v" style="color:{color};">{suspicion} / 100</div></div>'
            '<div class="df-metric-chip"><div class="df-m-k">Confidence</div>'
            f'<div class="df-m-v">{confidence:.1f}%</div></div>'
            '</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def _load_sample_index():
    if not FRAMES_DIR.exists():
        return []
    return sorted(FRAMES_DIR.glob("*.jpg"))


_inject_styles()
engine_info = get_engine_status()
sample_files = _load_sample_index()

with st.sidebar:
    st.header("🛡️ Scanner Settings")
    max_video_frames = st.slider("Video Frame Sample Count", min_value=4, max_value=24, value=10, step=2)
    reveal_truth = st.toggle("Reveal Ground Truth on Benchmark Samples", value=True)
    st.divider()
    st.markdown(
        "**Model Architecture:**\n"
        "- Fine-tuned `ResNet-18` (Face-ROI)\n"
        "- `GradientBoosting` Spectral/ELA Forensic Ensemble\n"
        "- OpenCV Haar Cascade Face Detector"
    )

_render_header(engine_info, len(sample_files))
_render_workflow_cards()

if "df_result" not in st.session_state:
    st.session_state["df_result"] = None
if "df_media_info" not in st.session_state:
    st.session_state["df_media_info"] = {}

with _card_container():
    src_mode = st.radio(
        "Choose Verification Mode",
        ["🎞️ Benchmark Test Frames (DFDC Samples)", "📤 Upload Photo or Video"],
        horizontal=True,
    )

    media_bytes = None
    media_name = ""
    media_is_video = False
    ground_truth = None

    if src_mode.startswith("🎞️"):
        if not sample_files:
            st.warning("No sample frames found in `extracted_frames/`.")
        else:
            fcol1, fcol2 = st.columns([1, 2], gap="medium")
            with fcol1:
                filt = st.selectbox("Filter Sample Pool", ["All Samples", "FAKE Samples Only", "REAL Samples Only"])
                filtered = [
                    p for p in sample_files
                    if filt == "All Samples"
                    or ("FAKE" in filt and "FAKE" in p.name.upper())
                    or ("REAL" in filt and "REAL" in p.name.upper())
                ]
            with fcol2:
                pick = st.selectbox(
                    "Select Frame Sample",
                    filtered,
                    format_func=lambda p: p.name if reveal_truth else f"Sample Clip #{sample_files.index(p) + 1:03d}",
                )
            if pick is not None:
                media_bytes = pick.read_bytes()
                media_name = pick.name
                ground_truth = "FAKE" if "FAKE" in pick.name.upper() else "REAL"
                p_c1, p_c2 = st.columns([1.2, 1.5], gap="medium")
                with p_c1:
                    _safe_image(media_bytes, caption="Selected Benchmark Frame")
                with p_c2:
                    st.caption("Frame ready for Face Localization, ResNet-18 deep classification, Error Level Analysis (ELA), and 2D FFT spectral inspection.")
                    b1, b2 = st.columns(2)
                    run_clicked = b1.button("🔍 Detect Deepfake", type="primary", use_container_width=True)
                    clear_clicked = b2.button("🗑️ Clear Result", use_container_width=True)
                    if clear_clicked:
                        st.session_state["df_result"] = None
                    if run_clicked and media_bytes:
                        with st.spinner("Scanning face ROI, ResNet-18 weights & spectral artifacts..."):
                            t0 = time.perf_counter()
                            res = analyze_image_bytes(media_bytes)
                            res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
                            res["media_type"] = "image"
                            st.session_state["df_result"] = res
                            st.session_state["df_media_info"] = {"name": media_name, "ground_truth": ground_truth}
    else:
        up = st.file_uploader(
            "Add Photos or Video for Forensic Analysis",
            type=["jpg", "jpeg", "png", "webp", "mp4", "mov", "avi", "mkv", "webm"],
        )
        if up is not None:
            media_bytes = up.getvalue()
            media_name = up.name
            ext = Path(media_name).suffix.lower()
            media_is_video = ext in VIDEO_EXTS
            p_c1, p_c2 = st.columns([1.2, 1.5], gap="medium")
            with p_c1:
                if media_is_video:
                    st.video(media_bytes)
                else:
                    _safe_image(media_bytes, caption=media_name)
            with p_c2:
                st.caption(
                    f"Ready to analyze `{media_name}` ({len(media_bytes) / 1024:.1f} KB). Uploaded files are processed ephemerally in memory and never stored permanently."
                )
                b1, b2 = st.columns(2)
                run_clicked = b1.button("🔍 Detect Deepfake", type="primary", use_container_width=True)
                clear_clicked = b2.button("🗑️ Clear Result", use_container_width=True)
                if clear_clicked:
                    st.session_state["df_result"] = None
                if run_clicked:
                    with st.spinner("Running multi-frame ResNet-18 + forensic analysis..."):
                        t0 = time.perf_counter()
                        if media_is_video:
                            res = analyze_video_bytes(media_bytes, suffix=ext, max_frames=max_video_frames)
                            res["media_type"] = "video"
                        else:
                            res = analyze_image_bytes(media_bytes)
                            res["media_type"] = "image"
                        res["elapsed_ms"] = (time.perf_counter() - t0) * 1000.0
                        st.session_state["df_result"] = res
                        st.session_state["df_media_info"] = {"name": media_name, "ground_truth": None}

report = st.session_state.get("df_result")
info = st.session_state.get("df_media_info") or {}

if report:
    if "error" in report:
        st.error(report["error"])
    else:
        is_vid = report.get("media_type") == "video"
        sub_txt = (
            f"Aggregated across {report.get('localized_frames', report['frames_analyzed'])}/{report['frames_analyzed']} face-localized frames ({report['fake_frame_votes']} FAKE / {report['real_frame_votes']} REAL votes)"
            if is_vid
            else f"Primary Face {'Localized' if report['face_detected'] else 'Upper-Portrait Cropped'} · Ensemble Authenticity Check"
        )
        display_frame = report["peak_frame"] if is_vid else report
        reason_note = ""
        if report["label"] == "INCONCLUSIVE":
            reasons = []
            if not display_frame.get("face_detected"):
                reasons.append("no confident frontal face lock")
            if display_frame.get("raw_luma", 110.0) < 65.0:
                reasons.append("dark/low-light exposure")
            if display_frame.get("face_ratio", 0.15) < 0.06 or display_frame.get("min_face_dim", 128) < 68:
                reasons.append("distant/small face region")
            why = ", ".join(reasons) if reasons else "borderline model score"
            reason_note = f"Uncertain call ({why}) — test a closer, well-lit clip for a definitive REAL/FAKE verdict."

        _render_verdict_banner(
            report["label"],
            report["suspicion_score"],
            report["confidence"],
            sub_txt,
            report.get("elapsed_ms", 0.0),
            reason_note=reason_note,
        )

        if info.get("ground_truth") and reveal_truth:
            gt = info["ground_truth"]
            matched = gt == report["label"]
            if matched:
                st.success(f"Ground Truth Verification: Dataset label is **{gt}** — prediction matched (`{info.get('name')}`).")
            else:
                st.warning(f"Dataset Ground Truth is **{gt}** (`{info.get('name')}`). Small validation clips can produce borderline tampering scores.")

        tab_vis, tab_sig, tab_vid = st.tabs([
            "🩻 Face Localization & Forensic Maps",
            "📐 Signal Breakdown",
            "🎞️ Video Frame Timeline",
        ])

        with tab_vis:
            vc1, vc2, vc3, vc4 = st.columns(4, gap="small")
            with vc1:
                _safe_image(display_frame["annotated_rgb"], "Face Bounding Box")
            with vc2:
                _safe_image(display_frame["face_rgb"], "Aligned Face ROI (128×128)")
            with vc3:
                _safe_image(display_frame["ela_rgb"], "Error Level Analysis (ELA)")
            with vc4:
                _safe_image(display_frame["fft_rgb"], "2D FFT Spectral Energy")

        with tab_sig:
            sc1, sc2, sc3, sc4 = st.columns(4)
            rn = display_frame.get("resnet_fake_prob")
            fg = display_frame.get("forensic_fake_prob")
            sc1.metric("ResNet-18 FAKE Prob", f"{rn:.1f}%" if rn is not None else "N/A")
            sc2.metric("Forensic Spectral Prob", f"{fg:.1f}%" if fg is not None else "N/A (Low-Vis Gated)")
            sc3.metric("Laplacian Sharpness", f"{display_frame['metrics']['laplacian_var']}")
            sc4.metric("ELA Residual Mean", f"{display_frame['metrics']['ela_mean']}")

            sc5, sc6, sc7, sc8 = st.columns(4)
            sc5.metric("Raw Face Width", f"{display_frame.get('min_face_dim', 0)} px")
            sc6.metric("Frame Width Ratio", f"{display_frame.get('face_ratio', 0.0) * 100:.1f}%")
            sc7.metric("Face Mean Luma", f"{display_frame.get('raw_luma', 0.0):.1f} / 255")
            sc8.metric("High-Freq FFT Energy", f"{display_frame['metrics']['high_freq_energy']}")

        with tab_vid:
            if is_vid and report.get("frame_timeline"):
                tdf = pd.DataFrame(report["frame_timeline"])
                fig = go.Figure(
                    go.Scatter(
                        x=tdf["Time (s)"],
                        y=tdf["Suspicion (1-100)"],
                        mode="lines+markers",
                        line=dict(color="#e11d48", width=2.5),
                        marker=dict(size=8),
                    )
                )
                fig.add_hline(y=58, line_dash="dash", line_color="#fb7185", annotation_text="FAKE Threshold (58)")
                fig.add_hline(y=45, line_dash="dot", line_color="#34d399", annotation_text="REAL Cutoff (45)")
                fig.update_layout(
                    title="Frame-by-Frame Suspicion Rating Timeline",
                    xaxis_title="Timestamp (seconds)",
                    yaxis=dict(title="Suspicion Rating (1–100)", range=[0, 100]),
                    height=340,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig, use_container_width=True)
                _safe_dataframe(tdf)
            else:
                st.info("Single image analyzed. Upload an MP4/MOV/AVI video clip to inspect the frame-by-frame temporal timeline.")

st.markdown(
    (
        '<div class="df-feat-grid">'
        '<div class="df-feat-card"><strong>⚡ Fast Results</strong><br/>'
        '<span style="font-size:0.84rem;color:#cbd5e1;">Face detection, ResNet-18 inference, and ELA/FFT maps run in milliseconds on single frames or sampled video clips.</span></div>'
        '<div class="df-feat-card"><strong>🖼️ Supports Image &amp; Video</strong><br/>'
        '<span style="font-size:0.84rem;color:#cbd5e1;">Upload photos (JPG, PNG, WEBP) or video clips (MP4, MOV, AVI) for multi-frame temporal voting.</span></div>'
        '<div class="df-feat-card"><strong>📊 Transparent Forensics</strong><br/>'
        '<span style="font-size:0.84rem;color:#cbd5e1;">Inspect bounding boxes, JPEG Error Level Analysis, and 2D FFT spectral energy alongside the 1–100 suspicion score.</span></div>'
        '</div>'
    ),
    unsafe_allow_html=True,
)

with st.expander("❓ Frequently Asked Questions", expanded=False):
    st.markdown(
        "**Is my uploaded data stored?**  \n"
        "No. Uploaded photos and video clips are analyzed ephemerally in memory / temporary files deleted immediately after inference.\n\n"
        "**Can this detect all types of deepfakes?**  \n"
        "No automated detector is 100% infallible against unseen generative models. DeepFakeDetect++ combines a fine-tuned Face-ROI ResNet-18 classifier with ELA & FFT frequency signals to flag manipulation indicators on a 1–100 suspicion scale."
    )
