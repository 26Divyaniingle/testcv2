##Streamlit web app for CV-2 people counting, interactive zone setup, and dwell time analytics.

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import evaluate
from src.main import run_pipeline

VIDEOS_DIR = PROJECT_ROOT / "videos"
CONFIG_DIR = PROJECT_ROOT / "config"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
GROUND_TRUTH_CSV = PROJECT_ROOT / "ground_truth" / "manual_count.csv"

VIDEO_EXTS = {".mp4", ".webm", ".avi", ".mov", ".mkv"}

st.set_page_config(
    page_title="CV-2 People Counter & Dwell Time",
    page_icon=":material/videocam:",
    layout="wide",
)


def init_state() -> None:
    defaults = {
        "zone_pts": [],      # list of (x_norm, y_norm)
        "line_pts": [],      # list of (x_norm, y_norm)
        "in_side": "negative",
        "last_click_key": None,
        "active_video": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def list_videos() -> List[Path]:
    if not VIDEOS_DIR.exists():
        return []
    return sorted([p for p in VIDEOS_DIR.iterdir() if p.suffix.lower() in VIDEO_EXTS])


def list_output_runs() -> List[Path]:
    if not OUTPUTS_DIR.exists():
        return []
    runs = [p for p in OUTPUTS_DIR.iterdir() if p.is_dir() and (p / "summary.json").exists()]
    return sorted(runs, key=lambda p: p.name)


def get_video_info(video_path: Path) -> Tuple[int, int, float, int]:
    cap = cv2.VideoCapture(str(video_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return w, h, fps, count


def read_frame_rgb(video_path: Path, frame_idx: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def draw_setup_overlay(
    frame_rgb: np.ndarray,
    zone_pts: List[Tuple[float, float]],
    line_pts: List[Tuple[float, float]],
    in_side: str,
) -> np.ndarray:
    """Draw currently clicked zone polygon corners and counting line on the frame."""
    canvas = frame_rgb.copy()
    h, w = canvas.shape[:2]

    if zone_pts:
        px_pts = [(int(round(x * w)), int(round(y * h))) for x, y in zone_pts]
        if len(px_pts) >= 3:
            overlay = canvas.copy()
            poly = np.array(px_pts, dtype=np.int32)
            cv2.fillPoly(overlay, [poly], (37, 99, 235))
            cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)
            cv2.polylines(canvas, [poly], isClosed=True, color=(56, 189, 248), thickness=2)
        elif len(px_pts) == 2:
            cv2.line(canvas, px_pts[0], px_pts[1], (56, 189, 248), 2)

        for i, pt in enumerate(px_pts):
            cv2.circle(canvas, pt, 6, (37, 99, 235), -1)
            cv2.circle(canvas, pt, 6, (255, 255, 255), 1)
            cv2.putText(
                canvas,
                f"Z{i + 1}",
                (pt[0] + 8, pt[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (56, 189, 248),
                2,
                cv2.LINE_AA,
            )

    if line_pts:
        lp = [(int(round(x * w)), int(round(y * h))) for x, y in line_pts]
        for i, pt in enumerate(lp):
            cv2.circle(canvas, pt, 6, (250, 204, 21), -1)
            cv2.circle(canvas, pt, 6, (0, 0, 0), 1)
            cv2.putText(
                canvas,
                f"L{i + 1}",
                (pt[0] + 8, pt[1] + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (250, 204, 21),
                2,
                cv2.LINE_AA,
            )
        if len(lp) == 2:
            cv2.line(canvas, lp[0], lp[1], (250, 204, 21), 3, cv2.LINE_AA)
            mx = (lp[0][0] + lp[1][0]) // 2
            my = (lp[0][1] + lp[1][1]) // 2
            dx = lp[1][0] - lp[0][0]
            dy = lp[1][1] - lp[0][1]
            length = float(np.hypot(dx, dy))
            if length > 0:
                nx, ny = dy / length, -dx / length
                if in_side == "negative":
                    nx, ny = -nx, -ny
                end_pt = (int(round(mx + nx * 32)), int(round(my + ny * 32)))
                cv2.arrowedLine(canvas, (mx, my), end_pt, (34, 197, 94), 3, tipLength=0.35)
                cv2.putText(
                    canvas,
                    "IN",
                    (end_pt[0] + 6, end_pt[1] + 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (34, 197, 94),
                    2,
                    cv2.LINE_AA,
                )

    return canvas


def build_config_dict(
    zone_name: str,
    zone_pts: List[Tuple[float, float]],
    line_name: str,
    line_pts: List[Tuple[float, float]],
    in_side: str,
    model_name: str,
    conf_threshold: float,
) -> dict:
    return {
        "normalized": True,
        "counting_line": {
            "name": line_name.strip() or "entrance_line",
            "start": [round(line_pts[0][0], 4), round(line_pts[0][1], 4)],
            "end": [round(line_pts[1][0], 4), round(line_pts[1][1], 4)],
            "in_side": in_side,
        },
        "zones": [
            {
                "name": zone_name.strip() or "main_zone",
                "polygon": [[round(x, 4), round(y, 4)] for x, y in zone_pts],
            }
        ],
        "tracking": {
            "model": model_name,
            "tracker": "config/bytetrack_custom.yaml",
            "conf_threshold": float(conf_threshold),
            "iou_threshold": 0.5,
            "min_track_frames": 5,
            "crossing_cooldown_frames": 15,
            "crossing_hysteresis_px": 8.0,
        },
    }


def save_uploaded_video(uploaded_file) -> Path:
    VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = Path(uploaded_file.name)
    safe_stem = raw_path.stem.strip(" .") or "uploaded_video"
    target = VIDEOS_DIR / f"{safe_stem}{raw_path.suffix.lower()}"
    if not target.exists() or target.stat().st_size != uploaded_file.size:
        target.write_bytes(uploaded_file.getbuffer())
    return target


def load_existing_config_into_state(cfg_path: Path) -> None:
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not raw.get("normalized", False):
        st.warning("Only normalized configs (0.0-1.0) can be loaded into the visual editor.")
        return
    zones = raw.get("zones", [])
    if zones:
        st.session_state["zone_pts"] = [(float(p[0]), float(p[1])) for p in zones[0]["polygon"]]
    line = raw.get("counting_line")
    if line:
        st.session_state["line_pts"] = [
            (float(line["start"][0]), float(line["start"][1])),
            (float(line["end"][0]), float(line["end"][1])),
        ]
        st.session_state["in_side"] = line.get("in_side", "negative")


def ensure_browser_video(video_path: Path) -> Path:
    """Convert OpenCV mp4v output to browser-playable WebM once and cache it."""
    if video_path.suffix.lower() == ".webm":
        return video_path
    preview_path = video_path.with_name(video_path.stem.replace("_annotated", "") + "_preview.webm")
    if preview_path.exists() and preview_path.stat().st_mtime >= video_path.stat().st_mtime:
        return preview_path

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return video_path
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0

    # Write browser-playable WebM preview (OpenCV 5.1 prints a benign FFmpeg tag warning on Windows)
    writer = cv2.VideoWriter(str(preview_path), cv2.VideoWriter_fourcc(*"VP80"), fps, (w, h))
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(preview_path), cv2.VideoWriter_fourcc(*"vp09"), fps, (w, h))
    if not writer.isOpened():
        cap.release()
        return video_path

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
    finally:
        cap.release()
        writer.release()

    return preview_path if preview_path.exists() and preview_path.stat().st_size > 0 else video_path


init_state()

head_left, head_right = st.columns([3, 2], vertical_alignment="bottom")
with head_left:
    st.title("CV-2 people counter & dwell time")
    st.caption("Config-driven tracking, directional IN/OUT counting, occupancy, and per-ID dwell analytics.")
with head_right:
    view = st.segmented_control(
        "Workspace view",
        options=["Setup and run", "Results dashboard"],
        default="Setup and run",
        label_visibility="collapsed",
    )

st.divider()

# ---------------------------------------------------------------------------
# VIEW 1: UPLOAD VIDEO, DRAW 4-POINT ZONE & 2-POINT LINE, SAVE CONFIG, RUN
# ---------------------------------------------------------------------------
if view == "Setup and run":
    left_col, right_col = st.columns([7, 4], gap="large")

    with right_col:
        with st.container(border=True):
            st.subheader("1. Select video")
            uploaded = st.file_uploader(
                "Upload video file",
                type=["mp4", "webm", "avi", "mov", "mkv"],
            )

            existing_videos = list_videos()
            selected_video: Path | None = None
            if uploaded is not None:
                selected_video = save_uploaded_video(uploaded)
                st.success(f"Saved to videos/{selected_video.name}")
            elif existing_videos:
                selected_video = st.selectbox(
                    "Or choose from videos/",
                    options=existing_videos,
                    format_func=lambda p: p.name,
                )

            if selected_video is not None:
                if st.session_state["active_video"] != str(selected_video):
                    st.session_state["active_video"] = str(selected_video)
                    st.session_state["last_click_key"] = None

                w, h, v_fps, total_frames = get_video_info(selected_video)
                duration_s = total_frames / v_fps if v_fps > 0 else 0
                st.caption(f"{w}x{h}  •  {v_fps:.2f} FPS  •  {total_frames} frames  •  ~{duration_s:.1f}s")

                cfg_files = sorted(CONFIG_DIR.glob("*.json"))
                if cfg_files:
                    load_col, btn_col = st.columns([3, 1], vertical_alignment="bottom")
                    chosen_cfg = load_col.selectbox(
                        "Load existing config",
                        options=cfg_files,
                        format_func=lambda p: p.name,
                    )
                    if btn_col.button("Load", width="stretch"):
                        load_existing_config_into_state(chosen_cfg)
                        st.rerun()

        with st.container(border=True):
            st.subheader("2. Draw zone & line")
            draw_mode = st.segmented_control(
                "Click mode",
                options=["Zone (4 points)", "Counting line (2 points)"],
                default="Zone (4 points)",
                width="stretch",
            )

            c1, c2 = st.columns(2)
            if c1.button("Undo point", icon=":material/undo:", width="stretch"):
                if draw_mode == "Zone (4 points)" and st.session_state["zone_pts"]:
                    st.session_state["zone_pts"].pop()
                    st.rerun()
                elif draw_mode == "Counting line (2 points)" and st.session_state["line_pts"]:
                    st.session_state["line_pts"].pop()
                    st.rerun()
            if c2.button("Clear current", icon=":material/delete:", width="stretch"):
                if draw_mode == "Zone (4 points)":
                    st.session_state["zone_pts"] = []
                else:
                    st.session_state["line_pts"] = []
                st.rerun()

            if st.button("Flip IN/OUT direction", icon=":material/swap_horiz:", width="stretch"):
                st.session_state["in_side"] = (
                    "positive" if st.session_state["in_side"] == "negative" else "negative"
                )
                st.rerun()

            st.caption(
                f"Zone: **{len(st.session_state['zone_pts'])}/4**  •  "
                f"Line: **{len(st.session_state['line_pts'])}/2**  •  "
                f"IN side: **{st.session_state['in_side']}**"
            )

        with st.container(border=True):
            st.subheader("3. Save config & run")
            default_stem = selected_video.stem.strip(" .").replace(" ", "_")[:24] if selected_video else "custom"
            config_filename = st.text_input("Config file name", value=f"{default_stem}.json")
            z_col, l_col = st.columns(2)
            zone_name = z_col.text_input("Zone name", value="main_zone")
            line_name = l_col.text_input("Line name", value="entrance_line")

            with st.expander("Model settings"):
                model_name = st.selectbox("YOLO model", options=["yolov8n.pt", "yolo11n.pt"], index=0)
                conf_threshold = st.slider("Confidence threshold", 0.1, 0.8, 0.3, 0.05)

            ready = (
                selected_video is not None
                and len(st.session_state["zone_pts"]) >= 3
                and len(st.session_state["line_pts"]) == 2
            )

            if not ready:
                st.info("Click at least 3 zone corners (4 recommended) and 2 line points on the frame.")

            save_btn = st.button("Save config JSON", icon=":material/save:", disabled=not ready, width="stretch")
            run_btn = st.button(
                "Save and run pipeline",
                icon=":material/play_arrow:",
                type="primary",
                disabled=not ready,
                width="stretch",
            )

            if (save_btn or run_btn) and ready and selected_video is not None:
                CONFIG_DIR.mkdir(parents=True, exist_ok=True)
                if not config_filename.endswith(".json"):
                    config_filename += ".json"
                cfg_path = CONFIG_DIR / config_filename
                cfg_dict = build_config_dict(
                    zone_name=zone_name,
                    zone_pts=st.session_state["zone_pts"],
                    line_name=line_name,
                    line_pts=st.session_state["line_pts"],
                    in_side=st.session_state["in_side"],
                    model_name=model_name,
                    conf_threshold=conf_threshold,
                )
                cfg_path.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
                st.success(f"Saved config to config/{cfg_path.name}")

                if run_btn:
                    with st.spinner("Running YOLO + ByteTrack pipeline on CPU..."):
                        summary = run_pipeline(
                            video_path=selected_video,
                            config_path=cfg_path,
                            write_video=True,
                        )
                    st.success(
                        f"Done! IN={summary['in_count']}, OUT={summary['out_count']}, "
                        f"Peak occ={summary['peak_net_occupancy']}, FPS={summary['processing_fps']}. "
                        "Open Results dashboard to inspect."
                    )

    with left_col:
        with st.container(border=True):
            st.subheader("Interactive frame canvas")
            if selected_video is None:
                st.warning("Upload a video or place one inside the videos/ folder to begin.")
            else:
                w, h, v_fps, total_frames = get_video_info(selected_video)
                frame_idx = st.slider(
                    "Preview frame",
                    min_value=0,
                    max_value=max(0, total_frames - 1),
                    value=0,
                    step=1,
                )
                ts = frame_idx / v_fps if v_fps > 0 else 0.0
                st.caption(f"Showing frame {frame_idx} ({ts:.1f}s)")

                frame_rgb = read_frame_rgb(selected_video, frame_idx)
                if frame_rgb is None:
                    st.error("Could not read this frame from the video.")
                else:
                    preview = draw_setup_overlay(
                        frame_rgb,
                        st.session_state["zone_pts"],
                        st.session_state["line_pts"],
                        st.session_state["in_side"],
                    )
                    display_w = min(840, max(520, w))
                    display_h = int(round(display_w * (h / w))) if w > 0 else 400
                    pil_img = Image.fromarray(preview).resize((display_w, display_h))

                    click = streamlit_image_coordinates(pil_img, key="zone_canvas")
                    if click is not None:
                        click_token = (click["x"], click["y"], draw_mode)
                        if click_token != st.session_state["last_click_key"]:
                            st.session_state["last_click_key"] = click_token
                            xn = min(1.0, max(0.0, click["x"] / display_w))
                            yn = min(1.0, max(0.0, click["y"] / display_h))
                            if draw_mode == "Zone (4 points)":
                                if len(st.session_state["zone_pts"]) >= 4:
                                    st.session_state["zone_pts"] = [(xn, yn)]
                                else:
                                    st.session_state["zone_pts"].append((xn, yn))
                            else:
                                if len(st.session_state["line_pts"]) >= 2:
                                    st.session_state["line_pts"] = [(xn, yn)]
                                else:
                                    st.session_state["line_pts"].append((xn, yn))
                            st.rerun()

                    st.caption(
                        "Tip: Click 4 corners around the dwell zone, then switch to Counting line mode "
                        "and click 2 points spanning the full doorway floor path."
                    )

                    if st.session_state["zone_pts"] or st.session_state["line_pts"]:
                        with st.expander("Current normalized coordinates"):
                            st.json(
                                {
                                    "zone_pts": [[round(x, 4), round(y, 4)] for x, y in st.session_state["zone_pts"]],
                                    "line_pts": [[round(x, 4), round(y, 4)] for x, y in st.session_state["line_pts"]],
                                    "in_side": st.session_state["in_side"],
                                }
                            )

# ---------------------------------------------------------------------------
# VIEW 2: RESULTS DASHBOARD
# ---------------------------------------------------------------------------
else:
    runs = list_output_runs()
    if not runs:
        st.info("No processed runs found in outputs/. Run the pipeline from Setup and run first.")
    else:
        run_dir = st.selectbox(
            "Select processed run",
            options=runs,
            format_func=lambda p: p.name,
        )
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        df_occ = pd.read_csv(run_dir / "occupancy_timeseries.csv")
        df_dwell = pd.read_csv(run_dir / "track_dwell_times.csv")

        st.caption(
            f"Resolution: **{summary.get('resolution', '-')}**  •  "
            f"Frames: **{summary.get('frames_processed', 0)}**  •  "
            f"Time: **{summary.get('processing_seconds', 0)}s**  •  "
            f"Model: **{summary.get('model', '-')}**  •  "
            f"Tracker: **{summary.get('tracker', '-')}**"
        )

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        with m1:
            with st.container(border=True):
                st.metric("IN count", summary.get("in_count", 0))
        with m2:
            with st.container(border=True):
                st.metric("OUT count", summary.get("out_count", 0))
        with m3:
            with st.container(border=True):
                st.metric("Unique IDs", summary.get("total_unique_tracks_filtered", 0))
        with m4:
            with st.container(border=True):
                st.metric("Initial occ", summary.get("initial_occupancy", 0))
        with m5:
            with st.container(border=True):
                st.metric("Peak net occ", summary.get("peak_net_occupancy", 0))
        with m6:
            with st.container(border=True):
                st.metric("Processing FPS", summary.get("processing_fps", 0))

        vid_col, info_col = st.columns([6, 4], gap="large")

        with vid_col:
            with st.container(border=True):
                st.subheader("Annotated output video")
                video_file = run_dir / f"{run_dir.name}_annotated.mp4"
                if video_file.exists():
                    with st.spinner("Preparing browser-playable preview..."):
                        playable_video = ensure_browser_video(video_file)
                    st.video(str(playable_video))
                else:
                    st.info("No annotated video saved for this run.")

        with info_col:
            with st.container(border=True):
                st.subheader("Dwell & zone summary")
                avg_dwell = float(df_dwell["dwell_seconds"].mean()) if not df_dwell.empty and "dwell_seconds" in df_dwell.columns else 0.0
                max_dwell = float(df_dwell["dwell_seconds"].max()) if not df_dwell.empty and "dwell_seconds" in df_dwell.columns else 0.0
                peak_zones = summary.get("peak_zone_occupancy", {})
                peak_zone_val = max(peak_zones.values()) if peak_zones else 0
                peak_zone_name = next(iter(peak_zones.keys()), "zone")

                s1, s2 = st.columns(2)
                s1.metric("Avg dwell (s)", f"{avg_dwell:.2f}")
                s2.metric("Longest dwell (s)", f"{max_dwell:.2f}")
                s3, s4 = st.columns(2)
                s3.metric(f"Peak {peak_zone_name}", peak_zone_val)
                s4.metric("Final net occ", summary.get("net_occupancy_final", 0))

                st.divider()
                st.subheader("Downloads")
                video_file = run_dir / f"{run_dir.name}_annotated.mp4"
                if video_file.exists():
                    st.download_button(
                        "Annotated video (.mp4)",
                        data=video_file.read_bytes(),
                        file_name=video_file.name,
                        mime="video/mp4",
                        icon=":material/movie:",
                        width="stretch",
                    )
                st.download_button(
                    "Dwell times CSV",
                    data=df_dwell.to_csv(index=False).encode("utf-8"),
                    file_name=f"{run_dir.name}_dwell_times.csv",
                    mime="text/csv",
                    icon=":material/table_view:",
                    width="stretch",
                )
                st.download_button(
                    "Occupancy time series CSV",
                    data=df_occ.to_csv(index=False).encode("utf-8"),
                    file_name=f"{run_dir.name}_occupancy.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="stretch",
                )
                st.download_button(
                    "Summary JSON",
                    data=json.dumps(summary, indent=2).encode("utf-8"),
                    file_name=f"{run_dir.name}_summary.json",
                    mime="application/json",
                    icon=":material/data_object:",
                    width="stretch",
                )

        with st.container(border=True):
            tbl_left, tbl_right = st.columns([3, 1], vertical_alignment="bottom")
            tbl_left.subheader("Per-ID dwell time & crossings")
            only_crossed = tbl_right.toggle("Only crossed IN/OUT", value=False)

            if df_dwell.empty:
                st.info("No tracks met the minimum frame filter.")
            else:
                show_df = df_dwell.copy()
                if only_crossed and {"entries", "exits"}.issubset(show_df.columns):
                    show_df = show_df[(show_df["entries"] > 0) | (show_df["exits"] > 0)]
                st.dataframe(
                    show_df,
                    width="stretch",
                    hide_index=True,
                    alt="Table of unique tracked person IDs with dwell time inside the zone, visibility time, entries, and exits",
                )

        with st.container(border=True):
            st.subheader("Manual ground truth vs system evaluation")
            if not GROUND_TRUTH_CSV.exists():
                st.info("No ground_truth/manual_count.csv file found.")
            else:
                df_gt = pd.read_csv(GROUND_TRUTH_CSV)
                gt_names = df_gt["video_name"].astype(str).tolist()
                video_basename = Path(summary.get("video", "")).name
                default_idx = gt_names.index(video_basename) if video_basename in gt_names else 0

                sel_col, info_col = st.columns([3, 1], vertical_alignment="bottom")
                selected_gt = sel_col.selectbox(
                    "Ground truth row",
                    options=gt_names,
                    index=default_idx,
                )
                gt_row = df_gt[df_gt["video_name"].astype(str) == selected_gt].iloc[0]
                info_col.caption(f"Segment: {gt_row['segment_start_s']}s - {gt_row['segment_end_s']}s")

                try:
                    report = evaluate(run_dir / "occupancy_timeseries.csv", GROUND_TRUTH_CSV, selected_gt)
                    eval_rows = [
                        {
                            "metric": metric,
                            "manual": vals["manual"],
                            "system": vals["system"],
                            "diff": vals["diff"],
                            "abs_error": vals["abs_error"],
                            "error_%": f"{vals['pct_error']}%"
                            if isinstance(vals["pct_error"], (int, float))
                            else str(vals["pct_error"]),
                        }
                        for metric, vals in report["metrics"].items()
                    ]
                    e1, e2, e3 = st.columns(3)
                    e1.metric("Observed ID switches", report["observed_id_switches"])
                    in_err = report["metrics"]["in_count"]["pct_error"]
                    out_err = report["metrics"]["out_count"]["pct_error"]
                    e2.metric("IN error", f"{in_err}%" if isinstance(in_err, (int, float)) else str(in_err))
                    e3.metric("OUT error", f"{out_err}%" if isinstance(out_err, (int, float)) else str(out_err))

                    st.dataframe(
                        pd.DataFrame(eval_rows),
                        width="stretch",
                        hide_index=True,
                        alt="Comparison table of manual ground truth counts versus evaluated pipeline counts and error percentages",
                    )
                    st.download_button(
                        "Download evaluation JSON",
                        data=json.dumps(report, indent=2).encode("utf-8"),
                        file_name=f"{run_dir.name}_evaluation.json",
                        mime="application/json",
                        icon=":material/analytics:",
                    )
                except Exception as exc:
                    st.warning(f"Could not evaluate selected row: {exc}")
