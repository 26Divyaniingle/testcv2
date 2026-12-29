##CLI entry point for CV-2 people tracking, directional counting, and dwell time analytics.

from __future__ import annotations
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

import cv2
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import VideoAnalytics
from src.geometry import load_config
from src.visualizer import draw_annotations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Config-driven person tracking, IN/OUT line counting, occupancy, and dwell time."
    )
    parser.add_argument("--video", required=True, help="Path to input video file.")
    parser.add_argument("--config", required=True, help="Path to JSON zone/line configuration file.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write annotated video, CSVs, and summary.json (default: outputs/<video_stem>).",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Skip writing annotated output video (faster for evaluation re-runs).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional limit on frames to process (useful for quick smoke tests).",
    )
    return parser.parse_args()


def extract_tracked_persons(result) -> List[Tuple[int, Tuple[float, float, float, float]]]:
    boxes = result.boxes
    if boxes is None or boxes.id is None or len(boxes) == 0:
        return []
    ids = boxes.id.int().cpu().tolist()
    coords = boxes.xyxy.cpu().tolist()
    return [(int(tid), (float(x1), float(y1), float(x2), float(y2))) for tid, (x1, y1, x2, y2) in zip(ids, coords)]


def run_pipeline(
    video_path: str | Path,
    config_path: str | Path,
    output_dir: str | Path | None = None,
    write_video: bool = True,
    max_frames: int | None = None,
) -> dict:
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    safe_stem = video_path.stem.strip(" .") or "video"
    out_dir = Path(output_dir) if output_dir else Path("outputs") / safe_stem
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    total_frames_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    config = load_config(config_path, width, height)
    print(f"[INFO] Video: {video_path} ({width}x{height} @ {video_fps:.2f} FPS, ~{total_frames_est} frames)")
    print(f"[INFO] Config: {config_path} | Model: {config.model_path} | Tracker: {config.tracker_config}")

    model = YOLO(config.model_path)
    analytics = VideoAnalytics(config=config, video_fps=video_fps)

    writer = None
    out_video_path = out_dir / f"{safe_stem}_annotated.mp4"
    if write_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, video_fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to initialize VideoWriter for {out_video_path}")

    frame_idx = 0
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.track(
                frame,
                persist=True,
                tracker=config.tracker_config,
                classes=[0],  # COCO person class only
                conf=config.conf_threshold,
                iou=config.iou_threshold,
                verbose=False,
            )
            detections = extract_tracked_persons(results[0]) if results else []
            display_dwell = analytics.update(frame_idx, detections)

            elapsed = time.perf_counter() - t_start
            fps_now = (frame_idx + 1) / elapsed if elapsed > 0 else 0.0

            if writer is not None:
                annotated = draw_annotations(frame, config, analytics, detections, display_dwell, fps_now)
                writer.write(annotated)

            frame_idx += 1
            if frame_idx % 100 == 0:
                print(
                    f"[PROGRESS] Frame {frame_idx}/{total_frames_est or '?'} | "
                    f"FPS={fps_now:.1f} | IN={analytics.in_count} OUT={analytics.out_count}"
                )

            if max_frames is not None and frame_idx >= max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    total_time = time.perf_counter() - t_start
    avg_fps = frame_idx / total_time if total_time > 0 else 0.0

    occ_csv, dwell_csv = analytics.export_csvs(out_dir)

    summary = analytics.summary()
    summary.update(
        {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "video": str(video_path),
            "config": str(config_path),
            "resolution": f"{width}x{height}",
            "video_fps": round(video_fps, 2),
            "video_duration_seconds": round(frame_idx / video_fps, 2) if video_fps > 0 else 0.0,
            "frames_processed": frame_idx,
            "processing_seconds": round(total_time, 2),
            "processing_fps": round(avg_fps, 2),
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "model": config.model_path,
            "tracker": config.tracker_config,
            "config_snapshot": {
                "counting_line_name": config.counting_line.name,
                "in_side": config.counting_line.in_side,
                "zone_names": [z.name for z in config.zones],
                "conf_threshold": config.conf_threshold,
                "iou_threshold": config.iou_threshold,
                "min_track_frames": config.min_track_frames,
                "crossing_cooldown_frames": config.crossing_cooldown_frames,
                "crossing_hysteresis_px": config.crossing_hysteresis_px,
            },
            "annotated_video": str(out_video_path) if write_video else None,
            "occupancy_csv": str(occ_csv),
            "dwell_csv": str(dwell_csv),
        }
    )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== PIPELINE SUMMARY ===")
    print(f"Frames processed : {frame_idx}")
    print(f"Processing time  : {total_time:.2f}s ({avg_fps:.2f} FPS)")
    print(f"IN count         : {summary['in_count']}")
    print(f"OUT count        : {summary['out_count']}")
    print(f"Peak net occ     : {summary['peak_net_occupancy']}")
    print(f"Peak zone occ    : {summary['peak_zone_occupancy']}")
    print(f"Occupancy CSV    : {occ_csv}")
    print(f"Dwell times CSV  : {dwell_csv}")
    if write_video:
        print(f"Annotated video  : {out_video_path}")
    print(f"Summary JSON     : {summary_path}")

    return summary


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        video_path=args.video,
        config_path=args.config,
        output_dir=args.output_dir,
        write_video=not args.no_video,
        max_frames=args.max_frames,
    )
