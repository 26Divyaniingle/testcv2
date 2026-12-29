##Visualization utilities for annotated output video.

from __future__ import annotations
from typing import Dict, List, Tuple
import cv2
import numpy as np
from src.analytics import VideoAnalytics
from src.geometry import PipelineConfig


def draw_annotations(
    frame: np.ndarray,
    config: PipelineConfig,
    analytics: VideoAnalytics,
    detections: List[Tuple[int, Tuple[float, float, float, float]]],
    display_dwell: Dict[int, Dict[str, float]],
    fps_current: float,
) -> np.ndarray:
    """Draw zones, counting line, bounding boxes, track IDs, dwell times, and HUD."""
    canvas = frame.copy()
    overlay = canvas.copy()

    # 1. Draw polygon zones
    for zone in config.zones:
        cv2.fillPoly(overlay, [zone.polygon], (255, 190, 0))
        cv2.polylines(canvas, [zone.polygon], isClosed=True, color=(255, 200, 0), thickness=2)
    cv2.addWeighted(overlay, 0.16, canvas, 0.84, 0, canvas)

    for zone in config.zones:
        label_pt = max(zone.polygon, key=lambda p: (p[1], p[0]))
        occ = analytics.current_zone_occupancy.get(zone.name, 0)
        z_text = f"{zone.name}: {occ}"
        (ztw, _), _ = cv2.getTextSize(z_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        zx = max(8, min(canvas.shape[1] - ztw - 10, int(label_pt[0]) - ztw))
        zy = min(canvas.shape[0] - 10, int(label_pt[1]) + 16)
        cv2.putText(
            canvas,
            z_text,
            (zx, zy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 220, 80),
            2,
            cv2.LINE_AA,
        )

    # 2. Draw counting line + IN arrow
    line = config.counting_line
    p1 = (int(round(line.start[0])), int(round(line.start[1])))
    p2 = (int(round(line.end[0])), int(round(line.end[1])))
    cv2.line(canvas, p1, p2, (0, 255, 255), 2, cv2.LINE_AA)

    mid = line.midpoint()
    nx, ny = line.in_normal_vector()
    arrow_end = (int(round(mid[0] + nx * 28)), int(round(mid[1] + ny * 28)))
    cv2.arrowedLine(canvas, mid, arrow_end, (0, 255, 0), 2, tipLength=0.35)
    cv2.putText(
        canvas,
        "IN",
        (arrow_end[0] + 4, arrow_end[1] + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    # 3. Draw person boxes, trails, IDs, and dwell time
    primary_zone = config.zones[0].name if config.zones else None
    for track_id, (x1, y1, x2, y2) in detections:
        ix1, iy1, ix2, iy2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        state = analytics.tracks.get(track_id)

        if state and len(state.trail) > 1:
            pts = np.array(list(state.trail), dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(canvas, [pts], isClosed=False, color=(0, 220, 120), thickness=1)

        cv2.rectangle(canvas, (ix1, iy1), (ix2, iy2), (0, 255, 100), 2)
        foot = (int(round((x1 + x2) / 2.0)), int(round(y2)))
        cv2.circle(canvas, foot, 3, (0, 0, 255), -1)

        label = f"ID {track_id}"
        if primary_zone and track_id in display_dwell:
            dwell_s = display_dwell[track_id].get(primary_zone, 0.0)
            if dwell_s > 0:
                label += f" | {dwell_s:.1f}s"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, iy1 - 4)
        cv2.rectangle(canvas, (ix1, ty - th - 4), (ix1 + tw + 4, ty + 2), (0, 140, 60), -1)
        cv2.putText(
            canvas,
            label,
            (ix1 + 2, ty - 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # 4. Draw live HUD panel
    base_occ = analytics.initial_occupancy if analytics.initial_occupancy is not None else 0
    net_occ = max(0, base_occ + analytics.in_count - analytics.out_count)
    hud_lines = [
        f"IN: {analytics.in_count}  OUT: {analytics.out_count}",
        f"NET OCC: {net_occ}  FPS: {fps_current:.1f}",
    ]
    if primary_zone:
        z_occ = analytics.current_zone_occupancy.get(primary_zone, 0)
        hud_lines.append(f"ZONE ({primary_zone}): {z_occ}")

    panel_w = 240
    panel_h = 12 + len(hud_lines) * 22
    cv2.rectangle(canvas, (8, 8), (8 + panel_w, 8 + panel_h), (20, 20, 20), -1)
    cv2.rectangle(canvas, (8, 8), (8 + panel_w, 8 + panel_h), (0, 255, 255), 1)
    for i, text in enumerate(hud_lines):
        cv2.putText(
            canvas,
            text,
            (16, 28 + i * 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return canvas
