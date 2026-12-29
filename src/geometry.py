##Geometry helpers for config-driven counting lines and polygon zones.

from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

Point = Tuple[float, float]


@dataclass(frozen=True)
class CountingLine:
    name: str
    start: Point
    end: Point
    in_side: str = "positive"  # "positive" or "negative"

    def signed_distance(self, pt: Point) -> float:
        x1, y1 = self.start
        x2, y2 = self.end
        px, py = pt
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if length == 0.0:
            return 0.0
        return ((px - x1) * dy - (py - y1) * dx) / length

    def midpoint(self) -> Tuple[int, int]:
        return (
            int(round((self.start[0] + self.end[0]) / 2.0)),
            int(round((self.start[1] + self.end[1]) / 2.0)),
        )

    def in_normal_vector(self) -> Tuple[float, float]:
        dx = self.end[0] - self.start[0]
        dy = self.end[1] - self.start[1]
        length = float(np.hypot(dx, dy))
        if length == 0.0:
            return (0.0, 0.0)
        nx, ny = dy / length, -dx / length
        if self.in_side == "negative":
            nx, ny = -nx, -ny
        return (nx, ny)


@dataclass(frozen=True)
class Zone:
    name: str
    polygon: np.ndarray  # shape (N, 2), int32

    def contains(self, pt: Point) -> bool:
        return cv2.pointPolygonTest(self.polygon, (float(pt[0]), float(pt[1])), False) >= 0


@dataclass(frozen=True)
class PipelineConfig:
    counting_line: CountingLine
    zones: List[Zone]
    model_path: str
    tracker_config: str
    conf_threshold: float
    iou_threshold: float
    min_track_frames: int
    crossing_cooldown_frames: int
    crossing_hysteresis_px: float


def _scale_point(pt: List[float], width: int, height: int, normalized: bool) -> Point:
    x, y = float(pt[0]), float(pt[1])
    if normalized:
        return (x * width, y * height)
    return (x, y)


def load_config(config_path: str | Path, frame_width: int, frame_height: int) -> PipelineConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    raw: Dict = json.loads(path.read_text(encoding="utf-8"))
    normalized = bool(raw.get("normalized", False))

    line_cfg = raw["counting_line"]
    in_side = str(line_cfg.get("in_side", "positive")).lower()
    if in_side not in {"positive", "negative"}:
        raise ValueError(f"Invalid in_side='{in_side}'. Must be 'positive' or 'negative'.")

    line = CountingLine(
        name=str(line_cfg.get("name", "counting_line")),
        start=_scale_point(line_cfg["start"], frame_width, frame_height, normalized),
        end=_scale_point(line_cfg["end"], frame_width, frame_height, normalized),
        in_side=in_side,
    )

    zones: List[Zone] = []
    for z in raw.get("zones", []):
        pts = [
            _scale_point(p, frame_width, frame_height, normalized)
            for p in z["polygon"]
        ]
        if len(pts) < 3:
            raise ValueError(f"Zone '{z.get('name', 'unnamed')}' must have at least 3 polygon points.")
        poly = np.array([[int(round(px)), int(round(py))] for px, py in pts], dtype=np.int32)
        zones.append(Zone(name=str(z.get("name", f"zone_{len(zones)}")), polygon=poly))

    trk = raw.get("tracking", {})
    return PipelineConfig(
        counting_line=line,
        zones=zones,
        model_path=str(trk.get("model", "yolov8n.pt")),
        tracker_config=str(trk.get("tracker", "config/bytetrack_custom.yaml")),
        conf_threshold=float(trk.get("conf_threshold", 0.3)),
        iou_threshold=float(trk.get("iou_threshold", 0.5)),
        min_track_frames=int(trk.get("min_track_frames", 5)),
        crossing_cooldown_frames=int(trk.get("crossing_cooldown_frames", 15)),
        crossing_hysteresis_px=float(trk.get("crossing_hysteresis_px", 8.0)),
    )


def segments_intersect(p1: Point, p2: Point, q1: Point, q2: Point) -> bool:
    """Return True if line segment p1->p2 intersects segment q1->q2."""

    def _cross(a: Point, b: Point, c: Point) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _on_segment(a: Point, b: Point, c: Point) -> bool:
        return (
            min(a[0], c[0]) - 1e-6 <= b[0] <= max(a[0], c[0]) + 1e-6
            and min(a[1], c[1]) - 1e-6 <= b[1] <= max(a[1], c[1]) + 1e-6
        )

    d1 = _cross(q1, q2, p1)
    d2 = _cross(q1, q2, p2)
    d3 = _cross(p1, p2, q1)
    d4 = _cross(p1, p2, q2)

    if ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and (
        (d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0)
    ):
        return True
    if abs(d1) < 1e-6 and _on_segment(q1, p1, q2):
        return True
    if abs(d2) < 1e-6 and _on_segment(q1, p2, q2):
        return True
    if abs(d3) < 1e-6 and _on_segment(p1, q1, p2):
        return True
    if abs(d4) < 1e-6 and _on_segment(p1, q2, p2):
        return True
    return False
