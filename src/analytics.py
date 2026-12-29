##Temporal tracking analytics: directional line crossings, occupancy, and dwell time.

from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import pandas as pd

from src.geometry import PipelineConfig, Point, segments_intersect


@dataclass
class TrackState:
    track_id: int
    first_frame: int
    last_frame: int
    frames_seen: int = 1
    last_point: Optional[Point] = None
    last_stable_point: Optional[Point] = None
    last_stable_side: Optional[int] = None  # +1 (positive), -1 (negative)
    last_crossing_frame: int = -10_000
    entries: int = 0
    exits: int = 0
    zone_frames: Dict[str, int] = field(default_factory=dict)
    trail: Deque[Tuple[int, int]] = field(default_factory=lambda: deque(maxlen=25))


class VideoAnalytics:
    """Computes directional IN/OUT counts, zone dwell times, and occupancy time series."""

    def __init__(self, config: PipelineConfig, video_fps: float):
        self.config = config
        self.video_fps = video_fps if video_fps > 0 else 25.0

        self.in_count: int = 0
        self.out_count: int = 0
        self.initial_occupancy: Optional[int] = None
        self.tracks: Dict[int, TrackState] = {}
        self.occupancy_rows: List[Dict] = []

        self.current_zone_occupancy: Dict[str, int] = {z.name: 0 for z in config.zones}
        self.current_live_occupancy: int = 0
        self.peak_net_occupancy: int = 0
        self.peak_zone_occupancy: Dict[str, int] = {z.name: 0 for z in config.zones}

    def _side_sign(self, dist: float) -> Optional[int]:
        """Classify signed distance into +1, -1, or None inside the hysteresis band."""
        h = self.config.crossing_hysteresis_px
        if dist > h:
            return 1
        if dist < -h:
            return -1
        return None

    def update(
        self,
        frame_idx: int,
        detections: List[Tuple[int, Tuple[float, float, float, float]]],
    ) -> Dict[int, Dict[str, float]]:
        """Process all tracked person detections for the current frame.

        Args:
            frame_idx: 0-based frame index.
            detections: List of (track_id, (x1, y1, x2, y2)).

        Returns:
            Mapping track_id -> per-zone dwell seconds so far (for overlay display).
        """
        zone_counts = {z.name: 0 for z in self.config.zones}
        line = self.config.counting_line
        in_sign = 1 if line.in_side == "positive" else -1
        display_dwell: Dict[int, Dict[str, float]] = {}

        for track_id, (x1, y1, x2, y2) in detections:
            foot: Point = ((x1 + x2) / 2.0, float(y2))
            dist = line.signed_distance(foot)
            side = self._side_sign(dist)

            state = self.tracks.get(track_id)
            if state is None:
                state = TrackState(
                    track_id=track_id,
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                    last_point=foot,
                    last_stable_point=foot if side is not None else None,
                    last_stable_side=side,
                )
                state.trail.append((int(round(foot[0])), int(round(foot[1]))))
                self.tracks[track_id] = state
            else:
                prev_stable_point = state.last_stable_point
                prev_side = state.last_stable_side
                state.last_frame = frame_idx
                state.frames_seen += 1
                state.trail.append((int(round(foot[0])), int(round(foot[1]))))

                # Check directional crossing using last_stable_point so hysteresis band does not drop crossings
                cooldown_ok = (frame_idx - state.last_crossing_frame) >= self.config.crossing_cooldown_frames
                min_len_ok = state.frames_seen >= self.config.min_track_frames

                if (
                    min_len_ok
                    and cooldown_ok
                    and prev_stable_point is not None
                    and prev_side is not None
                    and side is not None
                    and side != prev_side
                    and segments_intersect(prev_stable_point, foot, line.start, line.end)
                ):
                    if side == in_sign:
                        self.in_count += 1
                        state.entries += 1
                    else:
                        self.out_count += 1
                        state.exits += 1
                    state.last_crossing_frame = frame_idx

                state.last_point = foot
                if side is not None:
                    state.last_stable_point = foot
                    state.last_stable_side = side

            # Zone occupancy and dwell accumulation
            dwell_map: Dict[str, float] = {}
            for zone in self.config.zones:
                if zone.contains(foot):
                    zone_counts[zone.name] += 1
                    state.zone_frames[zone.name] = state.zone_frames.get(zone.name, 0) + 1
                dwell_map[zone.name] = state.zone_frames.get(zone.name, 0) / self.video_fps
            display_dwell[track_id] = dwell_map

        self.current_zone_occupancy = zone_counts
        self.current_live_occupancy = len(detections)

        # Capture initial count of people already inside zone at start of video
        if self.initial_occupancy is None and frame_idx >= min(3, max(0, self.config.min_track_frames - 1)):
            if self.config.zones:
                self.initial_occupancy = zone_counts.get(self.config.zones[0].name, 0)
            else:
                self.initial_occupancy = len(detections)

        base_occ = self.initial_occupancy if self.initial_occupancy is not None else 0
        net_occ = max(0, base_occ + self.in_count - self.out_count)
        if net_occ > self.peak_net_occupancy:
            self.peak_net_occupancy = net_occ
        for name, cnt in zone_counts.items():
            if cnt > self.peak_zone_occupancy[name]:
                self.peak_zone_occupancy[name] = cnt

        row: Dict = {
            "frame_idx": frame_idx,
            "timestamp_s": round(frame_idx / self.video_fps, 3),
            "active_tracks": len(detections),
            "in_count": self.in_count,
            "out_count": self.out_count,
            "net_occupancy": net_occ,
        }
        for name, cnt in zone_counts.items():
            row[f"zone_{name}_occupancy"] = cnt
        self.occupancy_rows.append(row)

        return display_dwell

    def export_csvs(self, output_dir: str | Path) -> Tuple[Path, Path]:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        occ_path = out / "occupancy_timeseries.csv"
        pd.DataFrame(self.occupancy_rows).to_csv(occ_path, index=False)

        dwell_rows: List[Dict] = []
        for tid in sorted(self.tracks.keys()):
            st = self.tracks[tid]
            if st.frames_seen < self.config.min_track_frames:
                continue
            base = {
                "track_id": tid,
                "first_seen_s": round(st.first_frame / self.video_fps, 2),
                "last_seen_s": round(st.last_frame / self.video_fps, 2),
                "frames_seen": st.frames_seen,
                "total_visible_s": round(st.frames_seen / self.video_fps, 2),
                "entries": st.entries,
                "exits": st.exits,
            }
            if not self.config.zones:
                dwell_rows.append(base)
            else:
                for zone in self.config.zones:
                    z_frames = st.zone_frames.get(zone.name, 0)
                    row = dict(base)
                    row["zone_name"] = zone.name
                    row["dwell_frames"] = z_frames
                    row["dwell_seconds"] = round(z_frames / self.video_fps, 2)
                    dwell_rows.append(row)

        dwell_path = out / "track_dwell_times.csv"
        cols = [
            "track_id",
            "zone_name",
            "first_seen_s",
            "last_seen_s",
            "frames_seen",
            "total_visible_s",
            "dwell_frames",
            "dwell_seconds",
            "entries",
            "exits",
        ]
        df_dwell = pd.DataFrame(dwell_rows)
        if df_dwell.empty:
            df_dwell = pd.DataFrame(columns=cols if self.config.zones else cols[:7])
        df_dwell.to_csv(dwell_path, index=False)

        return occ_path, dwell_path

    def summary(self) -> Dict:
        base_occ = self.initial_occupancy if self.initial_occupancy is not None else 0
        filtered_tracks = [
            s for s in self.tracks.values() if s.frames_seen >= self.config.min_track_frames
        ]

        dwell_stats: Dict[str, Dict] = {}
        for zone in self.config.zones:
            durations = [
                s.zone_frames.get(zone.name, 0) / self.video_fps
                for s in filtered_tracks
                if s.zone_frames.get(zone.name, 0) > 0
            ]
            dwell_stats[zone.name] = {
                "tracks_entered_zone": len(durations),
                "avg_dwell_seconds": round(sum(durations) / len(durations), 2) if durations else 0.0,
                "max_dwell_seconds": round(max(durations), 2) if durations else 0.0,
                "total_dwell_seconds": round(sum(durations), 2),
            }

        return {
            "total_unique_tracks_raw": len(self.tracks),
            "total_unique_tracks_filtered": len(filtered_tracks),
            "initial_occupancy": base_occ,
            "in_count": self.in_count,
            "out_count": self.out_count,
            "net_occupancy_final": max(0, base_occ + self.in_count - self.out_count),
            "peak_net_occupancy": self.peak_net_occupancy,
            "peak_zone_occupancy": dict(self.peak_zone_occupancy),
            "dwell_stats": dwell_stats,
        }
