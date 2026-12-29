# CV-2: People Counting, Tracking, and Dwell Time Analytics

A config-driven computer vision pipeline that tracks unique people across video frames, counts directional line crossings (`IN` and `OUT` separately), measures zone occupancy over time and per-track dwell time, exports annotated videos and CSV reports, and evaluates accuracy against a manual ground-truth count.



## Project Structure
```text
testcv2/
├── .streamlit/
│   └── config.toml                   # Streamlit theme/config settings
├── config/
│   ├── bytetrack_custom.yaml         # Tuned ByteTrack config (higher track_buffer)
│   ├── zones_example.json            # Documented example config schema
│   ├── video1.json                   # Front-facing turnstile entrance (268221424.webm)
│   ├── video2.json                   # Angled overhead turnstile entrance (268221963.webm)
│   ├── video3.json                   # Retail store CCTV preset
│   └── vidssave.com_HD_CCTV_Cam.json # Interactive config drawn in Streamlit for retail store video
├── ground_truth/
│   └── manual_count.csv              # Template for manual hand-count evaluation
├── outputs/                          # Generated annotated videos, CSVs, and summary.json
├── src/
│   ├── __init__.py
│   ├── main.py                       # CLI entry point (frame loop, FPS reporting, exports)
│   ├── geometry.py                   # Config loader (normalized/pixel coords), line & polygon math
│   ├── analytics.py                  # Per-ID state, directional crossing logic, dwell & occupancy tracking
│   ├── visualizer.py                 # Bounding boxes, track IDs, trails, zones, line arrow, live HUD
│   └── evaluate.py                   # Manual count vs system CSV error-rate reporter
├── videos/                           # Input video files (gitignored)
├── app.py                            # Streamlit UI (visual 4-point zone / 2-point line editor & results dashboard)
├── requirements.txt
└── README.md
```






## Environment & Setup

python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt


#Note on pretrained model and dataset: 
> No task dataset or pretrained weights file was bundled with this repository, so standard Ultralytics pretrained **`yolov8n.pt`** (COCO `person` class `0`, auto-downloaded on first run — no training performed) is used with **ByteTrack** (`bytetrack.yaml`). Test videos were sourced separately as sample entrance/retail CCTV clips.



## How to Run

##Streamlit Web App (interactive zone setup)

.\venv\Scripts\streamlit.exe run app.py


1. Setup and run: Upload a video (or select one from `videos/`), pick a preview frame, click 4 corners for the dwell zone and 2 points for the counting line, flip `IN/OUT` direction if needed, then click Save and run pipeline.
2. Results dashboard: View `IN`, `OUT`, unique track IDs, peak occupancy, processing FPS, browser-playable annotated video preview, and per-ID dwell time CSV download.



## How to Define a Zone & Counting Line for a New Video

Copy `config/zones_example.json` and edit coordinates (use `"normalized": true` for `0.0–1.0` coordinates so configs scale cleanly across resolutions):

```json
{
  "normalized": true,
  "counting_line": {
    "name": "entrance_line",
    "start": [0.30, 0.52],
    "end": [0.75, 0.56],
    "in_side": "negative"
  },
  "zones": [
    {
      "name": "turnstile_corridor",
      "polygon": [
        [0.24, 0.28],
        [0.76, 0.28],
        [0.74, 0.96],
        [0.16, 0.85]
      ]
    }
  ],
  "tracking": {
    "model": "yolov8n.pt",
    "tracker": "bytetrack.yaml",
    "conf_threshold": 0.3,
    "iou_threshold": 0.5,
    "min_track_frames": 5,
    "crossing_cooldown_frames": 15,
    "crossing_hysteresis_px": 8
  }
}
```

- **`in_side`: `"positive"` or `"negative"` — controls which side of the directed line (`start -> end`) counts as `IN`. If the green `IN` arrow points the wrong way, flip it.
- **`min_track_frames`:Ignores brief false detections (default `5`).
- **`crossing_hysteresis_px`: Dead-band around the line (default `8 px`) to prevent jitter double-counts when someone stands on the line.
- **`crossing_cooldown_frames`:Minimum frames between repeated crossings for the same track ID (default `15`).


## Outputs Produced per Run

Saved under `outputs/<video_stem>/`:
- `<video_stem>_annotated.mp4` — bounding boxes, track IDs, motion trails, foot point, zone polygon, counting line + `IN` arrow, live HUD (`IN`, `OUT`, `NET OCC`, `ZONE`, `FPS`).
- `occupancy_timeseries.csv` — per-frame `frame_idx`, `timestamp_s`, `active_tracks`, `in_count`, `out_count`, `net_occupancy`, and `zone_<name>_occupancy`.
- `track_dwell_times.csv` — per filtered `track_id`: `first_seen_s`, `last_seen_s`, `frames_seen`, `total_visible_s`, `dwell_frames`, `dwell_seconds`, `entries`, `exits`.
- `summary.json` — video metadata, processing FPS, final counts, and peak occupancy.



## Measured Pipeline Results (CPU)

| Video | Config | Model / Tracker | Resolution / Video FPS | Frames | Processing FPS (CPU) | IN | OUT | Peak Net Occ | Peak Zone Occ | Unique Tracks (raw / filtered) |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `268221424.webm` | `config/video1.json` | `yolo11n.pt` / `bytetrack.yaml` | 580x326 / 25.00 | 1311 | 23.83 | 2 | 2 | 1 | 1 (`turnstile_corridor`) | 5 / 6 |
| `268221963.webm` | `config/video2.json` | `yolo11n.pt` / `bytetrack.yaml` | 580x326 / 25.00 | 1212 | 26.06 | 1 | 2 | 0 | 1 (`entrance_lobby`) |
| `retail store 480P.mp4` | `config/vidssave.com_HD_CCTV_Cam.json` | `yolov8n.pt` / `bytetrack_custom.yaml` | 846x480 / 13.09 | 1452 | 19.92 | 4 | 3 | 5 | 7 (`main_zone`) | 53 / 50 |



## Errors Found & Fixed (Before vs After)

## 1. Missed line crossings around the hysteresis band (`src/analytics.py`)
In my first run on `268221424.webm`, the pipeline showed `IN = 0, OUT = 0` even though people clearly walked through the turnstiles. Checking the debug frames, the issue was that `last_point` was being updated even when a person was inside the `±8 px` buffer around the line. Once they moved out on the other side, both points in `segments_intersect` were already on the new side, so the crossing never triggered.

I fixed this by storing `last_stable_point` and only updating it when the foot point is clearly outside the `±8 px` band. Crossing checks now compare `last_stable_point` against the current `foot` point.

| Video | Before Fix (`IN` / `OUT`) | After Fix (`IN` / `OUT`) |
| :--- | :---: | :---: |
| `268221424.webm` | 0 / 0 | **2 / 2** |
| `268221963.webm` | 1 / 0 | **1 / 2** |

### 2. Too many IDs & occupancy dropping to 0 (retail store video)
On the retail store clip, two things went wrong initially:
- Default ByteTrack (`track_buffer: 30`) lost tracks quickly when shoppers passed behind shelves or baskets, which created **142 raw tracks** and missed crossings.
- `net_occupancy` started from `0`, even though people were already inside the store on frame 0 — so `IN = 1, OUT = 2` got clamped to `0`.

To fix this, I added `config/bytetrack_custom.yaml` (raising `track_buffer` to `90` along with `track_high_thresh: 0.45`, `new_track_thresh: 0.50`, and `match_thresh: 0.85`), switched the detector to `yolov8n.pt`, and added `initial_occupancy` in [src/analytics.py](src/analytics.py) to count whoever is already inside the zone when the video begins.

| Metric (`retail store 480P.mp4`) | Before Fix | After Fix | Manual Ground Truth |
| :--- | ---: | ---: | ---: |
| Raw / filtered unique tracks | 142 / 102 | **53 / 50** | — |
| Processing FPS (CPU) | 16.24 | **19.92** | — |
| `IN` count | 1 | **4** | 6 |
| `OUT` count | 2 | **3** | 4 |
| `Peak net occupancy` | 1 | **5** | 5 |

---

## Manual Ground Truth & Evaluation Error Rates

Manual counts are recorded in [ground_truth/manual_count.csv](ground_truth/manual_count.csv) and evaluated with `src/evaluate.py` (saved to `outputs/<video_stem>/evaluation.json`).

to compare manual_count vs system_count
first you have to check and note the video in /out count manually
to compare it with system count

in manual counting count 3 things:
1.IN
2.OUT
3.OCCUPANCY

| Video (Segment) | Metric | Manual | System | Diff | Error % |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `268221424.webm` (0–52.4s) | `in_count` | 2 | 2 | 0 | **0.0%** |
| `268221424.webm` (0–52.4s) | `out_count` | 2 | 2 | 0 | **0.0%** |
| `268221424.webm` (0–52.4s) | `peak_net_occupancy` | 0 | 1 | +1 | N/A (manual=0) |
| `268221963.webm` (0–48.5s) | `in_count` | 2 | 1 | -1 | **50.0%** |
| `268221963.webm` (0–48.5s) | `out_count` | 2 | 2 | 0 | **0.0%** |
| `268221963.webm` (0–48.5s) | `peak_net_occupancy` | 0 | 0 | 0 | **0.0%** |
| `retail store 480P.mp4` (0–110.9s) | `in_count` | 6 | 4 | -2 | **33.33%** |
| `retail store 480P.mp4` (0–110.9s) | `out_count` | 4 | 3 | -1 | **25.0%** |
| `retail store 480P.mp4` (0–110.9s) | `peak_net_occupancy` | 5 | 5 | 0 | **0.0%** |


## Limitations

- Fixed camera only: The zone polygon and counting line assume a stationary CCTV camera. If the camera moves or zooms, the coordinates won't stay aligned.
- Reflections and occlusion hurt accuracy: On `268221963.webm`, one `IN` crossing was missed (`50.0%` error) because of the angled overhead view and glass turnstiles. In the crowded retail store clip, `IN` (`33.33%` error) and `OUT` (`25.0%` error) still miss a few people when they overlap near the doorway.
- Extra track IDs in crowded scenes: Tuning `config/bytetrack_custom.yaml` brought raw tracks down from `142` to `53`, but people ducking behind shelves or baskets can still get a new ID, so unique track count is higher than the actual headcount.
- Line placement matters:If the counting line stops too early above the bottom of the frame (instead of going down to `y ≈ 0.99`), people walking close to the edge can slip past it without triggering a count.
- Slower on HD video without a GPU: On CPU, 326p–480p clips run at ~19–26 FPS, which is fine, but 720p/1080p footage takes noticeably longer.

