##Compare pipeline output CSV against manual ground truth and report per-metric error rates.

from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd


def compute_error(pred: float, actual: float) -> dict:
    abs_err = pred - actual
    pct_err = (abs(abs_err) / actual * 100.0) if actual > 0 else (0.0 if pred == 0 else None)
    return {
        "manual": actual,
        "system": pred,
        "diff": abs_err,
        "abs_error": abs(abs_err),
        "pct_error": round(pct_err, 2) if pct_err is not None else "N/A (manual=0)",
    }


def evaluate(occupancy_csv: str | Path, ground_truth_csv: str | Path, video_name: str | None = None) -> dict:
    df_occ = pd.read_csv(occupancy_csv)
    df_gt = pd.read_csv(ground_truth_csv)

    if video_name:
        matches = df_gt[df_gt["video_name"] == video_name]
        if matches.empty:
            raise ValueError(f"No ground truth row found for video_name='{video_name}' in {ground_truth_csv}")
        gt = matches.iloc[0]
    else:
        gt = df_gt.iloc[0]

    start_s = float(gt["segment_start_s"])
    end_s = float(gt["segment_end_s"])

    seg = df_occ[(df_occ["timestamp_s"] >= start_s) & (df_occ["timestamp_s"] <= end_s)]
    if seg.empty:
        raise ValueError(f"No pipeline rows found in segment [{start_s}s, {end_s}s]")

    before = df_occ[df_occ["timestamp_s"] < start_s]
    base_in = int(before["in_count"].iloc[-1]) if not before.empty else 0
    base_out = int(before["out_count"].iloc[-1]) if not before.empty else 0

    sys_in = int(seg["in_count"].iloc[-1]) - base_in
    sys_out = int(seg["out_count"].iloc[-1]) - base_out
    sys_peak_occ = int(seg["net_occupancy"].max())

    # Also report max zone occupancy if zone columns exist
    zone_cols = [c for c in seg.columns if c.startswith("zone_") and c.endswith("_occupancy")]
    sys_peak_zone = {c: int(seg[c].max()) for c in zone_cols}

    report = {
        "video_name": str(gt["video_name"]),
        "segment_s": [start_s, end_s],
        "observed_id_switches": int(gt["observed_id_switches"]),
        "metrics": {
            "in_count": compute_error(sys_in, float(gt["manual_in"])),
            "out_count": compute_error(sys_out, float(gt["manual_out"])),
            "peak_net_occupancy": compute_error(sys_peak_occ, float(gt["manual_peak_occupancy"])),
        },
        "peak_zone_occupancy_system": sys_peak_zone,
    }

    print(f"\n=== EVALUATION REPORT: {report['video_name']} [{start_s}s - {end_s}s] ===")
    for name, m in report["metrics"].items():
        print(
            f"{name:20s} | manual={m['manual']:6} | system={m['system']:6} | "
            f"diff={m['diff']:+6} | error={m['pct_error']}%"
            if isinstance(m["pct_error"], (int, float))
            else f"{name:20s} | manual={m['manual']:6} | system={m['system']:6} | "
            f"diff={m['diff']:+6} | error={m['pct_error']}"
        )
    print(f"Observed ID switches : {report['observed_id_switches']}")
    if sys_peak_zone:
        print(f"System peak zone occ : {sys_peak_zone}")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pipeline CSV against manual ground truth.")
    parser.add_argument("--occupancy-csv", required=True, help="Path to occupancy_timeseries.csv")
    parser.add_argument("--ground-truth", default="ground_truth/manual_count.csv", help="Path to manual_count.csv")
    parser.add_argument("--video-name", default=None, help="Filter ground truth row by video_name")
    parser.add_argument("--out", default=None, help="Optional JSON path to save report")
    args = parser.parse_args()

    report = evaluate(args.occupancy_csv, args.ground_truth, args.video_name)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved evaluation JSON: {out_path}")


if __name__ == "__main__":
    main()
