"""
Convert WetLinks Starlink CSV data to unified trace format.

Reads the preprocessed analysis_data_*.csv files which merge iperf throughput
with ping measurements.
"""

import csv
import os
import statistics as _stats
from typing import Any, Dict, List, Optional

from converters.common import compute_trace_stats

# Window size: 10 consecutive measurements ≈ 30 min of real data
# Replayed over 30 seconds (each measurement held for 3 seconds)
WINDOW_SIZE = 10
REPLAY_INTERVAL = 3.0  # seconds between tc updates


def _load_csv_rows(csv_path: str) -> List[Dict[str, float]]:
    """Load and filter rows from an analysis_data CSV."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                dl = float(row["download"])       # bps
                ping = float(row["ping_avg"])      # ms (RTT)
                loss = float(row["ping_packet_loss"])  # %
                stddev = float(row.get("ping_stddev") or 0)
            except (ValueError, KeyError, TypeError):
                continue
            if dl <= 0 or ping <= 0:
                continue
            rows.append({
                "rate_kbps": dl / 1000.0,
                "delay_ms": ping / 2.0,     # RTT -> one-way
                "jitter_ms": stddev,
                "loss_pct": loss,
            })
    return rows


def _extract_windows(
    rows: List[Dict[str, float]],
    n_windows: int = 5,
) -> List[List[Dict[str, float]]]:
    """Pick n_windows at different throughput percentiles."""
    if len(rows) < WINDOW_SIZE:
        return [rows] if rows else []

    # Build all possible windows and compute their average rate
    windows = []
    for i in range(0, len(rows) - WINDOW_SIZE + 1, WINDOW_SIZE):
        w = rows[i:i + WINDOW_SIZE]
        avg_rate = _stats.mean(r["rate_kbps"] for r in w)
        windows.append((avg_rate, w))

    if not windows:
        return []

    windows.sort(key=lambda x: x[0])

    # Pick at percentile positions
    selected = []
    for j in range(n_windows):
        idx = int(j * (len(windows) - 1) / max(n_windows - 1, 1))
        selected.append(windows[idx][1])
    return selected


def _window_to_trace(window: List[Dict[str, float]]) -> List[Dict[str, float]]:
    """Convert a window of measurements to trace points with timestamps."""
    points = []
    for i, row in enumerate(window):
        points.append({
            "t": float(i) * REPLAY_INTERVAL,
            "rate_kbps": row["rate_kbps"],
            "delay_ms": row["delay_ms"],
            "jitter_ms": row["jitter_ms"],
            "loss_pct": row["loss_pct"],
        })
    return points


_PERCENTILE_NAMES = ["p10", "p25", "p50", "p75", "p90"]


def convert(
    csv_paths: List[str],
    output_dir: str,
    windows_per_site: int = 5,
) -> List[str]:
    """Convert WetLinks CSVs to trace files.

    Args:
        csv_paths:  List of analysis_data_*.csv file paths.
        output_dir: Directory to write .jsonl.gz and .meta.json files.
        windows_per_site: Number of representative windows per CSV.

    Returns:
        List of generated .meta.json paths.
    """
    from trace_replay import write_trace, write_meta
    generated = []

    for csv_path in csv_paths:
        basename = os.path.basename(csv_path)
        # Extract site name from "analysis_data_Enschede.csv"
        site = basename.replace("analysis_data_", "").replace(".csv", "")

        rows = _load_csv_rows(csv_path)
        if not rows:
            print(f"  WetLinks: no valid rows in {basename}", flush=True)
            continue

        windows = _extract_windows(rows, windows_per_site)
        print(f"  WetLinks: {site} — {len(rows)} rows, "
              f"{len(windows)} windows extracted")

        for i, window in enumerate(windows):
            pname = _PERCENTILE_NAMES[i] if i < len(_PERCENTILE_NAMES) else f"w{i}"
            name = f"WetLinks_{site}_{pname}"
            points = _window_to_trace(window)

            trace_path = os.path.join(output_dir, f"{name}.jsonl.gz")
            meta_path = os.path.join(output_dir, f"{name}.meta.json")

            write_trace(trace_path, points)

            stats = compute_trace_stats(points)
            write_meta(meta_path, {
                "source": "wetlinks",
                "name": name,
                "profile": {"site": site, "percentile": pname},
                "duration_sec": float(len(points)) * REPLAY_INTERVAL,
                "point_count": len(points),
                "interval_sec": REPLAY_INTERVAL,
                "has_native_delay": True,
                "has_native_loss": True,
                "burst": "64kb",
                "tbf_latency": "200ms",
                "stats": stats,
            })
            generated.append(meta_path)
            print(f"    {name} ({len(points)} points)")

    return generated
