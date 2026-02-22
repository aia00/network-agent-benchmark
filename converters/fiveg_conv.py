"""
Convert uccmisl/5Gdataset (Irish 5G sub-6GHz) to unified trace format.

The dataset (5G-production-dataset.zip) contains CSVs with columns including
Timestamp and DL_bitrate (downlink throughput). Data was collected from a major
Irish mobile operator across static/driving mobility and streaming/download
application patterns.

Typical throughput: 10–300 Mbps (sub-6GHz 5G), adding real radio-condition
variability in the mid-to-high range.

Reference: Raca et al., "Beyond Throughput, The Next Generation: A 5G Dataset
with Channel and Context Metrics," ACM MMSys 2020.
"""

import csv
import os
import statistics as _stats
import zipfile
from typing import Any, Dict, List, Optional

from converters.common import compute_trace_stats, select_representative

# 5G sub-6GHz defaults for delay/loss (not in the dataset)
_DEFAULTS = {
    "static":  {"delay_ms": 10.0, "jitter_ms": 2.0,  "loss_pct": 0.1},
    "driving": {"delay_ms": 15.0, "jitter_ms": 4.0,  "loss_pct": 0.5},
}

# How many representative traces per scenario
_SCENARIO_COUNTS = {
    "static": 3,
    "driving": 3,
}

# Replay interval: measurements are typically ~1 second apart
REPLAY_INTERVAL = 1.0

# Minimum points for a usable trace segment
MIN_POINTS = 10


def _detect_bitrate_unit(values: List[float]) -> float:
    """Return multiplier to convert DL_bitrate values to kbps.

    G-NetTrack Pro typically reports in kbps, but some exports use Mbps.
    Heuristic: if the median exceeds 10000, values are already in kbps.
    """
    if not values:
        return 1.0
    med = _stats.median(values)
    if med > 10000:
        return 1.0      # already kbps
    return 1000.0        # Mbps -> kbps


def _read_csv(csv_path: str) -> Optional[List[Dict[str, float]]]:
    """Read a single CSV and extract timestamped DL throughput."""
    rows = []
    try:
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                return None
            # Find the bitrate column (various naming conventions)
            rate_col = None
            for col in reader.fieldnames:
                cl = col.strip().lower()
                if cl in ("dl_bitrate", "dl bitrate", "dlbitrate",
                          "downlink_bitrate", "throughput_dl", "dl_throughput"):
                    rate_col = col
                    break
            if rate_col is None:
                return None

            ts_col = None
            for col in reader.fieldnames:
                cl = col.strip().lower()
                if cl in ("timestamp", "time", "ts", "time_s"):
                    ts_col = col
                    break

            for row in reader:
                try:
                    rate = float(row[rate_col])
                except (ValueError, KeyError, TypeError):
                    continue
                if rate <= 0:
                    continue
                # Timestamp may be absolute or relative; we'll re-index later
                ts = 0.0
                if ts_col:
                    try:
                        ts = float(row[ts_col])
                    except (ValueError, KeyError, TypeError):
                        pass
                rows.append({"rate_raw": rate, "ts_raw": ts})
    except (OSError, UnicodeDecodeError):
        return None

    return rows if len(rows) >= MIN_POINTS else None


def _rows_to_points(
    rows: List[Dict[str, float]],
    defaults: Dict[str, float],
    multiplier: float,
) -> List[Dict[str, float]]:
    """Convert raw rows to trace points with uniform timestamps."""
    points = []
    for i, row in enumerate(rows):
        rate_kbps = row["rate_raw"] * multiplier
        if rate_kbps <= 0:
            continue
        points.append({
            "t": float(i) * REPLAY_INTERVAL,
            "rate_kbps": round(rate_kbps, 2),
            "delay_ms": defaults["delay_ms"],
            "jitter_ms": defaults["jitter_ms"],
            "loss_pct": defaults["loss_pct"],
        })
    return points


def _classify_scenario(path: str) -> str:
    """Guess mobility scenario from the file path."""
    lower = path.lower()
    if "driving" in lower or "car" in lower or "mobile" in lower:
        return "driving"
    return "static"


def convert(
    dataset_dir: str,
    output_dir: str,
) -> List[str]:
    """Convert uccmisl 5G dataset CSVs to unified trace format.

    Args:
        dataset_dir: Directory containing the extracted 5G-production-dataset
                     (or the repo root with the zip file).
        output_dir:  Directory to write .jsonl.gz and .meta.json files.

    Returns:
        List of generated .meta.json paths.
    """
    from trace_replay import write_trace, write_meta

    # If a zip file exists, extract it first
    zip_path = os.path.join(dataset_dir, "5G-production-dataset.zip")
    extract_dir = os.path.join(dataset_dir, "5G-production-dataset")
    if os.path.isfile(zip_path) and not os.path.isdir(extract_dir):
        print("  Extracting 5G-production-dataset.zip ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dataset_dir)

    # Search for CSV files
    search_dirs = [extract_dir, dataset_dir]
    csv_files = []
    for search_dir in search_dirs:
        if not os.path.isdir(search_dir):
            continue
        for root, _dirs, files in os.walk(search_dir):
            for fname in sorted(files):
                if fname.endswith(".csv") and not fname.startswith("."):
                    csv_files.append(os.path.join(root, fname))
        if csv_files:
            break

    if not csv_files:
        print("  5G: no CSV files found", flush=True)
        return []

    # Group by scenario
    scenarios: Dict[str, List[Dict[str, Any]]] = {}
    for csv_path in csv_files:
        rows = _read_csv(csv_path)
        if rows is None:
            continue

        scenario = _classify_scenario(csv_path)
        raw_rates = [r["rate_raw"] for r in rows]
        multiplier = _detect_bitrate_unit(raw_rates)
        defaults = _DEFAULTS.get(scenario, _DEFAULTS["static"])
        points = _rows_to_points(rows, defaults, multiplier)

        if len(points) < MIN_POINTS:
            continue

        avg_kbps = _stats.mean(pt["rate_kbps"] for pt in points)
        entry = {
            "name": os.path.basename(csv_path).replace(".csv", ""),
            "points": points,
            "avg_kbps": avg_kbps,
            "source_path": csv_path,
        }
        scenarios.setdefault(scenario, []).append(entry)

    generated = []
    for scenario, traces in sorted(scenarios.items()):
        n_select = _SCENARIO_COUNTS.get(scenario, 3)
        selected = select_representative(traces, n_select)
        print(f"  5G/{scenario}: {len(traces)} traces found, "
              f"{len(selected)} selected")

        for i, entry in enumerate(selected):
            points = entry["points"]
            # Truncate very long traces to 120 seconds for replay
            if len(points) > 120:
                # Take a representative 120-point window from the middle
                start = (len(points) - 120) // 2
                points = points[start:start + 120]
                # Re-index timestamps
                for j, pt in enumerate(points):
                    pt["t"] = float(j) * REPLAY_INTERVAL

            tag = ("low" if i == 0
                   else ("high" if i == len(selected) - 1 else f"mid{i}"))
            name = f"5G_{scenario}_{tag}"

            trace_path = os.path.join(output_dir, f"{name}.jsonl.gz")
            meta_path = os.path.join(output_dir, f"{name}.meta.json")

            write_trace(trace_path, points)

            stats = compute_trace_stats(points)
            write_meta(meta_path, {
                "source": "fiveg_uccmisl",
                "name": name,
                "profile": {
                    "scenario": scenario,
                    "rank": tag,
                    "original_file": entry["name"],
                },
                "duration_sec": points[-1]["t"] if points else 0,
                "point_count": len(points),
                "interval_sec": REPLAY_INTERVAL,
                "has_native_delay": False,
                "has_native_loss": False,
                "burst": "128kb",
                "tbf_latency": "150ms",
                "stats": stats,
            })
            generated.append(meta_path)
            print(f"    {name} ({len(points)} points, "
                  f"avg {entry['avg_kbps']:.0f} kbps = "
                  f"{entry['avg_kbps'] / 1000:.0f} Mbps)")

    return generated
