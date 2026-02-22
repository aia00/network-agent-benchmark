"""
Convert Confiwent/Pensieve bandwidth traces to unified trace format.

These traces are tab-delimited (timestamp_sec, throughput_Mbps) with no
delay or loss data. Fixed defaults are used per collection type.
"""

import os
import statistics as _stats
from typing import Any, Dict, List, Optional, Tuple

from converters.common import compute_trace_stats, select_representative

# Default delay/loss per collection (based on network type)
_COLLECTION_DEFAULTS: Dict[str, Dict[str, float]] = {
    "hsdpa": {"delay_ms": 75.0, "jitter_ms": 15.0, "loss_pct": 1.5,
              "burst": "32kb", "tbf_latency": "300ms"},
    "fcc":   {"delay_ms": 15.0, "jitter_ms": 2.0,  "loss_pct": 0.05,
              "burst": "128kb", "tbf_latency": "100ms"},
    "puffer": {"delay_ms": 20.0, "jitter_ms": 5.0,  "loss_pct": 0.1,
               "burst": "64kb", "tbf_latency": "150ms"},
    "oboe":  {"delay_ms": 25.0, "jitter_ms": 5.0,  "loss_pct": 0.2,
              "burst": "64kb", "tbf_latency": "150ms"},
}

# How many representative traces to pick per collection
_COLLECTION_COUNTS = {
    "hsdpa": 3,
    "fcc": 3,
    "puffer": 4,
    "oboe": 2,
}

# Directory name patterns -> collection type mapping
_DIR_PATTERNS = {
    "cooked_3gp": "hsdpa",
    "traces_3gp": "hsdpa",
    "fcc_ori": "fcc",
    "fcc_and_hsdpa": None,  # skip (mixed, redundant)
    "traces_oboe": "oboe",
    "puffer_211017": "puffer",
    "puffer_220218": "puffer",
}


def _read_bandwidth_trace(path: str) -> Optional[List[Dict[str, float]]]:
    """Read a single tab-delimited bandwidth trace file."""
    points = []
    try:
        with open(path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                try:
                    t = float(parts[0])
                    tput_mbps = float(parts[1])
                except ValueError:
                    continue
                if tput_mbps <= 0:
                    continue
                points.append({"t": t, "rate_kbps": tput_mbps * 1000.0})
    except OSError:
        return None
    return points if len(points) >= 3 else None


def _fill_defaults(
    points: List[Dict[str, float]],
    defaults: Dict[str, float],
) -> List[Dict[str, float]]:
    """Add delay/jitter/loss from collection defaults to bandwidth-only points."""
    filled = []
    for pt in points:
        filled.append({
            "t": pt["t"],
            "rate_kbps": pt["rate_kbps"],
            "delay_ms": defaults["delay_ms"],
            "jitter_ms": defaults["jitter_ms"],
            "loss_pct": defaults["loss_pct"],
        })
    return filled


def _scan_collection(
    base_dir: str,
    subdir: str,
    collection: str,
) -> List[Dict[str, Any]]:
    """Scan a subdirectory for trace files, return parsed traces with metadata."""
    traces = []
    # Look for trace files in the directory tree
    search_dir = os.path.join(base_dir, subdir)
    if not os.path.isdir(search_dir):
        return []

    for root, _dirs, files in os.walk(search_dir):
        for fname in sorted(files):
            # Skip non-trace files
            if fname.endswith((".py", ".md", ".json", ".sh", ".pickle", ".gz")):
                continue
            fpath = os.path.join(root, fname)
            points = _read_bandwidth_trace(fpath)
            if points is None:
                continue
            avg_kbps = _stats.mean(pt["rate_kbps"] for pt in points)
            traces.append({
                "name": fname,
                "points": points,
                "avg_kbps": avg_kbps,
                "source_path": fpath,
            })
    return traces


def convert(
    repo_dir: str,
    output_dir: str,
) -> List[str]:
    """Convert Confiwent/Pensieve bandwidth traces to unified format.

    Args:
        repo_dir:   Root of the cloned Real-world-bandwidth-traces repo.
        output_dir: Directory to write .jsonl.gz and .meta.json files.

    Returns:
        List of generated .meta.json paths.
    """
    from trace_replay import write_trace, write_meta
    generated = []

    for subdir, collection in _DIR_PATTERNS.items():
        if collection is None:
            continue  # skip mixed/redundant collections

        # Avoid processing same collection twice (e.g. two puffer dirs)
        defaults = _COLLECTION_DEFAULTS[collection]
        n_select = _COLLECTION_COUNTS.get(collection, 3)

        traces = _scan_collection(repo_dir, subdir, collection)
        if not traces:
            # Try with cooked_traces subdirectory
            traces = _scan_collection(
                repo_dir, os.path.join(subdir, "cooked_traces"), collection
            )
        if not traces:
            continue

        selected = select_representative(traces, n_select)
        print(f"  Confiwent/{collection}: {len(traces)} traces found, "
              f"{len(selected)} selected")

        for i, entry in enumerate(selected):
            points = _fill_defaults(entry["points"], defaults)
            tag = "low" if i == 0 else ("high" if i == len(selected) - 1 else f"mid{i}")
            name = f"Confiwent_{collection}_{tag}"

            trace_path = os.path.join(output_dir, f"{name}.jsonl.gz")
            meta_path = os.path.join(output_dir, f"{name}.meta.json")

            write_trace(trace_path, points)

            stats = compute_trace_stats(points)
            write_meta(meta_path, {
                "source": "confiwent",
                "name": name,
                "profile": {"collection": collection, "rank": tag,
                            "original_file": entry["name"]},
                "duration_sec": points[-1]["t"] if points else 0,
                "point_count": len(points),
                "interval_sec": round(
                    (points[-1]["t"] - points[0]["t"]) / max(len(points) - 1, 1), 2
                ) if len(points) > 1 else 1.0,
                "has_native_delay": False,
                "has_native_loss": False,
                "burst": defaults["burst"],
                "tbf_latency": defaults["tbf_latency"],
                "stats": stats,
            })
            generated.append(meta_path)
            print(f"    {name} ({len(points)} points, "
                  f"avg {entry['avg_kbps']:.0f} kbps)")

    return generated
