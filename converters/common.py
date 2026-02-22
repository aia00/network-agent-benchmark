"""
Shared utilities for trace converters: statistics, representative selection.
"""

import statistics as _stats
from typing import Any, Dict, List


def compute_trace_stats(points: List[Dict[str, float]]) -> Dict[str, Any]:
    """Compute min/max/mean/p50 for each numeric dimension."""
    result = {}
    for key in ("rate_kbps", "delay_ms", "jitter_ms", "loss_pct"):
        vals = [pt[key] for pt in points if key in pt]
        if not vals:
            result[key] = {"min": 0, "max": 0, "mean": 0, "p50": 0}
            continue
        result[key] = {
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
            "mean": round(_stats.mean(vals), 2),
            "p50": round(_stats.median(vals), 2),
        }
    return result


def select_representative(
    traces: List[Dict[str, Any]],
    n: int,
) -> List[Dict[str, Any]]:
    """Pick *n* traces spanning the throughput range evenly.

    Each entry in *traces* is {"name": str, "points": list, "avg_kbps": float}.
    Returns the *n* entries closest to evenly-spaced percentiles.
    """
    if len(traces) <= n:
        return traces

    traces_sorted = sorted(traces, key=lambda t: t["avg_kbps"])
    selected = []
    for i in range(n):
        idx = int(i * (len(traces_sorted) - 1) / max(n - 1, 1))
        selected.append(traces_sorted[idx])
    return selected
