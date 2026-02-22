"""
Convert ERRANT models.pickle KDE profiles to unified trace format.

Requires scipy and pandas at conversion time (NOT at benchmark runtime).

The ERRANT KDE produces 3-dimensional samples:
    [download_Mbps, upload_Mbps, rtt_ms]
We convert download to kbps (×1000) and RTT to one-way delay (÷2).
"""

import os
import sys
from typing import Any, Dict, List, Tuple

# These imports are only needed at conversion time
try:
    import pandas as pd  # type: ignore
except ImportError:
    pd = None

from converters.common import compute_trace_stats

# 8 default profiles to generate (must match actual index in models.pickle)
# Index levels: (Operator, Country_low, access_technology, signal_quality)
DEFAULT_PROFILES: List[Tuple[str, str, str, str]] = [
    ("telenor", "norway", "4g", "good"),
    ("telenor", "norway", "4g", "bad"),
    ("telenor", "norway", "3g", "good"),
    ("universal", "universal", "3g", "bad"),
    ("universal", "universal", "4g", "good"),
    ("universal", "universal", "4g", "bad"),
    ("starlink", "universal", "leosat", "universal"),
    ("universal", "universal", "geosat", "universal"),
]

# Burst / tbf_latency defaults per access technology
_RAT_DEFAULTS: Dict[str, Dict[str, str]] = {
    "3g":     {"burst": "32kb",  "tbf_latency": "300ms"},
    "4g":     {"burst": "64kb",  "tbf_latency": "200ms"},
    "5g":     {"burst": "128kb", "tbf_latency": "100ms"},
    "leosat": {"burst": "64kb",  "tbf_latency": "200ms"},
    "geosat": {"burst": "64kb",  "tbf_latency": "800ms"},
}


def convert(
    pickle_path: str,
    output_dir: str,
    profiles: List[Tuple[str, str, str, str]] = None,
    duration_sec: int = 60,
) -> List[str]:
    """Load models.pickle and generate trace files for selected profiles.

    Args:
        pickle_path: Path to ERRANT's models.pickle.
        output_dir:  Directory to write .jsonl.gz and .meta.json files.
        profiles:    List of (Operator, Country, RAT, Quality) tuples.
        duration_sec: Seconds of trace data to generate per profile.

    Returns:
        List of generated .meta.json paths.
    """
    if pd is None:
        print("ERROR: pandas is required for ERRANT conversion. "
              "Install with: pip install pandas scipy", file=sys.stderr)
        return []

    # Use pd.read_pickle for compatibility with old pandas pickle formats
    df = pd.read_pickle(pickle_path)

    if profiles is None:
        profiles = DEFAULT_PROFILES

    generated = []
    for operator, country, rat, quality in profiles:
        key = (operator, country, rat, quality)
        try:
            kde = df.loc[key, "kde"]
        except (KeyError, TypeError):
            print(f"  ERRANT: profile {key} not found, skipping",
                  file=sys.stderr)
            continue

        points = []
        for t in range(duration_sec):
            # Resample until all values are positive
            for _ in range(100):
                # KDE returns shape (3, 1): [download_Mbps, upload_Mbps, rtt_ms]
                sample = kde.resample(1).flatten()
                down_mbps = float(sample[0])
                rtt_ms = float(sample[2])
                if down_mbps > 0 and rtt_ms > 0:
                    break
            else:
                down_mbps = 10.0
                rtt_ms = 50.0

            points.append({
                "t": float(t),
                "rate_kbps": down_mbps * 1000.0,  # Mbps -> kbps
                "delay_ms": rtt_ms / 2.0,          # RTT -> one-way
                "jitter_ms": 0.0,
                "loss_pct": 0.0,
            })

        name = f"Errant_{operator}_{rat}_{quality}"
        trace_path = os.path.join(output_dir, f"{name}.jsonl.gz")
        meta_path = os.path.join(output_dir, f"{name}.meta.json")

        from trace_replay import write_trace, write_meta
        write_trace(trace_path, points)

        rat_defaults = _RAT_DEFAULTS.get(rat, _RAT_DEFAULTS["4g"])
        stats = compute_trace_stats(points)
        write_meta(meta_path, {
            "source": "errant",
            "name": name,
            "profile": {"operator": operator, "country": country,
                        "rat": rat, "quality": quality},
            "duration_sec": float(duration_sec),
            "point_count": len(points),
            "interval_sec": 1.0,
            "has_native_delay": True,
            "has_native_loss": False,
            "burst": rat_defaults["burst"],
            "tbf_latency": rat_defaults["tbf_latency"],
            "stats": stats,
        })
        generated.append(meta_path)
        print(f"  ERRANT: {name} ({len(points)} points, "
              f"avg {stats['rate_kbps']['mean']:.0f} kbps, "
              f"avg delay {stats['delay_ms']['mean']:.0f} ms)")

    return generated
