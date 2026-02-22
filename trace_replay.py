"""
Trace replay engine: unified trace I/O, environment discovery, and
background tc-cycling for dynamic network condition emulation.

Trace format (.jsonl.gz): one JSON object per line, gzip-compressed.
Each line is a TracePoint:
    {"t": <sec>, "rate_kbps": <float>, "delay_ms": <float>,
     "jitter_ms": <float>, "loss_pct": <float>}

Metadata sidecar (.meta.json):
    {"source": "errant|wetlinks|confiwent", "name": "...",
     "duration_sec": <float>, "point_count": <int>,
     "has_native_delay": <bool>, "has_native_loss": <bool>,
     "stats": {"rate_kbps": {"min":..,"max":..,"mean":..,"p50":..}, ...}}
"""

import gzip
import json
import os
import statistics
import threading
import time
from typing import Any, Dict, List, Optional

from helpers import log, run_cmd


# ============================================================================
# Trace I/O
# ============================================================================

_REQUIRED_KEYS = {"t", "rate_kbps", "delay_ms", "jitter_ms", "loss_pct"}


def load_trace(path: str) -> List[Dict[str, float]]:
    """Read a .jsonl.gz trace file and return a list of TracePoint dicts."""
    points: List[Dict[str, float]] = []
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            pt = json.loads(line)
            points.append(pt)
    return points


def write_trace(path: str, points: List[Dict[str, float]]) -> None:
    """Write a list of TracePoint dicts to a .jsonl.gz file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt") as f:
        for pt in points:
            f.write(json.dumps(pt) + "\n")


def write_meta(path: str, meta: Dict[str, Any]) -> None:
    """Write a .meta.json sidecar file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)


def load_meta(path: str) -> Dict[str, Any]:
    """Read a .meta.json sidecar file."""
    with open(path) as f:
        return json.load(f)


def validate_trace(points: List[Dict[str, float]]) -> bool:
    """Check that a trace has valid structure."""
    if not points:
        return False
    for pt in points:
        if not _REQUIRED_KEYS.issubset(pt.keys()):
            return False
        if pt["rate_kbps"] <= 0:
            return False
    # Timestamps should be monotonically non-decreasing
    for i in range(1, len(points)):
        if points[i]["t"] < points[i - 1]["t"]:
            return False
    return True


# ============================================================================
# Trace environment discovery
# ============================================================================

def _format_rate(kbps: float) -> str:
    """Convert kbps to a tc-compatible rate string."""
    if kbps >= 1_000_000:
        return f"{kbps / 1_000_000:.0f}gbit"
    if kbps >= 1_000:
        return f"{kbps / 1_000:.0f}mbit"
    return f"{kbps:.0f}kbit"


def discover_trace_environments(
    traces_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Scan traces/ for .meta.json files and build environment dicts.

    Returns an empty list if the directory doesn't exist or has no traces.
    """
    if traces_dir is None:
        traces_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "traces"
        )
    if not os.path.isdir(traces_dir):
        return []

    envs: List[Dict[str, Any]] = []
    for root, _dirs, files in os.walk(traces_dir):
        for fname in sorted(files):
            if not fname.endswith(".meta.json"):
                continue
            meta_path = os.path.join(root, fname)
            try:
                meta = load_meta(meta_path)
            except (json.JSONDecodeError, OSError):
                continue

            trace_file = meta_path.replace(".meta.json", ".jsonl.gz")
            if not os.path.exists(trace_file):
                continue

            stats = meta.get("stats", {})
            rate_stats = stats.get("rate_kbps", {})
            delay_stats = stats.get("delay_ms", {})
            jitter_stats = stats.get("jitter_ms", {})
            loss_stats = stats.get("loss_pct", {})

            envs.append({
                "name": meta.get("name", fname.replace(".meta.json", "")),
                "type": "trace",
                "trace_file": trace_file,
                "trace_source": meta.get("source", "unknown"),
                "replay_interval": meta.get("interval_sec", 1.0),
                "burst": meta.get("burst", "64kb"),
                "tbf_latency": meta.get("tbf_latency", "200ms"),
                # Median values for strategy featurization
                "rate": _format_rate(rate_stats.get("p50", 10_000)),
                "delay": f"{delay_stats.get('p50', 20):.0f}ms",
                "jitter": f"{jitter_stats.get('p50', 0):.0f}ms",
                "loss": f"{loss_stats.get('mean', 0):.2f}%",
                "corrupt": "0%",
            })

    return envs


# ============================================================================
# Background tc replayer
# ============================================================================

class TraceReplayer:
    """Background daemon thread that cycles tc qdisc parameters during a test.

    Uses ``tc qdisc change`` (atomic, no packet disruption) to update the
    existing tbf + netem qdisc tree set up by Testbed.apply_environment().
    """

    def __init__(
        self,
        trace_points: List[Dict[str, float]],
        ns: str,
        dev: str,
        burst: str = "64kb",
        tbf_latency: str = "200ms",
        interval: float = 1.0,
        halve_impairments: bool = False,
        time_scale: float = 1.0,
    ):
        self.trace_points = trace_points
        self.ns = ns
        self.dev = dev
        self.burst = burst
        self.tbf_latency = tbf_latency
        self.interval = interval
        self.halve_impairments = halve_impairments
        self.time_scale = max(time_scale, 0.01)  # Prevent divide-by-zero
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._update_count = 0

    @property
    def update_count(self) -> int:
        return self._update_count

    def start(self) -> None:
        """Start the background replay thread."""
        self._stop.clear()
        self._update_count = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Signal the thread to stop and wait for it."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def _run(self) -> None:
        """Replay trace points, scaling time by time_scale factor.

        time_scale=1.0: real-time replay (1s trace = 1s wall-clock)
        time_scale=0.5: half-speed (1s trace = 2s wall-clock) — for slow LLMs
        time_scale=2.0: double-speed (1s trace = 0.5s wall-clock)
        """
        n = len(self.trace_points)
        if n == 0:
            return

        idx = 0
        self._apply_tc(self.trace_points[0])
        self._update_count = 1
        start_time = time.monotonic()

        # Scale the interval too — slower replay means less frequent updates
        scaled_interval = self.interval / self.time_scale

        while not self._stop.wait(scaled_interval):
            wall_elapsed = time.monotonic() - start_time
            # Convert wall-clock time to trace time
            trace_elapsed = wall_elapsed * self.time_scale

            # Walk forward to the trace point matching trace time
            while idx < n - 1 and self.trace_points[idx + 1]["t"] <= trace_elapsed:
                idx += 1

            # Loop trace for long-running tests
            if idx >= n - 1:
                idx = 0
                start_time = time.monotonic()

            self._apply_tc(self.trace_points[idx])
            self._update_count += 1

    def _apply_tc(self, pt: Dict[str, float]) -> None:
        """Issue tc qdisc change commands for one trace point."""
        rate_kbps = max(pt["rate_kbps"], 10)
        delay_ms = max(pt["delay_ms"], 0)
        jitter_ms = max(pt.get("jitter_ms", 0), 0)
        loss_pct = max(pt.get("loss_pct", 0), 0)

        # When shaping both directions, halve delay/jitter/loss per side
        # so round-trip totals match the trace values.
        if self.halve_impairments:
            delay_ms /= 2
            jitter_ms /= 2
            loss_pct /= 2

        # Update TBF rate
        run_cmd([
            "tc", "qdisc", "change", "dev", self.dev,
            "root", "handle", "1:",
            "tbf", "rate", f"{rate_kbps:.0f}kbit",
            "burst", self.burst, "latency", self.tbf_latency,
        ], ns=self.ns, check=False, capture=True, timeout=5)

        # Update netem delay/loss
        netem = [
            "tc", "qdisc", "change", "dev", self.dev,
            "parent", "1:1", "handle", "10:", "netem",
        ]
        if delay_ms > 0:
            netem += ["delay", f"{delay_ms:.1f}ms"]
            if jitter_ms > 0:
                netem += [f"{jitter_ms:.1f}ms"]
        if loss_pct > 0:
            netem += ["loss", "random", f"{loss_pct:.2f}%"]
        # netem needs at least one option; if delay=0 and loss=0, add 0ms delay
        if delay_ms <= 0 and loss_pct <= 0:
            netem += ["delay", "0ms"]

        run_cmd(netem, ns=self.ns, check=False, capture=True, timeout=5)
