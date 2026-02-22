"""
Generate synthetic high-throughput network traces using stochastic models.

Fills the gap between real-world trace datasets (max ~400 Mbps) and the
benchmark's static high-bandwidth environments (up to 10 Gbps).

Models:
  - Ornstein-Uhlenbeck (OU) process for bandwidth fluctuations (mean-reverting)
  - Two-state Markov chain for mmWave blockage events
  - Correlated jitter via AR(1) on the delay baseline

No external dependencies beyond the standard library.
"""

import math
import os
import random
from typing import Any, Dict, List, Optional

from converters.common import compute_trace_stats

# ---------------------------------------------------------------------------
# Profile definitions covering 500 Mbps – 10 Gbps
# ---------------------------------------------------------------------------
PROFILES: List[Dict[str, Any]] = [
    {
        "name": "Synthetic_5G_mmWave_Stationary",
        "tag": "5g_mmwave_static",
        "description": "Stationary user near mmWave gNB, line-of-sight",
        "rate_mean_mbps": 2000,
        "rate_std_mbps": 300,
        "rate_min_mbps": 500,
        "delay_base_ms": 6.0,
        "jitter_ms": 1.5,
        "loss_pct": 0.1,
        "burst": "128kb",
        "tbf_latency": "100ms",
        "blockage": False,
    },
    {
        "name": "Synthetic_5G_mmWave_Pedestrian",
        "tag": "5g_mmwave_walk",
        "description": "Walking user, intermittent mmWave blockage events",
        "rate_mean_mbps": 1500,
        "rate_std_mbps": 400,
        "rate_min_mbps": 50,
        "delay_base_ms": 8.0,
        "jitter_ms": 3.0,
        "loss_pct": 0.5,
        "burst": "128kb",
        "tbf_latency": "150ms",
        "blockage": True,
        "blockage_rate_mbps": 80,
        "blockage_delay_ms": 25.0,
        "blockage_loss_pct": 3.0,
        "p_block": 0.05,       # per-second probability of entering blockage
        "p_recover": 0.30,     # per-second probability of leaving blockage
    },
    {
        "name": "Synthetic_5G_mmWave_Vehicle",
        "tag": "5g_mmwave_drive",
        "description": "Vehicular user, frequent handovers and blockage",
        "rate_mean_mbps": 1000,
        "rate_std_mbps": 500,
        "rate_min_mbps": 20,
        "delay_base_ms": 10.0,
        "jitter_ms": 5.0,
        "loss_pct": 1.0,
        "burst": "128kb",
        "tbf_latency": "200ms",
        "blockage": True,
        "blockage_rate_mbps": 50,
        "blockage_delay_ms": 40.0,
        "blockage_loss_pct": 5.0,
        "p_block": 0.08,
        "p_recover": 0.25,
    },
    {
        "name": "Synthetic_Datacenter_10G",
        "tag": "dc_10g",
        "description": "Intra-datacenter 10 GbE link with micro-congestion bursts",
        "rate_mean_mbps": 8000,
        "rate_std_mbps": 800,
        "rate_min_mbps": 3000,
        "delay_base_ms": 0.3,
        "jitter_ms": 0.05,
        "loss_pct": 0.001,
        "burst": "256kb",
        "tbf_latency": "50ms",
        "blockage": False,
    },
    {
        "name": "Synthetic_WAN_Fiber_1G",
        "tag": "wan_1g",
        "description": "Cross-region 1G fiber WAN with moderate congestion",
        "rate_mean_mbps": 800,
        "rate_std_mbps": 150,
        "rate_min_mbps": 300,
        "delay_base_ms": 35.0,
        "jitter_ms": 3.0,
        "loss_pct": 0.05,
        "burst": "128kb",
        "tbf_latency": "200ms",
        "blockage": False,
    },
    {
        "name": "Synthetic_WAN_Fiber_10G",
        "tag": "wan_10g",
        "description": "Long-haul 10G fiber backbone, shared capacity",
        "rate_mean_mbps": 6000,
        "rate_std_mbps": 1500,
        "rate_min_mbps": 2000,
        "delay_base_ms": 25.0,
        "jitter_ms": 2.0,
        "loss_pct": 0.02,
        "burst": "256kb",
        "tbf_latency": "100ms",
        "blockage": False,
    },
    {
        "name": "Synthetic_Campus_WiFi6E",
        "tag": "wifi6e",
        "description": "WiFi 6E (6 GHz band) with moderate interference",
        "rate_mean_mbps": 1200,
        "rate_std_mbps": 350,
        "rate_min_mbps": 200,
        "delay_base_ms": 3.0,
        "jitter_ms": 1.5,
        "loss_pct": 0.3,
        "burst": "64kb",
        "tbf_latency": "150ms",
        "blockage": False,
    },
]


# ---------------------------------------------------------------------------
# Ornstein-Uhlenbeck process
# ---------------------------------------------------------------------------

def _ou_step(
    x: float,
    mu: float,
    theta: float,
    sigma: float,
    dt: float,
    rng: random.Random,
) -> float:
    """One Euler-Maruyama step of an OU process: dX = θ(μ-X)dt + σdW."""
    dw = rng.gauss(0, math.sqrt(dt))
    return x + theta * (mu - x) * dt + sigma * dw


# ---------------------------------------------------------------------------
# Trace generation
# ---------------------------------------------------------------------------

def _generate_trace(
    profile: Dict[str, Any],
    duration_sec: int,
    rng: random.Random,
) -> List[Dict[str, float]]:
    """Generate a single trace from a profile using stochastic models."""
    mu = profile["rate_mean_mbps"] * 1000.0       # kbps
    sigma = profile["rate_std_mbps"] * 1000.0      # kbps
    rate_min = profile["rate_min_mbps"] * 1000.0   # kbps
    delay_base = profile["delay_base_ms"]
    jitter_base = profile["jitter_ms"]
    loss_base = profile["loss_pct"]

    # OU parameters: theta controls mean-reversion speed
    # Higher theta = faster reversion = less autocorrelation
    theta = 0.5   # moderate mean reversion
    dt = 1.0       # 1 second steps

    has_blockage = profile.get("blockage", False)
    p_block = profile.get("p_block", 0.0)
    p_recover = profile.get("p_recover", 1.0)
    block_rate = profile.get("blockage_rate_mbps", 50) * 1000.0
    block_delay = profile.get("blockage_delay_ms", 30.0)
    block_loss = profile.get("blockage_loss_pct", 3.0)

    blocked = False
    rate = mu  # start at mean

    points = []
    for t in range(duration_sec):
        # Markov blockage state transitions
        if has_blockage:
            if blocked:
                if rng.random() < p_recover:
                    blocked = False
                    rate = mu * 0.7  # recover to slightly below mean
            else:
                if rng.random() < p_block:
                    blocked = True

        if blocked:
            # During blockage: low, noisy throughput
            rate = _ou_step(rate, block_rate, 1.0, block_rate * 0.3, dt, rng)
            rate = max(rate, 10.0)  # floor at 10 kbps
            delay = block_delay + rng.gauss(0, block_delay * 0.2)
            jitter = abs(rng.gauss(jitter_base * 3, jitter_base))
            loss = block_loss + abs(rng.gauss(0, block_loss * 0.3))
        else:
            # Normal: OU process for bandwidth
            rate = _ou_step(rate, mu, theta, sigma, dt, rng)
            rate = max(rate, rate_min)
            delay = delay_base + rng.gauss(0, jitter_base * 0.5)
            jitter = abs(rng.gauss(jitter_base, jitter_base * 0.3))
            loss = max(0.0, loss_base + rng.gauss(0, loss_base * 0.5))

        delay = max(delay, 0.01)  # floor at 10 μs

        points.append({
            "t": float(t),
            "rate_kbps": round(rate, 2),
            "delay_ms": round(delay, 3),
            "jitter_ms": round(jitter, 3),
            "loss_pct": round(loss, 4),
        })

    return points


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def convert(
    output_dir: str,
    profiles: Optional[List[Dict[str, Any]]] = None,
    duration_sec: int = 60,
    seed: int = 42,
) -> List[str]:
    """Generate synthetic high-throughput traces.

    Args:
        output_dir:   Directory to write .jsonl.gz and .meta.json files.
        profiles:     List of profile dicts (defaults to PROFILES).
        duration_sec: Seconds of trace data per profile.
        seed:         RNG seed for reproducibility.

    Returns:
        List of generated .meta.json paths.
    """
    from trace_replay import write_trace, write_meta

    if profiles is None:
        profiles = PROFILES

    generated = []
    rng = random.Random(seed)

    for profile in profiles:
        name = profile["name"]
        points = _generate_trace(profile, duration_sec, rng)

        trace_path = os.path.join(output_dir, f"{name}.jsonl.gz")
        meta_path = os.path.join(output_dir, f"{name}.meta.json")

        write_trace(trace_path, points)

        stats = compute_trace_stats(points)
        write_meta(meta_path, {
            "source": "synthetic",
            "name": name,
            "profile": {
                "tag": profile["tag"],
                "description": profile["description"],
                "model": "ornstein_uhlenbeck",
                "seed": seed,
            },
            "duration_sec": float(duration_sec),
            "point_count": len(points),
            "interval_sec": 1.0,
            "has_native_delay": True,
            "has_native_loss": True,
            "burst": profile["burst"],
            "tbf_latency": profile["tbf_latency"],
            "stats": stats,
        })
        generated.append(meta_path)
        print(f"  Synthetic: {name} ({len(points)} points, "
              f"avg {stats['rate_kbps']['mean']:.0f} kbps = "
              f"{stats['rate_kbps']['mean'] / 1000:.0f} Mbps)")

    return generated
