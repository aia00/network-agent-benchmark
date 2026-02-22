"""Shared imports, data classes, and online utilities for all strategy modules."""

import json
import math
import os
import random
import re as _re
import subprocess
import threading
import urllib.request
import urllib.error
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import ipaddress

from config import (
    CLIENT_IP, CLIENT_MV, CLIENT_NS, SUBNET_MASK,
    ONLINE_CWND_CLAMP_OPTS, ONLINE_PACING_PCT_OPTS, ONLINE_RTO_MIN_OPTS,
    ONLINE_SNDBUF_OPTS, ONLINE_RCVBUF_OPTS,
)
from helpers import (
    log, run_cmd,
    parse_delay_to_ms, parse_loss_to_pct, parse_rate_to_bps,
)

# Subnet string for route manipulation (e.g. "192.168.10.0/24")
_CLIENT_NET = str(ipaddress.ip_network(f"{CLIENT_IP}/{SUBNET_MASK}", strict=False))

# High buffer ceiling so per-connection BPF SO_SNDBUF/SO_RCVBUF is not capped.
_SYSCTL_BUF_MAX = 128 << 20   # 128 MB


# ============================================================================
# Online action space
# ============================================================================

# 5 dynamic dimensions safe to adjust mid-connection.
_ONLINE_ACTIONS: List[Dict[str, Any]] = [
    {"cwnd_clamp": cwc, "pacing_pct": ppc, "rto_min": rtm,
     "sndbuf": sb, "rcvbuf": rb}
    for cwc in ONLINE_CWND_CLAMP_OPTS
    for ppc in ONLINE_PACING_PCT_OPTS
    for rtm in ONLINE_RTO_MIN_OPTS
    for sb in ONLINE_SNDBUF_OPTS
    for rb in ONLINE_RCVBUF_OPTS
]


class OnlineMetrics:
    """Per-RTT TCP metrics snapshot from the BPF ringbuf.

    Mirrors struct tcp_metrics in sock_ops.c.
    """
    __slots__ = (
        "timestamp_ns", "bytes_acked", "bytes_received",
        "srtt_us", "snd_cwnd", "snd_ssthresh",
        "packets_out", "retrans_out", "total_retrans",
        "lost_out", "sacked_out",
        "rate_delivered", "rate_interval_us",
        "mss_cache", "data_segs_out",
        "local_port", "remote_port",
    )

    def __init__(self, **kw):
        for s in self.__slots__:
            setattr(self, s, kw.get(s, 0))

    @classmethod
    def from_json(cls, d: Dict[str, Any]) -> "OnlineMetrics":
        return cls(**{k: d.get(k, 0) for k in cls.__slots__})


class OnlineParams:
    """Dynamic tuning parameters written to the BPF tune_map per-RTT.

    These are the 7 dimensions safe to change mid-connection.
    Online agents adjust the 5 in the action space; delack_max and
    tcp_nodelay are carried from initial values.
    """
    __slots__ = (
        "cwnd_clamp", "rto_min_us", "delack_max_us", "tcp_nodelay",
        "sndbuf", "rcvbuf", "pacing_rate",
    )

    def __init__(self, cwnd_clamp=0, rto_min_us=0, delack_max_us=0,
                 tcp_nodelay=0, sndbuf=0, rcvbuf=0, pacing_rate=0):
        self.cwnd_clamp = cwnd_clamp
        self.rto_min_us = rto_min_us
        self.delack_max_us = delack_max_us
        self.tcp_nodelay = tcp_nodelay
        self.sndbuf = sndbuf
        self.rcvbuf = rcvbuf
        self.pacing_rate = pacing_rate


def featurize_online(
    m: OnlineMetrics,
    prev: Optional[OnlineMetrics],
    env_rate_bps: float,
) -> List[float]:
    """Compute 10-dimensional feature vector from per-RTT metrics.

    Features:
        0. srtt_norm        — smoothed RTT normalised by log scale
        1. cwnd_norm        — log(cwnd) / 15
        2. slow_start       — 1 if cwnd < ssthresh, else 0
        3. pipe_util        — packets_out / max(cwnd, 1)
        4. loss_rate        — lost_out / max(packets_out, 1)
        5. cum_loss_rate    — total_retrans / max(data_segs_out, 1)
        6. delivery_rate    — normalised delivery rate
        7. delta_throughput — throughput change from previous sample
        8. sacked_ratio     — sacked_out / max(packets_out, 1)
        9. lost_ratio       — retrans_out / max(packets_out, 1)
    """
    srtt_norm = math.log1p(m.srtt_us) / 20.0
    cwnd_norm = math.log1p(m.snd_cwnd) / 15.0
    slow_start = 1.0 if m.snd_cwnd < m.snd_ssthresh else 0.0
    pipe_util = m.packets_out / max(m.snd_cwnd, 1)
    loss_rate = m.lost_out / max(m.packets_out, 1)
    cum_loss = m.total_retrans / max(m.data_segs_out, 1)

    # Delivery rate: rate_delivered packets in rate_interval_us microseconds
    if m.rate_interval_us > 0 and m.mss_cache > 0:
        delivery_bps = (m.rate_delivered * m.mss_cache * 8
                        / (m.rate_interval_us / 1e6))
        delivery_norm = delivery_bps / max(env_rate_bps, 1e6)
    else:
        delivery_norm = 0.0

    # Delta throughput: change in bytes_acked between samples
    if prev is not None and prev.timestamp_ns > 0:
        dt_ns = m.timestamp_ns - prev.timestamp_ns
        if dt_ns > 0:
            delta_bytes = m.bytes_acked - prev.bytes_acked
            delta_bps = delta_bytes * 8 / (dt_ns / 1e9)
            delta_tput = delta_bps / max(env_rate_bps, 1e6)
        else:
            delta_tput = 0.0
    else:
        delta_tput = 0.0

    sacked_ratio = m.sacked_out / max(m.packets_out, 1)
    lost_ratio = m.retrans_out / max(m.packets_out, 1)

    return [srtt_norm, cwnd_norm, slow_start, pipe_util, loss_rate,
            cum_loss, delivery_norm, delta_tput, sacked_ratio, lost_ratio]


def compute_online_reward(
    m: OnlineMetrics,
    prev: Optional[OnlineMetrics],
    env_rate_bps: float,
) -> float:
    """Compute scalar reward for online agent.

    reward = throughput_fraction - 0.5 * delta_retransmits

    throughput_fraction is the instantaneous delivery rate as a fraction
    of the configured link rate.  delta_retransmits penalises new losses.
    """
    # Throughput fraction from delivery rate
    if m.rate_interval_us > 0 and m.mss_cache > 0:
        delivery_bps = (m.rate_delivered * m.mss_cache * 8
                        / (m.rate_interval_us / 1e6))
        tput_frac = min(delivery_bps / max(env_rate_bps, 1e6), 2.0)
    else:
        tput_frac = 0.0

    # Delta retransmits
    if prev is not None:
        delta_retrans = max(m.total_retrans - prev.total_retrans, 0)
    else:
        delta_retrans = 0

    return tput_frac - 0.5 * delta_retrans


def get_initial_online_params(env: Dict[str, str]) -> Dict[str, Any]:
    """Compute initial (connection-start) params using Adaptive_Heuristic logic.

    Returns dict with all 9 static dimensions (used for initial BPF map write)
    plus the env_rate_bps for pacing conversion.
    """
    delay = parse_delay_to_ms(env["delay"])
    loss = parse_loss_to_pct(env["loss"])
    rate = parse_rate_to_bps(env["rate"])

    cc = "bbr" if delay >= 50 or loss >= 1.0 else (
        "cubic" if rate >= 1e9 and delay < 5 and loss < 0.1 else "bbr")
    sndbuf = 16 << 20 if delay >= 100 else (4 << 20 if delay >= 20 else 0)
    rcvbuf = sndbuf
    initcwnd = 64 if rate >= 1e9 or delay >= 50 else (
        40 if rate >= 100e6 else 20)
    cwnd_clamp = 200 if loss >= 1.0 or rate < 10e6 else (
        500 if loss >= 0.5 else 0)
    rto_min = 50000 if delay < 20 else (100000 if delay < 100 else 0)
    delack_max = 25000 if delay < 50 else 0
    tcp_nodelay = 1 if delay < 50 and loss < 0.5 else 0
    pacing_pct = 100 if cc != "bbr" and loss >= 0.5 else 0

    return {
        "cc": cc, "sndbuf": sndbuf, "rcvbuf": rcvbuf,
        "initcwnd": initcwnd, "cwnd_clamp": cwnd_clamp,
        "rto_min": rto_min, "delack_max": delack_max,
        "tcp_nodelay": tcp_nodelay, "pacing_pct": pacing_pct,
        "env_rate_bps": rate,
    }


def heuristic_online_action(m: OnlineMetrics, env_rate_bps: float) -> Dict[str, Any]:
    """Compute a reasonable online action based on current TCP metrics.

    This provides a warm-start for RL agents instead of random exploration.
    Uses simple rules derived from TCP congestion control principles:
    - High RTT or loss → reduce cwnd_clamp, enable pacing
    - Low RTT, no loss → relax constraints
    - Buffer sizing based on BDP estimation
    """
    # Extract key signals
    rtt_ms = m.srtt_us / 1000.0
    cwnd = m.snd_cwnd
    loss_rate = m.lost_out / max(m.packets_out, 1)
    retrans_rate = m.total_retrans / max(m.data_segs_out, 1)

    # Estimate BDP (bandwidth-delay product) in packets
    # delivery_rate in bytes/sec, RTT in ms
    if m.rate_interval_us > 0 and m.mss_cache > 0:
        delivery_bps = (m.rate_delivered * m.mss_cache * 8
                        / (m.rate_interval_us / 1e6))
    else:
        delivery_bps = env_rate_bps * 0.5  # conservative estimate

    bdp_bytes = delivery_bps * (rtt_ms / 1000.0) / 8
    bdp_packets = bdp_bytes / max(m.mss_cache, 1460)

    # --- cwnd_clamp ---
    # If loss or retransmit rate high, clamp cwnd
    if loss_rate > 0.05 or retrans_rate > 0.1:
        cwnd_clamp = 200  # aggressive clamp
    elif loss_rate > 0.01 or retrans_rate > 0.02:
        cwnd_clamp = 500  # moderate clamp
    elif cwnd > bdp_packets * 2:
        cwnd_clamp = 1000  # cwnd seems inflated
    else:
        cwnd_clamp = 0  # no clamp needed

    # --- pacing_pct ---
    # Enable pacing if seeing loss or high RTT variance
    if loss_rate > 0.01 or retrans_rate > 0.02:
        pacing_pct = 80  # pace below line rate
    elif rtt_ms > 100:
        pacing_pct = 100  # pace at line rate for high-latency
    else:
        pacing_pct = 0  # let TCP self-pace

    # --- rto_min ---
    # Lower RTO for low-latency links
    if rtt_ms < 10:
        rto_min = 50_000  # 50ms
    elif rtt_ms < 50:
        rto_min = 100_000  # 100ms
    else:
        rto_min = 200_000  # 200ms for high latency

    # --- buffer sizing ---
    # Size buffers to ~2x BDP
    target_buf = int(bdp_bytes * 2)
    if target_buf > 16 << 20:
        sndbuf = 32 << 20
        rcvbuf = 16 << 20
    elif target_buf > 4 << 20:
        sndbuf = 16 << 20
        rcvbuf = 4 << 20
    elif target_buf > 1 << 20:
        sndbuf = 4 << 20
        rcvbuf = 4 << 20
    else:
        sndbuf = 0  # use default
        rcvbuf = 0

    return {
        "cwnd_clamp": cwnd_clamp,
        "pacing_pct": pacing_pct,
        "rto_min": rto_min,
        "sndbuf": sndbuf,
        "rcvbuf": rcvbuf,
    }


def _snap_to_action_space(action: Dict[str, Any]) -> int:
    """Snap a heuristic action dict to the nearest valid action index."""
    best_idx = 0
    best_dist = float('inf')

    for idx, a in enumerate(_ONLINE_ACTIONS):
        dist = (
            abs(a["cwnd_clamp"] - action["cwnd_clamp"]) / 500 +
            abs(a["pacing_pct"] - action["pacing_pct"]) / 25 +
            abs(a["rto_min"] - action["rto_min"]) / 50000 +
            abs(a["sndbuf"] - action["sndbuf"]) / (8 << 20) +
            abs(a["rcvbuf"] - action["rcvbuf"]) / (8 << 20)
        )
        if dist < best_dist:
            best_dist = dist
            best_idx = idx

    return best_idx


# Ordinal encoding for state buckets (used for Manhattan distance in ICL)
_STATE_BUCKET_ORDER = {
    "low_rtt(<10ms)": 0, "medium_rtt(10-50ms)": 1,
    "high_rtt(50-150ms)": 2, "very_high_rtt(>150ms)": 3,
    "small_cwnd(<20)": 0, "medium_cwnd(20-100)": 1,
    "large_cwnd(100-500)": 2, "very_large_cwnd(>500)": 3,
    "no_loss(<1%)": 0, "low_loss(1-5%)": 1,
    "medium_loss(5-15%)": 2, "high_loss(>15%)": 3,
}
