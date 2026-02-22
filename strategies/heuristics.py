"""Heuristic strategies: fixed baseline, eBPF tuning, and 6 named strategies."""

from typing import Any, Dict

from config import CLIENT_MV
from helpers import log, run_cmd, parse_delay_to_ms, parse_loss_to_pct, parse_rate_to_bps
from strategies._common import _SYSCTL_BUF_MAX, _CLIENT_NET


# ============================================================================
# Fixed baseline — sysctl/ethtool settings not controlled by eBPF
# ============================================================================

def _apply_fixed_baseline(phy_iface: str, client_ns: str) -> None:
    """Apply the fixed sysctl/ethtool baseline.

    CC and buffers are now per-connection via eBPF.  The baseline just ensures
    kernel modules are loaded, buffer ceilings are high, and offloads are on.
    """
    # CC modules are preloaded in topology.preflight() before eBPF init
    # (modprobe can deadlock after BPF sock_ops is attached on kernel 6.18+).
    # Default system CC (BPF overrides per-connection)
    run_cmd(["sysctl", "-w", "net.ipv4.tcp_congestion_control=cubic"],
            ns=client_ns, check=False, capture=True)
    # High buffer ceilings — BPF SO_SNDBUF/SO_RCVBUF sets per-socket within these limits
    for key in ["net.core.rmem_max", "net.core.wmem_max"]:
        run_cmd(["sysctl", "-w", f"{key}={_SYSCTL_BUF_MAX}"],
                ns=client_ns, check=False, capture=True)
    run_cmd(["sysctl", "-w",
             f"net.ipv4.tcp_rmem=4096 131072 {_SYSCTL_BUF_MAX}"],
            ns=client_ns, check=False, capture=True)
    run_cmd(["sysctl", "-w",
             f"net.ipv4.tcp_wmem=4096 131072 {_SYSCTL_BUF_MAX}"],
            ns=client_ns, check=False, capture=True)
    # Offloads always on
    for feat in ["tso", "gso", "gro"]:
        run_cmd(["ethtool", "-K", phy_iface, feat, "on"],
                check=False, capture=True)
    run_cmd(["sysctl", "-w", "net.ipv4.tcp_slow_start_after_idle=1"],
            ns=client_ns, check=False, capture=True)


# ============================================================================
# eBPF-only tuning knob
# ============================================================================

def _apply_ebpf_tuning(
    phy_iface: str, client_ns: str,
    cc: str = "", sndbuf: int = 0, rcvbuf: int = 0,
    initcwnd: int = 10, cwnd_clamp: int = 0,
    rto_min: int = 0, delack_max: int = 0, tcp_nodelay: int = 0,
    pacing_pct: int = 0, env_rate_bps: float = 0,
) -> Dict[str, Any]:
    """Apply fixed baseline + eBPF per-connection parameters.

    All 9 tunable dimensions are set via the BPF sock_ops program:
    cc, sndbuf, rcvbuf, initcwnd, cwnd_clamp, rto_min, delack_max,
    tcp_nodelay, pacing_rate.  pacing_pct is converted to an absolute
    bytes/sec rate using env_rate_bps.
    initcwnd is also set via ip-route as a fallback when eBPF is unavailable.

    Returns the action dict with all applied parameters.
    """
    from strategies.dispatch import get_bpf_tuner

    _apply_fixed_baseline(phy_iface, client_ns)
    # initcwnd via ip-route (fallback; eBPF will also set it per-connection)
    run_cmd(["ip", "route", "change", _CLIENT_NET,
             "dev", CLIENT_MV, "initcwnd", str(initcwnd)],
            ns=client_ns, check=False, capture=True)
    # Resolve pacing percentage to absolute bytes/sec
    pacing_rate = int(env_rate_bps * pacing_pct / 800) if pacing_pct > 0 else 0
    # eBPF per-connection tuning (when loaded)
    _bpf_tuner = get_bpf_tuner()
    if _bpf_tuner is not None and _bpf_tuner.available:
        _bpf_tuner.set_params(
            initcwnd=initcwnd, cwnd_clamp=cwnd_clamp,
            rto_min_us=rto_min, delack_max_us=delack_max,
            tcp_nodelay=tcp_nodelay, cc_algo=cc, sndbuf=sndbuf,
            rcvbuf=rcvbuf, pacing_rate=pacing_rate,
        )
    # Return the applied action for logging
    return {
        "cc": cc or "cubic",
        "sndbuf": sndbuf,
        "rcvbuf": rcvbuf,
        "initcwnd": initcwnd,
        "cwnd_clamp": cwnd_clamp,
        "rto_min": rto_min,
        "delack_max": delack_max,
        "tcp_nodelay": tcp_nodelay,
        "pacing_pct": pacing_pct,
        "pacing_rate": pacing_rate,
    }


# ============================================================================
# Heuristic strategies (eBPF-only dimensions)
# ============================================================================

def apply_default(env, phy_iface, nic_defaults, client_ns) -> Dict[str, Any]:
    """Cubic, auto buffers, all eBPF knobs at defaults."""
    return _apply_ebpf_tuning(phy_iface, client_ns, cc="cubic",
                              env_rate_bps=parse_rate_to_bps(env["rate"]))


def apply_bbr_always(env, phy_iface, nic_defaults, client_ns) -> Dict[str, Any]:
    """BBR, auto buffers, larger initcwnd for faster startup."""
    return _apply_ebpf_tuning(phy_iface, client_ns, cc="bbr", initcwnd=20,
                              env_rate_bps=parse_rate_to_bps(env["rate"]))


def apply_aggressive(env, phy_iface, nic_defaults, client_ns) -> Dict[str, Any]:
    """BBR, 16MB buffers, max initcwnd, fast retransmit, nodelay."""
    return _apply_ebpf_tuning(phy_iface, client_ns,
                              cc="bbr", sndbuf=16 << 20, rcvbuf=16 << 20,
                              initcwnd=64, cwnd_clamp=0,
                              rto_min=50000, delack_max=25000, tcp_nodelay=1,
                              env_rate_bps=parse_rate_to_bps(env["rate"]))


def apply_conservative(env, phy_iface, nic_defaults, client_ns) -> Dict[str, Any]:
    """Cubic, auto buffers, small initcwnd, tight cwnd cap, link-rate pacing."""
    return _apply_ebpf_tuning(phy_iface, client_ns,
                              cc="cubic", initcwnd=10, cwnd_clamp=200,
                              pacing_pct=100,
                              env_rate_bps=parse_rate_to_bps(env["rate"]))


def apply_latency_optimized(env, phy_iface, nic_defaults, client_ns) -> Dict[str, Any]:
    """Adapt all eBPF params based on delay bracket."""
    delay = parse_delay_to_ms(env["delay"])
    rate = parse_rate_to_bps(env["rate"])
    if delay < 10:
        # Low delay: cubic (good for LAN), fast RTO, nodelay
        return _apply_ebpf_tuning(phy_iface, client_ns,
                                  cc="cubic", initcwnd=20, rto_min=50000,
                                  delack_max=25000, tcp_nodelay=1,
                                  env_rate_bps=rate)
    elif delay < 100:
        # Medium delay: BBR, larger initcwnd, faster RTO
        return _apply_ebpf_tuning(phy_iface, client_ns,
                                  cc="bbr", sndbuf=4 << 20, rcvbuf=4 << 20,
                                  initcwnd=40, rto_min=100000,
                                  delack_max=25000, tcp_nodelay=1,
                                  env_rate_bps=rate)
    else:
        # High delay: BBR, big buffers, big initcwnd, default RTO
        return _apply_ebpf_tuning(phy_iface, client_ns,
                                  cc="bbr", sndbuf=16 << 20, rcvbuf=16 << 20,
                                  initcwnd=64, cwnd_clamp=0,
                                  env_rate_bps=rate)


def apply_smart_heuristic(env, phy_iface, nic_defaults, client_ns) -> Dict[str, Any]:
    """Combined heuristic: adapts all 9 eBPF dimensions to environment."""
    delay = parse_delay_to_ms(env["delay"])
    loss = parse_loss_to_pct(env["loss"])
    rate = parse_rate_to_bps(env["rate"])

    # CC: BBR for lossy/high-delay, cubic for clean LANs
    if delay >= 50 or loss >= 1.0:
        cc = "bbr"
    elif rate >= 1e9 and delay < 5 and loss < 0.1:
        cc = "cubic"
    else:
        cc = "bbr"

    # sndbuf: scale with BDP
    if delay >= 100:
        sndbuf = 16 << 20
    elif delay >= 20:
        sndbuf = 4 << 20
    else:
        sndbuf = 0  # auto-tune

    # rcvbuf: mirror sndbuf scaling (receive window limits throughput)
    rcvbuf = sndbuf

    # initcwnd: larger for high-BDP paths
    if rate >= 1e9 or delay >= 50:
        initcwnd = 64
    elif rate >= 100e6:
        initcwnd = 40
    else:
        initcwnd = 20

    # cwnd_clamp: cap on lossy or slow links
    if loss >= 1.0 or rate < 10e6:
        cwnd_clamp = 200
    elif loss >= 0.5:
        cwnd_clamp = 500
    else:
        cwnd_clamp = 0

    # rto_min: faster on low-delay links
    rto_min = 50000 if delay < 20 else (100000 if delay < 100 else 0)

    # delack_max: shorter on low-delay links
    delack_max = 25000 if delay < 50 else 0

    # tcp_nodelay: enable for low-delay, low-loss paths
    tcp_nodelay = 1 if delay < 50 and loss < 0.5 else 0

    # pacing: pace non-BBR CCs on lossy links to reduce bursts
    pacing_pct = 100 if cc != "bbr" and loss >= 0.5 else 0

    return _apply_ebpf_tuning(phy_iface, client_ns,
                              cc=cc, sndbuf=sndbuf, rcvbuf=rcvbuf,
                              initcwnd=initcwnd, cwnd_clamp=cwnd_clamp,
                              rto_min=rto_min, delack_max=delack_max,
                              tcp_nodelay=tcp_nodelay,
                              pacing_pct=pacing_pct, env_rate_bps=rate)


_HEURISTICS = {
    "Default":           apply_default,
    "BBR_Always":        apply_bbr_always,
    "MaxThroughput":       apply_aggressive,
    "Conservative":        apply_conservative,
    "Delay_Adaptive":      apply_latency_optimized,
    "Adaptive_Heuristic":  apply_smart_heuristic,
}
