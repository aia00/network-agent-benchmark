#!/usr/bin/env python3
"""
Stability and validation tests for the benchmark framework.

Unit tests (no root):
    python3 test_stability.py

Integration tests (root required):
    sudo python3 test_stability.py --integration
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from typing import List

# Ensure imports work when running from the network/ directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from helpers import parse_rate_to_bps, parse_delay_to_ms, parse_loss_to_pct
from config import (
    ALL_STRATEGIES, ALL_ENVIRONMENTS, ENVIRONMENTS, TRACE_ENVIRONMENTS,
    TRAFFIC_PATTERNS, CLIENT_NS, SERVER_NS, CLIENT_MV, SERVER_MV,
)
from strategies import (
    _HEURISTICS, is_online_strategy, create_online_agent,
    OnlineBandit, OnlineTD, OnlineLLM, OnlineMetrics, OnlineParams,
    StaticDefault, StaticHeuristic, StaticRandom,
    _ONLINE_ACTIONS,
    featurize_online, compute_online_reward, get_initial_online_params,
    heuristic_online_action, _snap_to_action_space,
)

PASS = 0
FAIL = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  PASS  {name}")
    else:
        FAIL += 1
        msg = f"  FAIL  {name}"
        if detail:
            msg += f"  ({detail})"
        print(msg)


# ============================================================================
# Unit tests — no root needed
# ============================================================================

def test_parsers() -> None:
    print("\n--- Parser unit tests ---")

    check("rate: 1gbit",   parse_rate_to_bps("1gbit") == 1e9)
    check("rate: 10gbit",  parse_rate_to_bps("10gbit") == 10e9)
    check("rate: 500mbit", parse_rate_to_bps("500mbit") == 500e6)
    check("rate: 2mbit",   parse_rate_to_bps("2mbit") == 2e6)
    check("rate: garbage",  parse_rate_to_bps("fast") == 0.0)

    check("delay: 600ms", parse_delay_to_ms("600ms") == 600.0)
    check("delay: 0.1ms", parse_delay_to_ms("0.1ms") == 0.1)
    check("delay: 2s",    parse_delay_to_ms("2s") == 2000.0)
    check("delay: 50us",  abs(parse_delay_to_ms("50us") - 0.05) < 1e-9)
    check("delay: empty",  parse_delay_to_ms("") == 0.0)

    check("loss: 5%",   parse_loss_to_pct("5%") == 5.0)
    check("loss: 0.01%", parse_loss_to_pct("0.01%") == 0.01)
    check("loss: 0%",   parse_loss_to_pct("0%") == 0.0)


def test_environment_matrix() -> None:
    print("\n--- Environment matrix validation ---")
    names = [e["name"] for e in ENVIRONMENTS]
    check("18 environments", len(ENVIRONMENTS) == 18,
          f"got {len(ENVIRONMENTS)}")
    check("unique names", len(names) == len(set(names)))

    required_keys = {"name", "rate", "burst", "tbf_latency",
                     "delay", "jitter", "loss", "corrupt"}
    for env in ENVIRONMENTS:
        ok = required_keys.issubset(env.keys())
        check(f"keys: {env['name']}", ok,
              f"missing {required_keys - env.keys()}" if not ok else "")

    # Verify burst is at least MTU (1500 bytes) worth
    for env in ENVIRONMENTS:
        rate = parse_rate_to_bps(env["rate"])
        # burst string like "256kb" -> at least 1500
        check(f"rate parseable: {env['name']}", rate > 0)


def test_traffic_patterns() -> None:
    print("\n--- Traffic pattern validation ---")
    check("7 patterns", len(TRAFFIC_PATTERNS) == 7,
          f"got {len(TRAFFIC_PATTERNS)}")
    for pat in TRAFFIC_PATTERNS:
        check(f"has duration: {pat['name']}", pat["duration"] > 0)
        check(f"has protocol: {pat['name']}", pat["protocol"] in ("tcp", "udp"))
        check(f"has iperf_args: {pat['name']}", len(pat["iperf_args"]) > 0)


def test_strategy_registry() -> None:
    print("\n--- Strategy registry ---")
    for name in ALL_STRATEGIES:
        if is_online_strategy(name):
            agent = create_online_agent(name)
            check(f"Online agent creatable: {name}", agent is not None)
        else:
            check(f"heuristic registered: {name}", name in _HEURISTICS)


def test_version_parsing() -> None:
    """Test kernel and iperf3 version parsing helpers."""
    print("\n--- Version parsing ---")
    from topology import _parse_kernel_version, _parse_iperf3_version

    # Kernel version parsing
    check("kver 5.15.0-100-generic",
          _parse_kernel_version("5.15.0-100-generic") == (5, 15))
    check("kver 6.8.0-90-generic",
          _parse_kernel_version("6.8.0-90-generic") == (6, 8))
    check("kver 4.19.0",
          _parse_kernel_version("4.19.0") == (4, 19))
    check("kver empty",
          _parse_kernel_version("") == (0, 0))
    check("kver garbage",
          _parse_kernel_version("not-a-version") == (0, 0))
    check("kver 5.6+ check pass",
          _parse_kernel_version("5.6.0-generic") >= (5, 6))
    check("kver 5.4 check fail",
          _parse_kernel_version("5.4.0-generic") < (5, 6))

    # iperf3 version parsing
    check("iperf3 3.16",
          _parse_iperf3_version("iperf 3.16 (cJSON 1.7.17)") == (3, 16, 0))
    check("iperf3 3.7.0",
          _parse_iperf3_version("iperf 3.7") == (3, 7, 0))
    check("iperf3 3.6.0",
          _parse_iperf3_version("iperf 3.6") == (3, 6, 0))
    check("iperf3 3.9.1",
          _parse_iperf3_version("iperf 3.9.1 (other stuff)") == (3, 9, 1))
    check("iperf3 empty",
          _parse_iperf3_version("") == (0, 0, 0))
    check("iperf3 garbage",
          _parse_iperf3_version("not iperf at all") == (0, 0, 0))
    check("iperf3 3.7+ check pass",
          _parse_iperf3_version("iperf 3.7") >= (3, 7, 0))
    check("iperf3 3.6 check fail",
          _parse_iperf3_version("iperf 3.6") < (3, 7, 0))


def test_testbed_robustness() -> None:
    """Test Testbed robustness attributes and IFB fallback state."""
    print("\n--- Testbed robustness ---")
    from topology import Testbed

    tb = Testbed("fake0")
    check("default kernel_version", tb.kernel_version == (0, 0))
    check("default iperf3_version", tb.iperf3_version == (0, 0, 0))
    check("default ifb_available", tb._ifb_available is False)
    check("default shaping_pairs empty", tb._shaping_pairs == [])


def test_online_metrics_parsing() -> None:
    """Test OnlineMetrics construction and from_json."""
    print("\n--- Online metrics parsing ---")

    m = OnlineMetrics(
        timestamp_ns=1000000, bytes_acked=500000, bytes_received=300000,
        srtt_us=5000, snd_cwnd=100, snd_ssthresh=200,
        packets_out=50, retrans_out=2, total_retrans=5,
        lost_out=3, sacked_out=1, rate_delivered=10,
        rate_interval_us=50000, mss_cache=1460, data_segs_out=100,
        local_port=12345, remote_port=5201,
    )
    check("metrics timestamp", m.timestamp_ns == 1000000)
    check("metrics srtt", m.srtt_us == 5000)
    check("metrics cwnd", m.snd_cwnd == 100)

    # from_json
    d = {"timestamp_ns": 2000000, "bytes_acked": 600000,
         "srtt_us": 3000, "snd_cwnd": 150, "snd_ssthresh": 300,
         "packets_out": 80, "retrans_out": 1, "total_retrans": 3,
         "lost_out": 2, "sacked_out": 0, "rate_delivered": 20,
         "rate_interval_us": 40000, "mss_cache": 1460,
         "data_segs_out": 200, "local_port": 12345, "remote_port": 5201,
         "bytes_received": 400000}
    m2 = OnlineMetrics.from_json(d)
    check("from_json timestamp", m2.timestamp_ns == 2000000)
    check("from_json cwnd", m2.snd_cwnd == 150)

    # Missing fields default to 0
    m3 = OnlineMetrics.from_json({"srtt_us": 1000})
    check("from_json defaults", m3.snd_cwnd == 0)
    check("from_json partial", m3.srtt_us == 1000)


def test_online_featurize() -> None:
    """Test featurize_online produces 10 valid features."""
    print("\n--- Online featurize ---")

    m = OnlineMetrics(
        timestamp_ns=1_000_000_000, bytes_acked=100_000,
        bytes_received=50_000, srtt_us=5000, snd_cwnd=100,
        snd_ssthresh=200, packets_out=50, retrans_out=2,
        total_retrans=5, lost_out=3, sacked_out=1,
        rate_delivered=10, rate_interval_us=50_000,
        mss_cache=1460, data_segs_out=100,
        local_port=12345, remote_port=5201,
    )
    feat = featurize_online(m, None, 1e9)
    check("featurize length", len(feat) == 10)
    check("featurize all finite", all(math.isfinite(f) for f in feat))
    check("featurize srtt_norm >= 0", feat[0] >= 0)
    check("featurize cwnd_norm >= 0", feat[1] >= 0)
    check("featurize slow_start in {0,1}",
          feat[2] == 0.0 or feat[2] == 1.0)
    check("featurize pipe_util >= 0", feat[3] >= 0)

    # With previous metrics, delta_throughput should be nonzero
    m_prev = OnlineMetrics(
        timestamp_ns=500_000_000, bytes_acked=50_000,
        bytes_received=25_000, srtt_us=5000, snd_cwnd=80,
        snd_ssthresh=200, packets_out=40, retrans_out=1,
        total_retrans=3, lost_out=1, sacked_out=0,
        rate_delivered=5, rate_interval_us=50_000,
        mss_cache=1460, data_segs_out=50,
        local_port=12345, remote_port=5201,
    )
    feat2 = featurize_online(m, m_prev, 1e9)
    check("featurize with prev length", len(feat2) == 10)
    check("featurize delta_tput nonzero", feat2[7] != 0.0)


def test_online_reward() -> None:
    """Test compute_online_reward correctness."""
    print("\n--- Online reward ---")

    m = OnlineMetrics(
        timestamp_ns=1_000_000_000, bytes_acked=100_000,
        bytes_received=50_000, srtt_us=5000, snd_cwnd=100,
        snd_ssthresh=200, packets_out=50, retrans_out=0,
        total_retrans=5, lost_out=0, sacked_out=0,
        rate_delivered=100, rate_interval_us=100_000,
        mss_cache=1460, data_segs_out=100,
        local_port=12345, remote_port=5201,
    )

    # Reward with no previous (no retrans penalty)
    r = compute_online_reward(m, None, 1e9)
    check("reward finite", math.isfinite(r))
    check("reward >= 0 (no retrans)", r >= 0)

    # Reward with retransmits should decrease
    m_prev = OnlineMetrics(
        timestamp_ns=500_000_000, total_retrans=0,
        rate_delivered=50, rate_interval_us=100_000,
        mss_cache=1460,
    )
    m_retrans = OnlineMetrics(
        timestamp_ns=1_000_000_000, total_retrans=10,
        rate_delivered=100, rate_interval_us=100_000,
        mss_cache=1460,
    )
    r_clean = compute_online_reward(m, m_prev, 1e9)
    r_lossy = compute_online_reward(m_retrans, m_prev, 1e9)
    check("retrans penalty applied", r_lossy < r_clean,
          f"clean={r_clean:.3f} lossy={r_lossy:.3f}")


def test_online_action_space() -> None:
    """Test online action space: 7350 actions with correct keys."""
    print("\n--- Online action space ---")

    check("7350 online actions", len(_ONLINE_ACTIONS) == 7350,
          f"got {len(_ONLINE_ACTIONS)}")

    # Check keys
    sample = _ONLINE_ACTIONS[0]
    check("action has cwnd_clamp", "cwnd_clamp" in sample)
    check("action has pacing_pct", "pacing_pct" in sample)
    check("action has rto_min", "rto_min" in sample)
    check("action has sndbuf", "sndbuf" in sample)
    check("action has rcvbuf", "rcvbuf" in sample)
    check("action does NOT have cc", "cc" not in sample)
    check("action does NOT have initcwnd", "initcwnd" not in sample)

    # Verify all unique
    unique = set()
    for a in _ONLINE_ACTIONS:
        k = (a["cwnd_clamp"], a["pacing_pct"], a["rto_min"],
             a["sndbuf"], a["rcvbuf"])
        unique.add(k)
    check("all online actions unique", len(unique) == 7350)


def test_online_bandit_lifecycle() -> None:
    """Test OnlineBandit: initialize -> on_metrics -> timeseries."""
    print("\n--- Online bandit lifecycle ---")

    agent = OnlineBandit(epsilon=1.0)  # always explore
    env = {"rate": "1gbit", "delay": "50ms", "jitter": "5ms",
           "loss": "0.5%", "corrupt": "0%", "tbf_latency": "100ms",
           "burst": "256kb", "name": "test"}
    init_p = get_initial_online_params(env)

    check("initial params has cc", "cc" in init_p)
    check("initial params has initcwnd", "initcwnd" in init_p)
    check("initial params has env_rate_bps", "env_rate_bps" in init_p)

    agent.initialize(env, init_p)

    # Feed 10 metrics events
    for i in range(10):
        m = OnlineMetrics(
            timestamp_ns=(i + 1) * 100_000_000,
            bytes_acked=(i + 1) * 10_000,
            bytes_received=(i + 1) * 5_000,
            srtt_us=5000, snd_cwnd=100 + i * 10,
            snd_ssthresh=200, packets_out=50,
            retrans_out=i % 3, total_retrans=i,
            lost_out=i % 2, sacked_out=0,
            rate_delivered=20, rate_interval_us=50_000,
            mss_cache=1460, data_segs_out=(i + 1) * 10,
            local_port=12345, remote_port=5201,
        )
        params = agent.on_metrics(m)
        check(f"bandit step {i} returns params", params is not None)
        if params:
            check(f"bandit step {i} valid type",
                  isinstance(params, OnlineParams))

    ts = agent.get_timeseries()
    check("bandit timeseries length", len(ts) == 10)
    check("bandit timeseries has reward", "reward" in ts[0])
    check("bandit timeseries has action_idx", "action_idx" in ts[0])

    # Save / load
    import tempfile
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        agent.save(path)
        agent2 = OnlineBandit()
        agent2.load(path)
        check("bandit save/load states",
              len(agent2.q) > 0)
    finally:
        os.unlink(path)


def test_online_td_lifecycle() -> None:
    """Test OnlineTD: initialize -> on_metrics -> weight update."""
    print("\n--- Online TD lifecycle ---")

    agent = OnlineTD(epsilon=0.5, lr=0.1)
    env = {"rate": "100mbit", "delay": "20ms", "jitter": "2ms",
           "loss": "0.1%", "corrupt": "0%", "tbf_latency": "50ms",
           "burst": "64kb", "name": "test"}
    init_p = get_initial_online_params(env)
    agent.initialize(env, init_p)

    # Record initial weights for comparison
    w_before = [row[:] for row in agent.W]

    # Feed 5 metrics events
    for i in range(5):
        m = OnlineMetrics(
            timestamp_ns=(i + 1) * 200_000_000,
            bytes_acked=(i + 1) * 20_000,
            bytes_received=(i + 1) * 10_000,
            srtt_us=3000, snd_cwnd=80 + i * 5,
            snd_ssthresh=150, packets_out=40,
            retrans_out=0, total_retrans=i,
            lost_out=0, sacked_out=0,
            rate_delivered=15, rate_interval_us=40_000,
            mss_cache=1460, data_segs_out=(i + 1) * 8,
            local_port=54321, remote_port=5201,
        )
        params = agent.on_metrics(m)
        check(f"td step {i} returns params", params is not None)

    # After >=2 steps, TD should have updated weights.
    # Check across all features for the actions that were actually selected.
    weight_changed = False
    for entry in agent.get_timeseries():
        a = entry["action_idx"]
        for i in range(agent.n_feat):
            if abs(agent.W[i][a] - w_before[i][a]) > 1e-12:
                weight_changed = True
                break
        if weight_changed:
            break
    check("td weights updated", weight_changed)

    ts = agent.get_timeseries()
    check("td timeseries length", len(ts) == 5)

    # Save / load
    import tempfile
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        agent.save(path)
        agent2 = OnlineTD()
        agent2.load(path)
        check("td save/load weights shape",
              len(agent2.W) == agent.n_feat)
        check("td save/load weights width",
              len(agent2.W[0]) == agent.n_act)
    finally:
        os.unlink(path)


def test_online_discretize() -> None:
    """Test OnlineBandit state discretization."""
    print("\n--- Online discretize ---")

    agent = OnlineBandit(n_bins=4)

    # All zeros -> all in bin 0
    feat_zero = [0.0] * 10
    state = agent._discretize_features(feat_zero)
    check("discretize zeros", all(b == 0 for b in state))
    check("discretize zeros length", len(state) == 10)

    # All ones -> all in bin 3 (n_bins-1)
    feat_one = [1.0] * 10
    state = agent._discretize_features(feat_one)
    check("discretize ones", all(b == 3 for b in state))

    # Mixed values
    feat_mixed = [0.0, 0.25, 0.5, 0.75, 1.0, 0.1, 0.9, 0.3, 0.6, 0.8]
    state = agent._discretize_features(feat_mixed)
    check("discretize mixed length", len(state) == 10)
    check("discretize mixed all in range",
          all(0 <= b <= 3 for b in state))


def test_heuristic_warm_start() -> None:
    """Test heuristic_online_action and warm start behavior."""
    print("\n--- Heuristic warm start ---")

    # Test heuristic_online_action produces valid output
    m = OnlineMetrics(
        timestamp_ns=100_000_000, bytes_acked=50000, bytes_received=25000,
        srtt_us=20000, snd_cwnd=100, snd_ssthresh=200, packets_out=50,
        retrans_out=2, total_retrans=5, lost_out=1, sacked_out=0,
        rate_delivered=30, rate_interval_us=50_000, mss_cache=1460,
        data_segs_out=40, local_port=54321, remote_port=5201,
    )
    env_rate = 100e6  # 100 Mbps

    action = heuristic_online_action(m, env_rate)
    check("heuristic has cwnd_clamp", "cwnd_clamp" in action)
    check("heuristic has pacing_pct", "pacing_pct" in action)
    check("heuristic has rto_min", "rto_min" in action)
    check("heuristic has sndbuf", "sndbuf" in action)
    check("heuristic has rcvbuf", "rcvbuf" in action)

    # Test _snap_to_action_space finds valid action
    idx = _snap_to_action_space(action)
    check("snap returns valid index", 0 <= idx < len(_ONLINE_ACTIONS))

    # Verify snapped action is close to original
    snapped = _ONLINE_ACTIONS[idx]
    check("snapped cwnd_clamp reasonable",
          abs(snapped["cwnd_clamp"] - action["cwnd_clamp"]) <= 500)

    # Test OnlineBandit warm start
    agent = OnlineBandit(warm_start_steps=5)
    env = {"rate": "100mbit", "delay": "20ms", "jitter": "2ms",
           "loss": "0.1%", "corrupt": "0%", "tbf_latency": "50ms",
           "burst": "64kb", "name": "test"}
    init_p = get_initial_online_params(env)
    agent.initialize(env, init_p)

    check("bandit warm_start_steps set", agent.warm_start_steps == 5)
    check("bandit step_count starts 0", agent._step_count == 0)

    # During warm start (steps 1-5), actions should be heuristic-based
    warm_actions = []
    for i in range(5):
        m = OnlineMetrics(
            timestamp_ns=(i + 1) * 100_000_000,
            bytes_acked=(i + 1) * 10_000, bytes_received=(i + 1) * 5_000,
            srtt_us=5000, snd_cwnd=100, snd_ssthresh=200, packets_out=50,
            retrans_out=0, total_retrans=0, lost_out=0, sacked_out=0,
            rate_delivered=20, rate_interval_us=50_000, mss_cache=1460,
            data_segs_out=(i + 1) * 10, local_port=12345, remote_port=5201,
        )
        agent.on_metrics(m)
        warm_actions.append(agent._last_action)

    check("bandit step_count after warm", agent._step_count == 5)
    # Warm start actions should be consistent (same heuristic for similar metrics)
    check("warm actions are heuristic", len(set(warm_actions)) <= 2)

    # Test OnlineTD warm start
    td_agent = OnlineTD(warm_start_steps=3)
    td_agent.initialize(env, init_p)
    check("td warm_start_steps set", td_agent.warm_start_steps == 3)
    check("td step_count starts 0", td_agent._step_count == 0)


def test_online_llm_lifecycle() -> None:
    """Test OnlineLLM: initialize -> on_metrics -> batching logic."""
    print("\n--- Online LLM lifecycle ---")

    # Create agent (Ollama may not be available, that's OK)
    agent = OnlineLLM()
    agent.batch_size = 3  # Small batch for testing

    env = {"rate": "100mbit", "delay": "20ms", "jitter": "2ms",
           "loss": "0.1%", "corrupt": "0%", "tbf_latency": "50ms",
           "burst": "64kb", "name": "test"}
    init_p = get_initial_online_params(env)
    agent.initialize(env, init_p)

    check("llm initialized", agent._sample_count == 0)
    check("llm batch empty", len(agent._batch) == 0)

    # Feed metrics events (won't actually call Ollama in unit test)
    for i in range(5):
        m = OnlineMetrics(
            timestamp_ns=(i + 1) * 200_000_000,
            bytes_acked=(i + 1) * 20_000,
            bytes_received=(i + 1) * 10_000,
            srtt_us=3000, snd_cwnd=80 + i * 5,
            snd_ssthresh=150, packets_out=40,
            retrans_out=0, total_retrans=i,
            lost_out=0, sacked_out=0,
            rate_delivered=15, rate_interval_us=40_000,
            mss_cache=1460, data_segs_out=(i + 1) * 8,
            local_port=54321, remote_port=5201,
        )
        params = agent.on_metrics(m)
        check(f"llm step {i} returns params", params is not None)

    # Timeseries should have 5 entries
    ts = agent.get_timeseries()
    check("llm timeseries length", len(ts) == 5)

    # Check timeseries structure
    if ts:
        entry = ts[0]
        check("llm timeseries has timestamp", "timestamp_ns" in entry)
        check("llm timeseries has reward", "reward" in entry)
        check("llm timeseries has cwnd_clamp", "cwnd_clamp" in entry)
        check("llm timeseries has llm_batch_trigger", "llm_batch_trigger" in entry)

    # _summarise_batch should work
    agent._batch = [OnlineMetrics(
        timestamp_ns=100_000_000, bytes_acked=10000, bytes_received=5000,
        srtt_us=2000, snd_cwnd=50, snd_ssthresh=100, packets_out=30,
        retrans_out=0, total_retrans=0, lost_out=0, sacked_out=0,
        rate_delivered=10, rate_interval_us=30_000, mss_cache=1460,
        data_segs_out=5, local_port=54321, remote_port=5201,
    )]
    agent._batch_rewards = [0.5]
    summary = agent._summarise_batch()
    check("llm summarise_batch works", len(summary) > 50)
    check("llm summary has avg_rtt", "avg_rtt" in summary)

    # _parse_llm_action should parse valid JSON
    # Use values from ONLINE_*_OPTS: cwnd_clamp=[0,300,1000,2000,5000,10000,50000], pacing_pct=[0,40,60,80,90,100,120]
    valid_json = '{"cwnd_clamp": 1000, "pacing_pct": 80, "rto_min": 50000, "sndbuf": 0, "rcvbuf": 0}'
    action = agent._parse_llm_action(valid_json)
    check("llm parse valid action", action is not None)
    if action:
        check("llm parsed cwnd_clamp", action["cwnd_clamp"] == 1000)
        check("llm parsed pacing_pct", action["pacing_pct"] == 80)

    # _parse_llm_action should handle invalid values by snapping to nearest
    # 700 snaps to 1000 (|700-1000|=300 < |700-300|=400), 75 snaps to 80 (|75-80|=5 < |75-60|=15)
    weird_json = '{"cwnd_clamp": 700, "pacing_pct": 75, "rto_min": 0, "sndbuf": 0, "rcvbuf": 0}'
    action2 = agent._parse_llm_action(weird_json)
    check("llm parse weird values", action2 is not None)
    if action2:
        check("llm snapped cwnd_clamp", action2["cwnd_clamp"] == 1000)
        check("llm snapped pacing_pct", action2["pacing_pct"] == 80)

    # _random_action should produce valid actions
    for _ in range(5):
        rnd = agent._random_action()
        check("llm random has cwnd_clamp", "cwnd_clamp" in rnd)
        check("llm random has pacing_pct", "pacing_pct" in rnd)

    # save/load should not crash (stateless agent)
    import tempfile
    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        agent.save(path)  # No-op for LLM agent
        agent.load(path)  # No-op for LLM agent
        check("llm save/load no crash", True)
    finally:
        os.unlink(path)


def test_static_default_lifecycle() -> None:
    """Test StaticDefault: always uses all-zero action."""
    print("\n--- Static Default lifecycle ---")

    agent = StaticDefault()
    env = {"rate": "1gbit", "delay": "50ms", "jitter": "5ms",
           "loss": "0.5%", "corrupt": "0%", "tbf_latency": "100ms",
           "burst": "256kb", "name": "test"}
    init_p = get_initial_online_params(env)
    agent.initialize(env, init_p)

    # Feed 5 metrics events
    for i in range(5):
        m = OnlineMetrics(
            timestamp_ns=(i + 1) * 100_000_000,
            bytes_acked=(i + 1) * 10_000,
            bytes_received=(i + 1) * 5_000,
            srtt_us=5000, snd_cwnd=100 + i * 10,
            snd_ssthresh=200, packets_out=50,
            retrans_out=i % 3, total_retrans=i,
            lost_out=i % 2, sacked_out=0,
            rate_delivered=20, rate_interval_us=50_000,
            mss_cache=1460, data_segs_out=(i + 1) * 10,
            local_port=12345, remote_port=5201,
        )
        params = agent.on_metrics(m)
        check(f"static_default step {i} returns params", params is not None)
        if params:
            check(f"static_default step {i} cwnd_clamp=0", params.cwnd_clamp == 0)
            check(f"static_default step {i} pacing_rate=0", params.pacing_rate == 0)

    ts = agent.get_timeseries()
    check("static_default timeseries length", len(ts) == 5)
    check("static_default timeseries has reward", "reward" in ts[0])
    # All actions should be the same (all zeros)
    check("static_default all actions same",
          all(e["cwnd_clamp"] == 0 for e in ts))


def test_static_heuristic_lifecycle() -> None:
    """Test StaticHeuristic: picks heuristic action on first RTT, then holds."""
    print("\n--- Static Heuristic lifecycle ---")

    agent = StaticHeuristic()
    env = {"rate": "100mbit", "delay": "50ms", "jitter": "10ms",
           "loss": "1%", "corrupt": "0%", "tbf_latency": "150ms",
           "burst": "64kb", "name": "test"}
    init_p = get_initial_online_params(env)
    agent.initialize(env, init_p)

    first_action_idx = None
    # Feed 5 metrics events
    for i in range(5):
        m = OnlineMetrics(
            timestamp_ns=(i + 1) * 100_000_000,
            bytes_acked=(i + 1) * 15_000,
            bytes_received=(i + 1) * 7_500,
            srtt_us=50000, snd_cwnd=50 + i * 5,
            snd_ssthresh=100, packets_out=30,
            retrans_out=i % 2, total_retrans=i,
            lost_out=i % 3, sacked_out=0,
            rate_delivered=10, rate_interval_us=40_000,
            mss_cache=1460, data_segs_out=(i + 1) * 8,
            local_port=12345, remote_port=5201,
        )
        params = agent.on_metrics(m)
        check(f"static_heuristic step {i} returns params", params is not None)

        if i == 0:
            first_action_idx = agent._action_idx

    ts = agent.get_timeseries()
    check("static_heuristic timeseries length", len(ts) == 5)
    # All actions should be the same (fixed after first)
    check("static_heuristic all actions same",
          all(e["action_idx"] == first_action_idx for e in ts))
    check("static_heuristic action is heuristic",
          first_action_idx is not None and first_action_idx >= 0)


def test_static_random_lifecycle() -> None:
    """Test StaticRandom: picks random action at init, then holds."""
    print("\n--- Static Random lifecycle ---")

    agent = StaticRandom()
    env = {"rate": "50mbit", "delay": "80ms", "jitter": "20ms",
           "loss": "2%", "corrupt": "0.1%", "tbf_latency": "150ms",
           "burst": "32kb", "name": "test"}
    init_p = get_initial_online_params(env)
    agent.initialize(env, init_p)

    # Action should be chosen at initialization
    check("static_random action chosen at init", agent._action is not None)
    check("static_random action_idx valid",
          0 <= agent._action_idx < len(_ONLINE_ACTIONS))

    init_action_idx = agent._action_idx

    # Feed 5 metrics events
    for i in range(5):
        m = OnlineMetrics(
            timestamp_ns=(i + 1) * 100_000_000,
            bytes_acked=(i + 1) * 8_000,
            bytes_received=(i + 1) * 4_000,
            srtt_us=80000, snd_cwnd=30 + i * 3,
            snd_ssthresh=80, packets_out=20,
            retrans_out=i % 4, total_retrans=i * 2,
            lost_out=i % 2, sacked_out=0,
            rate_delivered=5, rate_interval_us=60_000,
            mss_cache=1460, data_segs_out=(i + 1) * 5,
            local_port=12345, remote_port=5201,
        )
        params = agent.on_metrics(m)
        check(f"static_random step {i} returns params", params is not None)

    ts = agent.get_timeseries()
    check("static_random timeseries length", len(ts) == 5)
    # All actions should be the same (fixed at init)
    check("static_random all actions same",
          all(e["action_idx"] == init_action_idx for e in ts))

    # Test that different instances can get different random actions
    agent2 = StaticRandom()
    agent2.initialize(env, init_p)
    # Not guaranteed but likely different over many samples
    check("static_random action_idx is valid",
          0 <= agent2._action_idx < len(_ONLINE_ACTIONS))


def test_static_strategies_registration() -> None:
    """Test that static strategies are properly registered."""
    print("\n--- Static strategies registration ---")

    # Check is_online_strategy recognizes them
    check("Static_Default is online", is_online_strategy("Static_Default"))
    check("Static_Heuristic is online", is_online_strategy("Static_Heuristic"))
    check("Static_Random is online", is_online_strategy("Static_Random"))

    # Check create_online_agent returns correct types
    agent1 = create_online_agent("Static_Default")
    check("create StaticDefault", isinstance(agent1, StaticDefault))

    agent2 = create_online_agent("Static_Heuristic")
    check("create StaticHeuristic", isinstance(agent2, StaticHeuristic))

    agent3 = create_online_agent("Static_Random")
    check("create StaticRandom", isinstance(agent3, StaticRandom))


def test_ebpf_tuner() -> None:
    print("\n--- eBPF tuner module ---")
    from ebpf_tuner import BpfTuner, _find_clang

    # clang discovery
    clang = _find_clang()
    check("clang found", clang is not None, f"got {clang}")

    # BpfTuner instantiation (doesn't load anything)
    tuner = BpfTuner()
    check("tuner created", tuner is not None)
    check("not loaded initially", not tuner.available)

    # Verify BPF source exists
    from ebpf_tuner import _BPF_SRC
    check("bpf source exists", os.path.exists(_BPF_SRC), _BPF_SRC)

    # Verify struct packing (key=0, value=7 x u32)
    import struct
    val = struct.pack("<IIIIIII", 40, 500, 100000, 25000, 1, 2, 4194304)
    check("struct pack length", len(val) == 28)
    (initcwnd, cwnd_clamp, rto_min, delack_max, tcp_nodelay,
     cc_algo, sndbuf) = struct.unpack("<IIIIIII", val)
    check("struct unpack initcwnd", initcwnd == 40)
    check("struct unpack cwnd_clamp", cwnd_clamp == 500)
    check("struct unpack rto_min", rto_min == 100000)
    check("struct unpack delack_max", delack_max == 25000)
    check("struct unpack tcp_nodelay", tcp_nodelay == 1)
    check("struct unpack cc_algo", cc_algo == 2)  # bbr
    check("struct unpack sndbuf", sndbuf == 4194304)  # 4MB

    # CC_MAP matches sock_ops.c defines
    from ebpf_tuner import BpfTuner
    check("cc_map cubic=1", BpfTuner.CC_MAP["cubic"] == 1)
    check("cc_map bbr=2", BpfTuner.CC_MAP["bbr"] == 2)
    check("cc_map htcp=3", BpfTuner.CC_MAP["htcp"] == 3)
    check("cc_map vegas=4", BpfTuner.CC_MAP["vegas"] == 4)


def test_iperf_json_parsing() -> None:
    """Validate that our parsing logic handles real iperf3 JSON shapes."""
    print("\n--- iperf3 JSON parsing ---")

    tcp_json = {
        "end": {
            "sum_sent": {
                "bits_per_second": 943_000_000.0,
                "retransmits": 12,
            },
            "cpu_utilization_percent": {"host_total": 4.5},
        }
    }
    end = tcp_json["end"]
    sent = end.get("sum_sent", {})
    tp = sent.get("bits_per_second", 0) / 1e9
    check("TCP throughput", abs(tp - 0.943) < 0.001, f"got {tp}")
    check("TCP retransmits", sent.get("retransmits", 0) == 12)
    check("TCP CPU", end.get("cpu_utilization_percent", {}).get("host_total") == 4.5)

    udp_json = {
        "end": {
            "sum": {
                "bits_per_second": 10_000_000.0,
                "jitter_ms": 1.23,
                "lost_percent": 0.5,
            },
            "cpu_utilization_percent": {"host_total": 1.2},
        }
    }
    s = udp_json["end"].get("sum", {})
    check("UDP throughput", abs(s["bits_per_second"] / 1e9 - 0.01) < 0.001)
    check("UDP jitter", s["jitter_ms"] == 1.23)
    check("UDP loss", s["lost_percent"] == 0.5)

    # Edge case: missing fields should not crash
    empty = {"end": {}}
    end2 = empty["end"]
    check("empty sum_sent",
          end2.get("sum_sent", {}).get("bits_per_second", 0) == 0)
    check("empty cpu",
          end2.get("cpu_utilization_percent", {}).get("host_total", 0) == 0)


# ============================================================================
# Trace replay tests
# ============================================================================

def test_trace_io() -> None:
    """Test trace write/read round-trip and validation."""
    print("\n--- Trace I/O ---")
    import tempfile, gzip
    from trace_replay import (
        load_trace, write_trace, write_meta, load_meta,
        validate_trace, _REQUIRED_KEYS,
    )

    # Valid trace
    points = [
        {"t": 0.0, "rate_kbps": 5000.0, "delay_ms": 30.0,
         "jitter_ms": 3.0, "loss_pct": 0.5},
        {"t": 1.0, "rate_kbps": 8000.0, "delay_ms": 25.0,
         "jitter_ms": 2.0, "loss_pct": 0.1},
        {"t": 2.0, "rate_kbps": 3000.0, "delay_ms": 40.0,
         "jitter_ms": 5.0, "loss_pct": 1.0},
    ]

    check("validate_trace valid", validate_trace(points))
    check("validate_trace empty", not validate_trace([]))
    check("validate_trace bad rate",
          not validate_trace([{"t": 0, "rate_kbps": -1,
                               "delay_ms": 0, "jitter_ms": 0, "loss_pct": 0}]))
    check("validate_trace non-monotonic",
          not validate_trace([
              {"t": 2.0, "rate_kbps": 100, "delay_ms": 0,
               "jitter_ms": 0, "loss_pct": 0},
              {"t": 1.0, "rate_kbps": 100, "delay_ms": 0,
               "jitter_ms": 0, "loss_pct": 0},
          ]))

    # Write / read round-trip
    with tempfile.TemporaryDirectory() as td:
        trace_path = os.path.join(td, "test.jsonl.gz")
        write_trace(trace_path, points)
        check("trace file created", os.path.exists(trace_path))

        loaded = load_trace(trace_path)
        check("trace round-trip count", len(loaded) == 3)
        check("trace round-trip values",
              abs(loaded[1]["rate_kbps"] - 8000.0) < 0.01)

        # Meta round-trip
        meta_path = os.path.join(td, "test.meta.json")
        meta = {"source": "test", "name": "TestTrace",
                "point_count": 3, "duration_sec": 2.0,
                "has_native_delay": True, "has_native_loss": True,
                "stats": {"rate_kbps": {"min": 3000, "max": 8000,
                                        "mean": 5333, "p50": 5000}}}
        write_meta(meta_path, meta)
        loaded_meta = load_meta(meta_path)
        check("meta round-trip source", loaded_meta["source"] == "test")
        check("meta round-trip stats",
              loaded_meta["stats"]["rate_kbps"]["max"] == 8000)


def test_trace_replayer_lifecycle() -> None:
    """Test TraceReplayer start/stop without real tc."""
    print("\n--- TraceReplayer lifecycle ---")
    from trace_replay import TraceReplayer

    points = [
        {"t": 0.0, "rate_kbps": 5000, "delay_ms": 30,
         "jitter_ms": 3, "loss_pct": 0.5},
        {"t": 0.5, "rate_kbps": 8000, "delay_ms": 25,
         "jitter_ms": 2, "loss_pct": 0.1},
    ]

    # TraceReplayer can be created
    replayer = TraceReplayer(points, ns="fake_ns", dev="fake_dev",
                             interval=0.1)
    check("replayer created", replayer is not None)
    check("replayer initial count", replayer.update_count == 0)

    # Start and stop without crashing (tc commands will fail silently)
    replayer.start()
    time.sleep(0.3)
    count_before = replayer.update_count
    check("replayer ran updates", count_before >= 1)
    replayer.stop()
    check("replayer stopped", replayer._thread is None)

    # Empty trace
    empty_replayer = TraceReplayer([], ns="fake_ns", dev="fake_dev")
    empty_replayer.start()
    time.sleep(0.1)
    empty_replayer.stop()
    check("empty replayer no crash", True)

    # Time scaling
    scaled_replayer = TraceReplayer(
        points, ns="fake_ns", dev="fake_dev",
        interval=0.1, time_scale=0.5  # Half speed
    )
    check("scaled replayer time_scale", scaled_replayer.time_scale == 0.5)

    # Time scale 2.0 = double speed
    fast_replayer = TraceReplayer(
        points, ns="fake_ns", dev="fake_dev",
        interval=0.1, time_scale=2.0
    )
    check("fast replayer time_scale", fast_replayer.time_scale == 2.0)

    # time_scale=0 should be clamped to 0.01
    zero_replayer = TraceReplayer(
        points, ns="fake_ns", dev="fake_dev",
        interval=0.1, time_scale=0.0
    )
    check("zero time_scale clamped", zero_replayer.time_scale == 0.01)


def test_trace_discovery() -> None:
    """Test discover_trace_environments with mock data."""
    print("\n--- Trace environment discovery ---")
    import tempfile
    from trace_replay import (
        discover_trace_environments, write_trace, write_meta,
    )

    # No directory -> empty list
    check("no dir returns []",
          discover_trace_environments("/nonexistent/path") == [])

    # Create mock traces dir
    with tempfile.TemporaryDirectory() as td:
        traces_dir = os.path.join(td, "traces")
        sub = os.path.join(traces_dir, "test_source")
        os.makedirs(sub)

        # Write a mock trace + meta
        points = [
            {"t": 0.0, "rate_kbps": 10000, "delay_ms": 20,
             "jitter_ms": 2, "loss_pct": 0.3},
            {"t": 1.0, "rate_kbps": 15000, "delay_ms": 18,
             "jitter_ms": 1, "loss_pct": 0.1},
        ]
        write_trace(os.path.join(sub, "mock.jsonl.gz"), points)
        write_meta(os.path.join(sub, "mock.meta.json"), {
            "source": "test",
            "name": "MockTrace",
            "duration_sec": 1.0,
            "point_count": 2,
            "interval_sec": 1.0,
            "has_native_delay": True,
            "has_native_loss": True,
            "stats": {
                "rate_kbps": {"min": 10000, "max": 15000,
                              "mean": 12500, "p50": 12500},
                "delay_ms": {"min": 18, "max": 20, "mean": 19, "p50": 19},
                "jitter_ms": {"min": 1, "max": 2, "mean": 1.5, "p50": 1.5},
                "loss_pct": {"min": 0.1, "max": 0.3, "mean": 0.2, "p50": 0.2},
            },
        })

        envs = discover_trace_environments(traces_dir)
        check("discovered 1 env", len(envs) == 1, f"got {len(envs)}")
        if envs:
            e = envs[0]
            check("env name", e["name"] == "MockTrace")
            check("env type", e["type"] == "trace")
            check("env has rate", "rate" in e)
            check("env has delay", "delay" in e)
            check("env has loss", "loss" in e)
            check("env has corrupt", "corrupt" in e)
            check("env has burst", "burst" in e)
            check("env has tbf_latency", "tbf_latency" in e)
            check("env has trace_file", "trace_file" in e)

        # Empty dir -> empty list
        empty_dir = os.path.join(td, "empty")
        os.makedirs(empty_dir)
        check("empty dir returns []",
              discover_trace_environments(empty_dir) == [])


def test_converters_common() -> None:
    """Test converter common utilities."""
    print("\n--- Converter common utilities ---")
    from converters.common import compute_trace_stats, select_representative

    points = [
        {"t": 0, "rate_kbps": 1000, "delay_ms": 10,
         "jitter_ms": 1, "loss_pct": 0.0},
        {"t": 1, "rate_kbps": 3000, "delay_ms": 30,
         "jitter_ms": 3, "loss_pct": 1.0},
        {"t": 2, "rate_kbps": 5000, "delay_ms": 50,
         "jitter_ms": 5, "loss_pct": 2.0},
    ]
    stats = compute_trace_stats(points)
    check("stats has rate_kbps", "rate_kbps" in stats)
    check("stats rate min", stats["rate_kbps"]["min"] == 1000)
    check("stats rate max", stats["rate_kbps"]["max"] == 5000)
    check("stats rate mean", stats["rate_kbps"]["mean"] == 3000)

    # Select representative
    traces = [
        {"name": f"t{i}", "points": [], "avg_kbps": i * 1000}
        for i in range(10)
    ]
    selected = select_representative(traces, 3)
    check("select_representative count", len(selected) == 3)
    check("select_representative spans range",
          selected[0]["avg_kbps"] < selected[-1]["avg_kbps"])

    # Fewer traces than n
    small = [{"name": "a", "points": [], "avg_kbps": 100}]
    check("select_representative small", len(select_representative(small, 5)) == 1)


def test_confiwent_converter() -> None:
    """Test Confiwent converter with synthetic data."""
    print("\n--- Confiwent converter ---")
    import tempfile
    from converters.confiwent_conv import _read_bandwidth_trace, _fill_defaults

    # Write a synthetic trace file
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                     delete=False) as f:
        f.write("0.0\t5.5\n")
        f.write("1.0\t3.2\n")
        f.write("2.0\t7.8\n")
        tmp = f.name

    try:
        points = _read_bandwidth_trace(tmp)
        check("confiwent read 3 points", points is not None and len(points) == 3)
        check("confiwent rate conversion",
              abs(points[0]["rate_kbps"] - 5500.0) < 0.01)

        filled = _fill_defaults(points, {
            "delay_ms": 20.0, "jitter_ms": 2.0, "loss_pct": 0.1
        })
        check("fill defaults delay", filled[0]["delay_ms"] == 20.0)
        check("fill defaults loss", filled[0]["loss_pct"] == 0.1)
    finally:
        os.unlink(tmp)


def test_wetlinks_converter() -> None:
    """Test WetLinks converter CSV parsing."""
    print("\n--- WetLinks converter ---")
    import tempfile, csv
    from converters.wetlinks_conv import _load_csv_rows, _extract_windows

    # Create a synthetic CSV
    with tempfile.NamedTemporaryFile(mode="w", suffix=".csv",
                                     delete=False, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "download", "upload", "ping_avg", "ping_packet_loss",
            "ping_stddev",
        ])
        writer.writeheader()
        for i in range(20):
            writer.writerow({
                "download": str(50_000_000 + i * 1_000_000),
                "upload": str(10_000_000),
                "ping_avg": str(40.0 + i),
                "ping_packet_loss": str(0.5),
                "ping_stddev": str(3.0),
            })
        tmp = f.name

    try:
        rows = _load_csv_rows(tmp)
        check("wetlinks parsed 20 rows", len(rows) == 20, f"got {len(rows)}")
        check("wetlinks rate_kbps",
              abs(rows[0]["rate_kbps"] - 50000.0) < 1)
        check("wetlinks delay_ms (half RTT)",
              abs(rows[0]["delay_ms"] - 20.0) < 0.1)

        windows = _extract_windows(rows, n_windows=3)
        check("wetlinks 3 windows", len(windows) == 3)
        if windows:
            check("wetlinks window size", len(windows[0]) == 10)
    finally:
        os.unlink(tmp)


def test_all_environments_compat() -> None:
    """Ensure ALL_ENVIRONMENTS entries have all keys strategies expect."""
    print("\n--- ALL_ENVIRONMENTS compatibility ---")
    required = {"name", "rate", "burst", "tbf_latency",
                "delay", "jitter", "loss", "corrupt"}

    check("static envs count", len(ENVIRONMENTS) == 18)
    check("ALL_ENVIRONMENTS >= static",
          len(ALL_ENVIRONMENTS) >= len(ENVIRONMENTS))
    check("TRACE_ENVIRONMENTS type",
          isinstance(TRACE_ENVIRONMENTS, list))

    for env in ALL_ENVIRONMENTS:
        ok = required.issubset(env.keys())
        if not ok:
            check(f"env keys: {env['name']}", False,
                  f"missing {required - env.keys()}")
            break
    else:
        check("all envs have required keys", True)

    # Verify trace envs have extra keys
    for env in TRACE_ENVIRONMENTS:
        check(f"trace env type: {env['name']}",
              env.get("type") == "trace")
        check(f"trace env has trace_file: {env['name']}",
              "trace_file" in env)


# ============================================================================
# Integration tests — require root + iperf3
# ============================================================================

def test_namespace_cleanup() -> None:
    """Verify setup/teardown leaves no leftover namespaces."""
    print("\n--- Namespace cleanup (integration) ---")
    from topology import Testbed

    # Find a usable interface
    iface = _find_interface()
    if not iface:
        check("skip: no usable interface", True)
        return

    tb = Testbed(iface)
    tb.setup()

    # Verify namespaces exist
    r = subprocess.run(["ip", "netns", "list"], capture_output=True, text=True)
    check("ns_client exists after setup", CLIENT_NS in r.stdout)
    check("ns_server exists after setup", SERVER_NS in r.stdout)

    tb.teardown()

    r = subprocess.run(["ip", "netns", "list"], capture_output=True, text=True)
    check("ns_client gone after teardown", CLIENT_NS not in r.stdout)
    check("ns_server gone after teardown", SERVER_NS not in r.stdout)


def test_repeated_iperf(repeats: int = 5) -> None:
    """
    Run the same (Ideal_LAN, Short_Burst, Default) test N times and check
    that throughput has a coefficient of variation (CV) below 15%.
    """
    print(f"\n--- Repeatability test ({repeats} runs, integration) ---")
    from topology import Testbed
    from strategies import apply_strategy
    from config import IPERF_PORT, CLIENT_NS, SERVER_IP, SETTLE_TIME

    iface = _find_interface()
    if not iface:
        check("skip: no usable interface", True)
        return

    tb = Testbed(iface)
    tb.preflight()
    tb.save_nic_defaults()

    throughputs: List[float] = []
    try:
        tb.setup()
        tb.start_iperf_server()
        time.sleep(1)

        env = ENVIRONMENTS[0]  # Ideal_LAN
        tb.apply_environment(env)

        for i in range(repeats):
            apply_strategy("Default", env, tb.phy_iface,
                           tb.nic_defaults, CLIENT_NS)
            time.sleep(SETTLE_TIME)

            r = subprocess.run(
                ["ip", "netns", "exec", CLIENT_NS,
                 "iperf3", "-c", SERVER_IP, "-p", str(IPERF_PORT),
                 "-J", "-t", "5"],
                capture_output=True, text=True, timeout=30,
            )
            try:
                data = json.loads(r.stdout)
                bps = data["end"]["sum_sent"]["bits_per_second"]
                gbps = bps / 1e9
                throughputs.append(gbps)
                print(f"    Run {i+1}/{repeats}: {gbps:.4f} Gbps")
            except (json.JSONDecodeError, KeyError) as e:
                print(f"    Run {i+1}/{repeats}: FAILED ({e})")

        tb.clear_environment()
    finally:
        tb.stop_iperf_server()
        tb.restore_nic_defaults()
        tb.teardown()

    if len(throughputs) >= 2:
        mean = sum(throughputs) / len(throughputs)
        std = math.sqrt(sum((x - mean) ** 2 for x in throughputs)
                        / (len(throughputs) - 1))
        cv = (std / mean * 100) if mean > 0 else 999
        check(f"CV = {cv:.1f}% < 15%", cv < 15, f"mean={mean:.4f} std={std:.4f}")
        check(f"all runs produced data", len(throughputs) == repeats)
    else:
        check("enough data points", False, f"only {len(throughputs)} succeeded")


def test_nic_restore() -> None:
    """Save NIC defaults, change something, restore, and verify."""
    print("\n--- NIC restore (integration) ---")
    from topology import Testbed

    iface = _find_interface()
    if not iface:
        check("skip: no usable interface", True)
        return

    tb = Testbed(iface)
    tb.save_nic_defaults()

    original_features = dict(tb.nic_defaults.get("features", {}))
    if not original_features:
        check("skip: no features to test", True)
        return

    # Toggle something (pick the first feature we saved)
    feat_name = list(original_features.keys())[0]
    orig_state = original_features[feat_name]
    toggle = "off" if orig_state == "on" else "on"
    short_map = {
        "tcp-segmentation-offload": "tso",
        "generic-segmentation-offload": "gso",
        "generic-receive-offload": "gro",
        "tx-checksumming": "tx", "rx-checksumming": "rx",
    }
    short = short_map.get(feat_name, feat_name)

    subprocess.run(
        ["ethtool", "-K", iface, short, toggle],
        capture_output=True, check=False,
    )

    # Restore
    tb.restore_nic_defaults()

    # Verify
    import re
    r = subprocess.run(
        ["ethtool", "-k", iface], capture_output=True, text=True, check=False,
    )
    m = re.search(rf"^{re.escape(feat_name)}:\s+(on|off)", r.stdout, re.MULTILINE)
    current = m.group(1) if m else "unknown"
    check(f"{feat_name} restored to {orig_state}",
          current == orig_state, f"got {current}")


def _find_interface() -> str:
    """Find a physical interface that is UP, for integration tests."""
    r = subprocess.run(
        ["ip", "-o", "link", "show", "up"],
        capture_output=True, text=True, check=False,
    )
    for line in r.stdout.strip().split("\n"):
        parts = line.split(": ")
        if len(parts) >= 2:
            name = parts[1].split("@")[0]
            if name not in ("lo",) and not name.startswith("veth"):
                return name
    return ""


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="Benchmark stability tests")
    parser.add_argument(
        "--integration", action="store_true",
        help="Run integration tests (requires root + iperf3).",
    )
    args = parser.parse_args()

    # Unit tests (always run)
    test_parsers()
    test_environment_matrix()
    test_traffic_patterns()
    test_strategy_registry()
    test_version_parsing()
    test_testbed_robustness()
    test_online_metrics_parsing()
    test_online_featurize()
    test_online_reward()
    test_online_action_space()
    test_online_bandit_lifecycle()
    test_online_td_lifecycle()
    test_online_discretize()
    test_heuristic_warm_start()
    test_online_llm_lifecycle()
    test_static_default_lifecycle()
    test_static_heuristic_lifecycle()
    test_static_random_lifecycle()
    test_static_strategies_registration()
    test_ebpf_tuner()
    test_iperf_json_parsing()
    test_trace_io()
    test_trace_replayer_lifecycle()
    test_trace_discovery()
    test_converters_common()
    test_confiwent_converter()
    test_wetlinks_converter()
    test_all_environments_compat()

    # Integration tests (root only)
    if args.integration:
        if os.geteuid() != 0:
            print("\nERROR: integration tests require root (sudo).")
            sys.exit(1)
        test_namespace_cleanup()
        test_nic_restore()
        test_repeated_iperf()

    print(f"\n{'=' * 40}")
    print(f"Results:  {PASS} passed,  {FAIL} failed")
    print(f"{'=' * 40}")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
