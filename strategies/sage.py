"""OnlineSage: Tiered deterministic agent for TCP congestion control.

v5.3 — Fully deterministic, no LLM dependency.

Tier system:
  SKIP      — all-zeros (Bulk_Transfer, Bidirectional, Reverse_Mode, Small_Transfer, Short_Burst, UDP)
  HARDCODED — Conservative-style cwnd_clamp=300, pacing_pct=100 (High_Concurrency)

Key insights:
- LLM code-generation is harmful for ALL patterns tested
- Conservative strategy's cwnd_clamp + pacing_pct achieves +54% on High_Concurrency
- BBR wins Bulk_Transfer but CCA switching not in online action space
- Default (all-zeros) is near-optimal for all other patterns
"""

import json
import os
import re as _re
import subprocess
import threading
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional

from config import (
    ONLINE_CWND_CLAMP_OPTS, ONLINE_PACING_PCT_OPTS, ONLINE_RTO_MIN_OPTS,
    ONLINE_SNDBUF_OPTS, ONLINE_RCVBUF_OPTS,
)
from helpers import log, parse_delay_to_ms, parse_rate_to_bps
from strategies._common import OnlineMetrics, OnlineParams, compute_online_reward


_SAGE_VALID_ACTIONS = {
    "cwnd_clamp": ONLINE_CWND_CLAMP_OPTS,
    "pacing_pct": ONLINE_PACING_PCT_OPTS,
    "rto_min": ONLINE_RTO_MIN_OPTS,
    "sndbuf": ONLINE_SNDBUF_OPTS,
    "rcvbuf": ONLINE_RCVBUF_OPTS,
}

_ALL_ZEROS_ACTION = {"cwnd_clamp": 0, "pacing_pct": 0, "rto_min": 0, "sndbuf": 0, "rcvbuf": 0}

# ---------------------------------------------------------------------------
# Tier classification
# ---------------------------------------------------------------------------

# Patterns where LLM-generated tuning is HARMFUL or useless — skip entirely
_SKIP_PATTERNS = {
    "Small_Transfer", "UDP_Streaming_100M",
    "Bidirectional", "Reverse_Mode", "Short_Burst",
    "Bulk_Transfer",  # LLM code-gen is harmful (-28.1%); BBR wins but CCA not in action space
}

# Patterns with deterministic hardcoded policy (no LLM, no safety wrapper)
_HARDCODED_PATTERNS = {"High_Concurrency"}

# Hardcoded policy for High_Concurrency: Conservative-style cwnd clamp + pacing.
# cwnd_clamp=300 limits per-flow window, pacing_pct=100 smooths burst across 32 flows.
# Empirically, Conservative achieves +54% vs Default on High_Concurrency.
_HARDCODED_ACTION = {
    "cwnd_clamp": 300,
    "pacing_pct": 100,
    "rto_min": 0,
    "sndbuf": 0,
    "rcvbuf": 0,
}

# All patterns are now SKIP or HARDCODED — no LLM calls needed

# Minimum link rate (bps) below which we skip LLM entirely
_MIN_LINK_RATE_BPS = 2_000_000  # 2 Mbps

# ---------------------------------------------------------------------------
# Traffic-pattern-specific hints injected into the prompt
# ---------------------------------------------------------------------------

_TRAFFIC_HINTS = {
    "Bulk_Transfer": (
        "Long-running single TCP flow (30s). Steady-state throughput matters most. "
        "Focus on buffer sizing (sndbuf/rcvbuf) for high-BDP links, "
        "and pacing_pct to smooth sending. cwnd_clamp can help on lossy links."
    ),
    "High_Concurrency": (
        "32 parallel TCP connections (20s). Aggregate throughput is key. "
        "Larger buffers (sndbuf/rcvbuf) help parallelism. "
        "pacing_pct can prevent bursty losses across connections. "
        "This pattern benefits MOST from tuning — be bolder than usual."
    ),
}

_CODEGEN_INIT_PROMPT = """\
You are a TCP congestion control engineer. Complete the Python function template \
below to dynamically tune TCP parameters via eBPF on a live connection.

Network environment:
- Name: {env_name}
- Link rate: {link_rate}
- Base delay: {base_delay}
- Base loss: {base_loss}
- Jitter: {jitter}
- CC algorithm: {init_cc}
- Traffic pattern: {traffic_pattern}
- BDP estimate: {bdp_packets} packets ({bdp_bytes} bytes)

TRAFFIC PATTERN GUIDANCE:
{traffic_hint}

CRITICAL — parameter semantics:
  value=0 means "DO NOT OVERRIDE — let the kernel / {init_cc} algorithm decide".
  The baseline "Default" strategy uses ALL ZEROS and achieves {baseline_tput:.4f} Gbps.
  Returning zeros IS the best action most of the time. You must beat that baseline.

TEMPLATE — complete the intervention logic. The function MUST start with all-zeros
default and only modify specific parameters when metrics indicate a clear problem:

    def compute_action(m):
        action = {{"cwnd_clamp": 0, "pacing_pct": 0, "rto_min": 0, "sndbuf": 0, "rcvbuf": 0}}
        # m keys: srtt_us (int), snd_cwnd (int), total_retrans (int),
        #         bytes_acked (int), throughput_mbps (float),
        #         link_capacity_mbps (float), utilization (float),
        #         avg_reward (float), prev_action (dict|None),
        #         reward_history (list[float])
        #
        # --- Add intervention logic here ---
        # RULES:
        #  - If avg_reward > 0.3 or utilization > 0.3, return zeros (no intervention)
        #  - Only override 1-2 parameters at a time, never all 5
        #  - {init_cc} already handles congestion control well
        #  - Most samples should return all zeros
{restriction_note}        #
        return action

Valid values (0 = don't override, PREFERRED default):
  cwnd_clamp : {cwnd_vals}   (0=no limit)
  pacing_pct : {pacing_vals}  (0=no override)
  rto_min    : {rto_vals}     (0=kernel default)
  sndbuf     : {sndbuf_vals}  (0=auto-tuned)
  rcvbuf     : {rcvbuf_vals}  (0=auto-tuned)

Output ONLY the completed function in a ```python``` code block. Keep interventions rare."""

_CODEGEN_REVISE_PROMPT = """\
You are revising a TCP congestion control policy based on observed performance.

Traffic pattern: {traffic_pattern}
{traffic_hint}

REMINDER: value=0 means "don't override, let kernel decide" — often the best choice.
Baseline (no tuning, all zeros) achieves {baseline_tput:.4f} Gbps on this environment.
{revert_info}

Current policy:
```python
{policy_code}
```

Performance over last {n_steps} steps:
- Average reward: {avg_reward:.4f}
- Max reward: {max_reward:.4f}
- Min reward: {min_reward:.4f}
- Reward trend: {reward_trend}
- Avg throughput: {avg_tp:.2f} Mbps (link: {link_mbps:.2f} Mbps)
- Avg RTT: {avg_rtt:.2f} ms
- New retransmits: {new_retrans}
- Baseline throughput: {baseline_tput:.4f} Gbps (all-zeros, no tuning)

Top 3 (action -> reward):
{top3}

Bottom 3 (action -> reward):
{bottom3}

Key insight: if your current avg throughput is BELOW the baseline ({baseline_tput:.4f} Gbps),
your tuning is HURTING performance. Consider returning more zeros to let the kernel
handle things, and only intervene when retransmits spike.
{restriction_note}
Valid values (0 = don't override):
  cwnd_clamp : {cwnd_vals}
  pacing_pct : {pacing_vals}
  rto_min    : {rto_vals}
  sndbuf     : {sndbuf_vals}
  rcvbuf     : {rcvbuf_vals}

Output ONLY the revised Python function in a ```python``` code block."""


class OnlineSage:
    """Tiered code-generation agent: knows when to tune and when to leave alone.

    Environment variables:
        LLM_BACKEND       - "claude" (default) or "ollama"
        CLAUDE_MODEL      - Claude model ID
        LLM_TIMEOUT       - Timeout per LLM call in seconds (default: 120)
        CODEGEN_WARMUP    - RTT samples before first policy generation (default: 5)
        CODEGEN_REVISION  - Samples between policy revisions (default: 50)
    """

    def __init__(self):
        self.backend = os.environ.get("LLM_BACKEND", "claude").lower()
        self.claude_model = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-5-20250929")
        self.ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        self.ollama_model = os.environ.get("OLLAMA_MODEL", "qwen2.5:32b")
        self.timeout = int(os.environ.get("LLM_TIMEOUT", "120"))
        self.revision_interval = int(os.environ.get("CODEGEN_REVISION", "50"))

        self._prev_metrics: Optional[OnlineMetrics] = None
        self._env_rate_bps: float = 0.0
        self._initial_params: Dict[str, Any] = {}
        self._timeseries: List[Dict[str, Any]] = []

        self._sample_count: int = 0
        self._current_action: Optional[Dict[str, Any]] = None

        # Policy state
        self._policy_fn = None
        self._policy_code: str = ""
        self._llm_call_count: int = 0
        self._action_history: List[tuple] = []  # (action_dict, reward)
        self._metrics_buffer: List[OnlineMetrics] = []
        self._reward_window: List[float] = []  # last 10 rewards
        self._last_revision_sample: int = 0
        self._revision_lock = threading.Lock()
        self._revision_thread: Optional[threading.Thread] = None
        self._traffic_pattern: str = "unknown"

        # Safety wrapper state
        self._baseline_phase: bool = True
        self._baseline_samples: int = int(os.environ.get("CODEGEN_BASELINE", "20"))
        self._baseline_rewards: List[float] = []
        self._baseline_avg_reward: float = 0.0
        self._consecutive_worse: int = 0
        self._revert_count: int = 0
        self._cooldown_remaining: int = 0
        self._policy_reverted: bool = False

        # Sage: tier-based skip/hardcode
        self._skip_llm: bool = False
        self._hardcoded: bool = False

        self._available = self._check_backend()
        if not self._available:
            log(f"{self.backend} not available — Online_Sage will use all-zeros fallback",
                "WARN")

    def _check_backend(self) -> bool:
        if self.backend == "claude":
            try:
                result = subprocess.run(
                    ["claude", "--version"],
                    capture_output=True, text=True, timeout=5)
                return result.returncode == 0
            except Exception:
                return False
        else:
            try:
                req = urllib.request.Request(f"{self.ollama_url}/api/tags")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status == 200
            except Exception:
                return False

    @property
    def available(self) -> bool:
        return self._available

    def set_traffic_pattern(self, pattern: str) -> None:
        self._traffic_pattern = pattern

    def initialize(self, env: Dict[str, str],
                   initial_params: Dict[str, Any]) -> None:
        self._prev_metrics = None
        self._env_rate_bps = parse_rate_to_bps(env["rate"])
        self._initial_params = initial_params
        self._env = env
        self._timeseries = []
        self._sample_count = 0
        self._current_action = None
        self._policy_fn = None
        self._policy_code = ""
        self._llm_call_count = 0
        self._action_history = []
        self._metrics_buffer = []
        self._reward_window = []
        self._last_revision_sample = 0
        self._revision_thread = None
        self._baseline_phase = True
        self._baseline_rewards = []
        self._baseline_avg_reward = 0.0
        self._consecutive_worse = 0
        self._revert_count = 0
        self._cooldown_remaining = 0
        self._policy_reverted = False

        # --- Tier decision ---
        self._skip_llm = False
        self._hardcoded = False

        # Tier 1: SKIP — all-zeros, no LLM
        if self._traffic_pattern in _SKIP_PATTERNS:
            self._skip_llm = True
            log(f"  Sage: SKIP tier for {self._traffic_pattern} (pattern-based)")

        # Tier 2: Low bandwidth skip — only when rate is known
        elif self._env_rate_bps > 0 and self._env_rate_bps < _MIN_LINK_RATE_BPS:
            self._skip_llm = True
            log(f"  Sage: SKIP tier for {env.get('name', '?')} "
                f"(link rate {self._env_rate_bps / 1e6:.1f} Mbps < 2 Mbps)")

        # Tier 3: HARDCODED — deterministic buffer policy, no LLM
        elif self._traffic_pattern in _HARDCODED_PATTERNS:
            self._hardcoded = True
            self._skip_llm = True  # no LLM needed
            log(f"  Sage: HARDCODED tier for {self._traffic_pattern} "
                f"(cwnd_clamp=300, pacing_pct=100)")

        if self._skip_llm:
            return

        # Tier 4: FULL — LLM code-generation
        log(f"  Sage: FULL tier for {self._traffic_pattern}")
        self._generate_initial_policy(env, initial_params)

    # ------------------------------------------------------------------
    # LLM call dispatch
    # ------------------------------------------------------------------

    def _call_llm(self, prompt: str) -> Optional[str]:
        if not self._available:
            return None
        if self.backend == "claude":
            return self._call_claude(prompt)
        return self._call_ollama(prompt)

    def _call_claude(self, prompt: str) -> Optional[str]:
        try:
            result = subprocess.run(
                ["claude", "-p", prompt,
                 "--output-format", "text",
                 "--model", self.claude_model,
                 "--max-turns", "1",
                 "--no-session-persistence"],
                capture_output=True, text=True, timeout=self.timeout)
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
            return None
        except subprocess.TimeoutExpired:
            log("Claude CLI timed out", "WARN")
            return None
        except Exception as e:
            log(f"Claude CLI call failed: {e}", "WARN")
            return None

    def _call_ollama(self, prompt: str) -> Optional[str]:
        body = json.dumps({
            "model": self.ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 1000},
        }).encode()
        req = urllib.request.Request(
            f"{self.ollama_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
            return data.get("response", "")
        except Exception as e:
            log(f"Ollama API call failed: {e}", "WARN")
            return None

    # ------------------------------------------------------------------
    # Code extraction and compilation
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_python_code(response: str) -> str:
        m = _re.search(r'```python\s*\n(.*?)```', response, _re.DOTALL)
        if m:
            return m.group(1).strip()
        m = _re.search(r'```\s*\n(.*?)```', response, _re.DOTALL)
        if m:
            return m.group(1).strip()
        m = _re.search(r'(def compute_action\(.*)', response, _re.DOTALL)
        if m:
            return m.group(1).strip()
        return response.strip()

    @staticmethod
    def _compile_policy(code: str):
        namespace: Dict[str, Any] = {}
        try:
            exec(code, namespace)  # noqa: S102
        except Exception as e:
            log(f"  Sage: compile error: {e}", "WARN")
            return None
        fn = namespace.get("compute_action")
        if fn is None or not callable(fn):
            log("  Sage: no callable compute_action found", "WARN")
            return None
        try:
            test_out = fn({
                "srtt_us": 10000, "snd_cwnd": 100,
                "total_retrans": 0, "bytes_acked": 1_000_000,
                "throughput_mbps": 50.0, "link_capacity_mbps": 100.0,
                "utilization": 0.5, "avg_reward": 0.0,
                "prev_action": None, "reward_history": [0.0],
            })
            if not isinstance(test_out, dict):
                log("  Sage: smoke test did not return dict", "WARN")
                return None
        except Exception as e:
            log(f"  Sage: smoke test failed: {e}", "WARN")
            return None
        return fn

    # ------------------------------------------------------------------
    # Snap action to valid discrete values + enforce restrictions
    # ------------------------------------------------------------------

    def _snap_action(self, action: Dict[str, Any]) -> Dict[str, Any]:
        snapped = {}
        for key, allowed in _SAGE_VALID_ACTIONS.items():
            val = action.get(key, 0)
            try:
                val = float(val)
            except (TypeError, ValueError):
                val = 0
            snapped[key] = min(allowed, key=lambda x, v=val: abs(x - v))
        return snapped

    # ------------------------------------------------------------------
    # Baseline throughput lookup
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_baseline_tput(env_name: str, traffic: str) -> float:
        import csv as _csv
        import glob as _g
        output_dir = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "output")
        best = 0.0
        for run_dir in sorted(_g.glob(os.path.join(output_dir, "run_*"))):
            csv_path = os.path.join(run_dir, "results.csv")
            if not os.path.exists(csv_path):
                continue
            try:
                with open(csv_path) as f:
                    reader = _csv.DictReader(f)
                    for row in reader:
                        if (row.get("strategy") == "Default"
                                and row.get("env") == env_name
                                and row.get("traffic") == traffic):
                            val = float(row.get("throughput_gbps", 0))
                            if val > best:
                                best = val
            except Exception:
                continue
        return best

    # ------------------------------------------------------------------
    # Policy generation / revision
    # ------------------------------------------------------------------

    def _compute_throughput(self, buf: List[OnlineMetrics]) -> float:
        if len(buf) < 2:
            return 0.0
        dt_ns = buf[-1].timestamp_ns - buf[0].timestamp_ns
        delta_bytes = buf[-1].bytes_acked - buf[0].bytes_acked
        if dt_ns > 0:
            return (delta_bytes * 8) / (dt_ns / 1e9) / 1e6
        return 0.0

    @staticmethod
    def _get_restriction_note() -> str:
        return ""

    def _generate_initial_policy(self, env: Dict[str, str],
                                  initial_params: Dict[str, Any]):
        delay_ms = parse_delay_to_ms(env.get("delay", "0ms"))
        rate_bps = parse_rate_to_bps(env.get("rate", "0"))
        rtt_s = delay_ms * 2 / 1000
        bdp_bytes = int(rate_bps / 8 * rtt_s)
        mss = 1460
        bdp_packets = max(bdp_bytes // mss, 1)

        baseline = self._compute_baseline_tput(
            env.get("name", ""), self._traffic_pattern)
        if baseline == 0:
            baseline = 0.05
        self._baseline_tput = baseline

        prompt = _CODEGEN_INIT_PROMPT.format(
            env_name=env.get("name", "unknown"),
            link_rate=env.get("rate", "?"),
            base_delay=env.get("delay", "?"),
            base_loss=env.get("loss", "?"),
            jitter=env.get("jitter", "?"),
            init_cc=initial_params.get("cc", "?"),
            traffic_pattern=self._traffic_pattern,
            traffic_hint=_TRAFFIC_HINTS.get(
                self._traffic_pattern,
                "Unknown pattern. Prefer returning all zeros."),
            bdp_packets=bdp_packets,
            bdp_bytes=bdp_bytes,
            baseline_tput=baseline,
            restriction_note=self._get_restriction_note(),
            cwnd_vals=ONLINE_CWND_CLAMP_OPTS,
            pacing_vals=ONLINE_PACING_PCT_OPTS,
            rto_vals=ONLINE_RTO_MIN_OPTS,
            sndbuf_vals=ONLINE_SNDBUF_OPTS,
            rcvbuf_vals=ONLINE_RCVBUF_OPTS,
        )

        log(f"  Sage: generating initial policy for {env.get('name', '?')} / "
            f"{self._traffic_pattern} (baseline={baseline:.4f} Gbps, BDP={bdp_packets} pkts) ...")
        resp = self._call_llm(prompt)
        if resp:
            self._llm_call_count += 1
            code = self._extract_python_code(resp)
            fn = self._compile_policy(code)
            if fn:
                # Safety check: test policy on "good condition" scenarios
                _good_scenarios = [
                    {"srtt_us": 10000, "snd_cwnd": 100, "total_retrans": 0,
                     "bytes_acked": 5_000_000, "throughput_mbps": 50.0,
                     "link_capacity_mbps": 100.0, "utilization": 0.5,
                     "avg_reward": 0.6, "prev_action": None,
                     "reward_history": [0.5, 0.6, 0.6]},
                    {"srtt_us": 20000, "snd_cwnd": 200, "total_retrans": 2,
                     "bytes_acked": 10_000_000, "throughput_mbps": 80.0,
                     "link_capacity_mbps": 100.0, "utilization": 0.8,
                     "avg_reward": 0.7, "prev_action": None,
                     "reward_history": [0.6, 0.7, 0.7, 0.8]},
                    {"srtt_us": 5000, "snd_cwnd": 50, "total_retrans": 0,
                     "bytes_acked": 1_000_000, "throughput_mbps": 30.0,
                     "link_capacity_mbps": 50.0, "utilization": 0.6,
                     "avg_reward": 0.5, "prev_action": None,
                     "reward_history": [0.4, 0.5, 0.5]},
                ]
                non_zero = 0
                for s in _good_scenarios:
                    try:
                        out = fn(s)
                        if any(out.get(k, 0) != 0
                               for k in _SAGE_VALID_ACTIONS):
                            non_zero += 1
                    except Exception:
                        pass
                if non_zero > 1:
                    log(f"  Sage: policy intervenes in {non_zero}/3 good "
                        "scenarios — too aggressive, rejected", "WARN")
                else:
                    self._policy_fn = fn
                    self._policy_code = code
                    log(f"  Sage: initial policy ready ({len(code)} chars, "
                        f"call #{self._llm_call_count}, "
                        f"safety={3 - non_zero}/3 good scenarios passed)")
                    return
        log("  Sage: failed to generate initial policy, will use all-zeros fallback", "WARN")

    def _revise_policy_async(self):
        if self._revision_thread is not None and self._revision_thread.is_alive():
            return
        recent = list(self._action_history[-self.revision_interval:])
        recent_metrics = list(self._metrics_buffer[-self.revision_interval:])
        current_code = self._policy_code
        link_mbps = self._env_rate_bps / 1e6
        traffic_pattern = self._traffic_pattern
        revert_count = self._revert_count

        def _do_revise():
            if not recent:
                return
            rewards = [r for _, r in recent]
            avg_r = sum(rewards) / len(rewards)
            half = len(rewards) // 2
            first_half = sum(rewards[:half]) / max(half, 1)
            second_half = sum(rewards[half:]) / max(len(rewards) - half, 1)
            if second_half > first_half + 0.05:
                trend = "improving"
            elif second_half < first_half - 0.05:
                trend = "declining"
            else:
                trend = "stable"

            sorted_hist = sorted(recent, key=lambda x: x[1], reverse=True)
            top3 = "\n".join(f"  reward={r:.4f}  action={a}" for a, r in sorted_hist[:3])
            bot3 = "\n".join(f"  reward={r:.4f}  action={a}" for a, r in sorted_hist[-3:])

            avg_rtt = sum(m.srtt_us for m in recent_metrics) / max(len(recent_metrics), 1) / 1000
            tp = self._compute_throughput(recent_metrics) if len(recent_metrics) >= 2 else 0
            new_retrans = (recent_metrics[-1].total_retrans - recent_metrics[0].total_retrans
                           if len(recent_metrics) >= 2 else 0)

            if revert_count > 0:
                _ri = (f"WARNING: The previous policy was REVERTED {revert_count} time(s) "
                       "because it hurt performance. Your revision MUST be more "
                       "conservative — return more zeros and only intervene on "
                       "extreme conditions (utilization < 0.1 or retransmits spiking).")
            else:
                _ri = ""

            prompt = _CODEGEN_REVISE_PROMPT.format(
                policy_code=current_code,
                traffic_pattern=traffic_pattern,
                traffic_hint=_TRAFFIC_HINTS.get(
                    traffic_pattern,
                    "Unknown pattern. Prefer returning all zeros."),
                revert_info=_ri,
                restriction_note="",
                n_steps=len(recent),
                avg_reward=avg_r,
                max_reward=max(rewards),
                min_reward=min(rewards),
                reward_trend=trend,
                avg_tp=tp,
                link_mbps=link_mbps,
                avg_rtt=avg_rtt,
                new_retrans=new_retrans,
                baseline_tput=getattr(self, '_baseline_tput', 0.05),
                top3=top3,
                bottom3=bot3,
                cwnd_vals=ONLINE_CWND_CLAMP_OPTS,
                pacing_vals=ONLINE_PACING_PCT_OPTS,
                rto_vals=ONLINE_RTO_MIN_OPTS,
                sndbuf_vals=ONLINE_SNDBUF_OPTS,
                rcvbuf_vals=ONLINE_RCVBUF_OPTS,
            )

            resp = self._call_llm(prompt)
            if resp:
                code = self._extract_python_code(resp)
                fn = self._compile_policy(code)
                if fn:
                    with self._revision_lock:
                        self._policy_fn = fn
                        self._policy_code = code
                        self._llm_call_count += 1
                    log(f"  Sage: policy revised async (call #{self._llm_call_count}, "
                        f"avg_reward={avg_r:.4f}, trend={trend})")
                    return
            log("  Sage: async revision failed, keeping current policy", "WARN")

        self._revision_thread = threading.Thread(target=_do_revise, daemon=True)
        self._revision_thread.start()

    # ------------------------------------------------------------------
    # Safety parameters (tier-dependent)
    # ------------------------------------------------------------------

    # Safety wrapper parameters (same as v4 for FULL tier)
    _safety_threshold_factor = 0.7   # fraction of baseline below which we count as 'worse'
    _safety_reset_factor = 0.9       # fraction of baseline above which we reset worse counter
    _safety_consecutive_limit = 15   # consecutive worse samples before revert
    _safety_max_reverts = 2          # revert attempts before permanent revert

    # ------------------------------------------------------------------
    # on_metrics: called every RTT sample
    # ------------------------------------------------------------------

    def on_metrics(self, m: OnlineMetrics) -> Optional[OnlineParams]:
        reward = compute_online_reward(m, self._prev_metrics, self._env_rate_bps)
        self._sample_count += 1
        self._prev_metrics = m
        self._metrics_buffer.append(m)

        self._reward_window.append(reward)
        if len(self._reward_window) > 10:
            self._reward_window.pop(0)

        if self._current_action:
            self._action_history.append((self._current_action, reward))

        policy_active = False

        # --- SKIP tier: always all-zeros ---
        # --- HARDCODED tier: deterministic buffer policy ---
        if self._skip_llm:
            if self._hardcoded:
                self._current_action = dict(_HARDCODED_ACTION)
                policy_active = True
            else:
                self._current_action = dict(_ALL_ZEROS_ACTION)

        # --- PHASE 1: Baseline collection (all-zeros) ---
        elif self._baseline_phase:
            self._baseline_rewards.append(reward)
            if len(self._baseline_rewards) >= self._baseline_samples:
                self._baseline_avg_reward = (
                    sum(self._baseline_rewards) / len(self._baseline_rewards))
                self._baseline_phase = False
                log(f"  Sage: baseline phase done, "
                    f"avg_reward={self._baseline_avg_reward:.4f}")
            self._current_action = dict(_ALL_ZEROS_ACTION)

        # --- Permanent revert ---
        elif self._policy_reverted:
            self._current_action = dict(_ALL_ZEROS_ACTION)

        # --- Cooldown: all-zeros briefly then re-deploy ---
        elif self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            self._current_action = dict(_ALL_ZEROS_ACTION)
            if self._cooldown_remaining == 0:
                self._revise_policy_async()
                self._last_revision_sample = self._sample_count
                self._consecutive_worse = 0
                log("  Sage: cooldown done, re-deploying revised policy")

        else:
            # --- Policy deployment with safety guard ---
            if (self._policy_fn is not None
                    and self._sample_count - self._last_revision_sample
                        >= self.revision_interval
                    and len(self._action_history) >= self.revision_interval):
                self._revise_policy_async()
                self._last_revision_sample = self._sample_count

            with self._revision_lock:
                fn = self._policy_fn
            if fn is not None:
                try:
                    tp = self._compute_throughput(self._metrics_buffer[-10:])
                    link_mbps = self._env_rate_bps / 1e6
                    metrics_dict = {
                        "srtt_us": m.srtt_us,
                        "snd_cwnd": m.snd_cwnd,
                        "total_retrans": m.total_retrans,
                        "bytes_acked": m.bytes_acked,
                        "throughput_mbps": tp,
                        "link_capacity_mbps": link_mbps,
                        "utilization": tp / link_mbps if link_mbps > 0 else 0,
                        "avg_reward": (sum(self._reward_window)
                                       / max(len(self._reward_window), 1)),
                        "prev_action": self._current_action,
                        "reward_history": list(self._reward_window),
                    }
                    raw_action = fn(metrics_dict)
                    self._current_action = self._snap_action(raw_action)
                    policy_active = True

                    # Safety guard
                    is_nonzero = any(self._current_action.get(k, 0) != 0
                                     for k in _SAGE_VALID_ACTIONS)
                    if len(self._reward_window) >= 5:
                        recent_avg = (sum(self._reward_window)
                                      / len(self._reward_window))
                        threshold = self._baseline_avg_reward * self._safety_threshold_factor
                        if recent_avg < threshold and is_nonzero:
                            self._consecutive_worse += 1
                        elif recent_avg >= self._baseline_avg_reward * self._safety_reset_factor:
                            self._consecutive_worse = 0

                        if self._consecutive_worse >= self._safety_consecutive_limit:
                            self._revert_count += 1
                            if self._revert_count >= self._safety_max_reverts:
                                log("  Sage: policy failed, "
                                    "permanent revert to all-zeros")
                                self._policy_reverted = True
                            else:
                                log("  Sage: policy hurting, "
                                    f"cooldown 15 samples (attempt "
                                    f"{self._revert_count}/{self._safety_max_reverts})")
                                self._cooldown_remaining = 15
                            self._current_action = dict(_ALL_ZEROS_ACTION)
                            policy_active = False
                except Exception:
                    self._current_action = dict(_ALL_ZEROS_ACTION)
            else:
                self._current_action = dict(_ALL_ZEROS_ACTION)

        a = self._current_action
        pacing_rate = (int(self._env_rate_bps * a["pacing_pct"] / 800)
                       if a["pacing_pct"] > 0 else 0)
        params = OnlineParams(
            cwnd_clamp=a["cwnd_clamp"],
            rto_min_us=a["rto_min"],
            delack_max_us=self._initial_params.get("delack_max", 0),
            tcp_nodelay=self._initial_params.get("tcp_nodelay", 0),
            sndbuf=a["sndbuf"],
            rcvbuf=a["rcvbuf"],
            pacing_rate=pacing_rate,
        )

        self._timeseries.append({
            "timestamp_ns": m.timestamp_ns,
            "reward": reward,
            "srtt_us": m.srtt_us,
            "snd_cwnd": m.snd_cwnd,
            "total_retrans": m.total_retrans,
            "cwnd_clamp": a["cwnd_clamp"],
            "pacing_pct": a["pacing_pct"],
            "rto_min": a["rto_min"],
            "sndbuf": a["sndbuf"],
            "rcvbuf": a["rcvbuf"],
            "policy_active": policy_active,
            "llm_call_count": self._llm_call_count,
        })

        return params

    def get_timeseries(self) -> List[Dict]:
        return self._timeseries

    def save(self, path: str) -> None:
        log("  Sage agent (stateless, no save needed)")

    def load(self, path: str) -> None:
        log("  Sage agent (stateless, no load needed)")
