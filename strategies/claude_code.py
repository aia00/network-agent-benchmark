"""OnlineClaude_Code: Code-generation agent for TCP congestion control."""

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


_CLAUDE_CODE_VALID_ACTIONS = {
    "cwnd_clamp": ONLINE_CWND_CLAMP_OPTS,
    "pacing_pct": ONLINE_PACING_PCT_OPTS,
    "rto_min": ONLINE_RTO_MIN_OPTS,
    "sndbuf": ONLINE_SNDBUF_OPTS,
    "rcvbuf": ONLINE_RCVBUF_OPTS,
}

_ALL_ZEROS_ACTION = {"cwnd_clamp": 0, "pacing_pct": 0, "rto_min": 0, "sndbuf": 0, "rcvbuf": 0}

# Traffic-pattern-specific hints injected into the prompt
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
    "Short_Burst": (
        "Brief 5-second TCP transfer. Startup/ramp-up phase dominates. "
        "Intervention has very limited time to help. "
        "Prefer minimal tuning; only intervene if utilization is very low."
    ),
    "Small_Transfer": (
        "10 MB transfer — connection setup and slow-start dominate. "
        "TCP tuning has almost NO effect on such small transfers. "
        "STRONGLY prefer returning all zeros."
    ),
    "Reverse_Mode": (
        "Server-to-client TCP flow (20s, -R flag). Our eBPF tunes the client side, "
        "but data flows from server. Buffer tuning (rcvbuf) on the receiver "
        "is the main lever. cwnd_clamp and pacing have no effect."
    ),
    "Bidirectional": (
        "Simultaneous upload+download (20s, --bidir). Two flows compete for "
        "the same bottleneck. VERY SENSITIVE to tuning — aggressive changes "
        "can starve one direction. Prefer all-zeros unless utilization is very low. "
        "If you must intervene, use ONLY small pacing_pct adjustments."
    ),
    "UDP_Streaming_100M": (
        "UDP streaming at 100 Mbps (20s). TCP tuning has ZERO effect on UDP traffic. "
        "ALWAYS return all zeros for this pattern."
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
        #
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

Valid values (0 = don't override):
  cwnd_clamp : {cwnd_vals}
  pacing_pct : {pacing_vals}
  rto_min    : {rto_vals}
  sndbuf     : {sndbuf_vals}
  rcvbuf     : {rcvbuf_vals}

Output ONLY the revised Python function in a ```python``` code block."""


class OnlineClaude_Code:
    """Code-generation agent: Claude writes a policy function, executed locally
    every RTT sample, and periodically revised based on reward feedback.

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
        self._revert_count: int = 0        # how many times policy was reverted
        self._cooldown_remaining: int = 0  # samples left in cooldown phase
        self._policy_reverted: bool = False # permanent revert (after 2nd failure)

        self._available = self._check_backend()
        if not self._available:
            log(f"{self.backend} not available — Online_Claude_Code will use heuristic fallback",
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

        # Generate policy NOW (before experiment starts)
        self._generate_initial_policy(env, initial_params)

    # ------------------------------------------------------------------
    # LLM call dispatch (same as Zero Shot)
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
        """Extract Python code from Claude's response (```python ... ```)."""
        m = _re.search(r'```python\s*\n(.*?)```', response, _re.DOTALL)
        if m:
            return m.group(1).strip()
        m = _re.search(r'```\s*\n(.*?)```', response, _re.DOTALL)
        if m:
            return m.group(1).strip()
        # Bare function
        m = _re.search(r'(def compute_action\(.*)', response, _re.DOTALL)
        if m:
            return m.group(1).strip()
        return response.strip()

    @staticmethod
    def _compile_policy(code: str):
        """Compile code, return compute_action callable or None."""
        namespace: Dict[str, Any] = {}
        try:
            exec(code, namespace)  # noqa: S102
        except Exception as e:
            log(f"  CodeGen: compile error: {e}", "WARN")
            return None
        fn = namespace.get("compute_action")
        if fn is None or not callable(fn):
            log("  CodeGen: no callable compute_action found", "WARN")
            return None
        # Smoke-test with dummy input
        try:
            test_out = fn({
                "srtt_us": 10000, "snd_cwnd": 100,
                "total_retrans": 0, "bytes_acked": 1_000_000,
                "throughput_mbps": 50.0, "link_capacity_mbps": 100.0,
                "utilization": 0.5, "avg_reward": 0.0,
                "prev_action": None, "reward_history": [0.0],
            })
            if not isinstance(test_out, dict):
                log("  CodeGen: smoke test did not return dict", "WARN")
                return None
        except Exception as e:
            log(f"  CodeGen: smoke test failed: {e}", "WARN")
            return None
        return fn

    # ------------------------------------------------------------------
    # Snap action to valid discrete values
    # ------------------------------------------------------------------

    @staticmethod
    def _snap_action(action: Dict[str, Any]) -> Dict[str, Any]:
        snapped = {}
        for key, allowed in _CLAUDE_CODE_VALID_ACTIONS.items():
            val = action.get(key, 0)
            try:
                val = float(val)
            except (TypeError, ValueError):
                val = 0
            snapped[key] = min(allowed, key=lambda x, v=val: abs(x - v))
        return snapped

    # ------------------------------------------------------------------
    # Heuristic fallback (same as Adaptive_Heuristic logic)
    # ------------------------------------------------------------------

    def _heuristic_action(self, m: OnlineMetrics) -> Dict[str, Any]:
        rtt_ms = m.srtt_us / 1000
        if rtt_ms > 100:
            return {"cwnd_clamp": 2000, "pacing_pct": 80,
                    "rto_min": 200000, "sndbuf": 16777216, "rcvbuf": 16777216}
        elif rtt_ms > 20:
            return {"cwnd_clamp": 5000, "pacing_pct": 100,
                    "rto_min": 50000, "sndbuf": 4194304, "rcvbuf": 4194304}
        else:
            return {"cwnd_clamp": 10000, "pacing_pct": 120,
                    "rto_min": 25000, "sndbuf": 4194304, "rcvbuf": 4194304}

    # ------------------------------------------------------------------
    # Policy generation / revision
    # ------------------------------------------------------------------

    def _compute_throughput(self, buf: List[OnlineMetrics]) -> float:
        """Compute throughput in Mbps from a buffer of metrics."""
        if len(buf) < 2:
            return 0.0
        dt_ns = buf[-1].timestamp_ns - buf[0].timestamp_ns
        delta_bytes = buf[-1].bytes_acked - buf[0].bytes_acked
        if dt_ns > 0:
            return (delta_bytes * 8) / (dt_ns / 1e9) / 1e6
        return 0.0

    @staticmethod
    def _compute_baseline_tput(env_name: str, traffic: str) -> float:
        """Look up Default strategy throughput from previous runs as a baseline."""
        import csv as _csv
        import glob as _g
        output_dir = os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), "output")
        # Search all run dirs for Default strategy results on this env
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

    def _generate_initial_policy(self, env: Dict[str, str],
                                  initial_params: Dict[str, Any]):
        """Ask LLM to write the first policy function (called in initialize, before experiment)."""
        # Compute BDP
        delay_ms = parse_delay_to_ms(env.get("delay", "0ms"))
        rate_bps = parse_rate_to_bps(env.get("rate", "0"))
        rtt_s = delay_ms * 2 / 1000  # round-trip
        bdp_bytes = int(rate_bps / 8 * rtt_s)
        mss = 1460
        bdp_packets = max(bdp_bytes // mss, 1)

        # Look up baseline throughput
        baseline = self._compute_baseline_tput(
            env.get("name", ""), self._traffic_pattern)
        if baseline == 0:
            baseline = 0.05  # conservative fallback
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
            cwnd_vals=ONLINE_CWND_CLAMP_OPTS,
            pacing_vals=ONLINE_PACING_PCT_OPTS,
            rto_vals=ONLINE_RTO_MIN_OPTS,
            sndbuf_vals=ONLINE_SNDBUF_OPTS,
            rcvbuf_vals=ONLINE_RCVBUF_OPTS,
        )

        log(f"  CodeGen: generating initial policy for {env.get('name', '?')} / "
            f"{self._traffic_pattern} (baseline={baseline:.4f} Gbps, BDP={bdp_packets} pkts) ...")
        resp = self._call_llm(prompt)
        if resp:
            self._llm_call_count += 1
            code = self._extract_python_code(resp)
            fn = self._compile_policy(code)
            if fn:
                # Safety check: test policy on "good condition" scenarios.
                # A well-behaved policy should return all-zeros when things are fine.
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
                               for k in _CLAUDE_CODE_VALID_ACTIONS):
                            non_zero += 1
                    except Exception:
                        pass
                if non_zero > 1:
                    log(f"  CodeGen: policy intervenes in {non_zero}/3 good "
                        "scenarios — too aggressive, rejected", "WARN")
                else:
                    self._policy_fn = fn
                    self._policy_code = code
                    log(f"  CodeGen: initial policy ready ({len(code)} chars, "
                        f"call #{self._llm_call_count}, "
                        f"safety={3 - non_zero}/3 good scenarios passed)")
                    return
        log("  CodeGen: failed to generate initial policy, will use heuristic fallback", "WARN")

    def _revise_policy_async(self):
        """Launch a background thread to revise the policy (non-blocking)."""
        if self._revision_thread is not None and self._revision_thread.is_alive():
            return  # revision already in progress
        # Snapshot data for the thread (avoid race conditions)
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

            # Build revert context for the prompt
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
                    log(f"  CodeGen: policy revised async (call #{self._llm_call_count}, "
                        f"avg_reward={avg_r:.4f}, trend={trend})")
                    return
            log("  CodeGen: async revision failed, keeping current policy", "WARN")

        self._revision_thread = threading.Thread(target=_do_revise, daemon=True)
        self._revision_thread.start()

    # ------------------------------------------------------------------
    # on_metrics: called every RTT sample
    # ------------------------------------------------------------------

    def on_metrics(self, m: OnlineMetrics) -> Optional[OnlineParams]:
        reward = compute_online_reward(m, self._prev_metrics, self._env_rate_bps)
        self._sample_count += 1
        self._prev_metrics = m
        self._metrics_buffer.append(m)

        # Track reward window (last 10)
        self._reward_window.append(reward)
        if len(self._reward_window) > 10:
            self._reward_window.pop(0)

        # Record action-reward history
        if self._current_action:
            self._action_history.append((self._current_action, reward))

        policy_active = False

        # --- UDP fast-path: TCP tuning has zero effect on UDP ---
        if self._traffic_pattern.startswith("UDP"):
            self._current_action = dict(_ALL_ZEROS_ACTION)

        # --- PHASE 1: Baseline collection (all-zeros) ---
        elif self._baseline_phase:
            self._baseline_rewards.append(reward)
            if len(self._baseline_rewards) >= self._baseline_samples:
                self._baseline_avg_reward = (
                    sum(self._baseline_rewards) / len(self._baseline_rewards))
                self._baseline_phase = False
                log(f"  CodeGen: baseline phase done, "
                    f"avg_reward={self._baseline_avg_reward:.4f}")
            self._current_action = dict(_ALL_ZEROS_ACTION)

        # --- Permanent revert (after 2nd failed deployment) ---
        elif self._policy_reverted:
            self._current_action = dict(_ALL_ZEROS_ACTION)

        # --- Cooldown: run all-zeros briefly then re-deploy revised policy ---
        elif self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            self._current_action = dict(_ALL_ZEROS_ACTION)
            if self._cooldown_remaining == 0:
                # Cooldown done — trigger an immediate revision before re-deploy
                self._revise_policy_async()
                self._last_revision_sample = self._sample_count
                self._consecutive_worse = 0
                log("  CodeGen: cooldown done, re-deploying revised policy")

        else:
            # --- PHASE 2: Policy deployment with safety guard ---
            # Async revision trigger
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

                    # Safety guard: revert if policy consistently hurts.
                    # Only check when we have enough samples AND the policy
                    # is actually making non-zero interventions.
                    is_nonzero = any(self._current_action.get(k, 0) != 0
                                     for k in _CLAUDE_CODE_VALID_ACTIONS)
                    if len(self._reward_window) >= 5:
                        recent_avg = (sum(self._reward_window)
                                      / len(self._reward_window))
                        threshold = self._baseline_avg_reward * 0.7
                        if recent_avg < threshold and is_nonzero:
                            self._consecutive_worse += 1
                        elif recent_avg >= self._baseline_avg_reward * 0.9:
                            # Performance is fine — reset counter
                            self._consecutive_worse = 0

                        if self._consecutive_worse >= 15:
                            self._revert_count += 1
                            if self._revert_count >= 2:
                                # 2nd revert → permanent all-zeros
                                log("  CodeGen: policy failed twice, "
                                    "permanent revert to all-zeros")
                                self._policy_reverted = True
                            else:
                                # 1st revert → cooldown then retry
                                log("  CodeGen: policy hurting, "
                                    f"cooldown 15 samples (attempt "
                                    f"{self._revert_count}/2)")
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
        log("  Claude Code agent (stateless, no save needed)")

    def load(self, path: str) -> None:
        log("  Claude Code agent (stateless, no load needed)")
