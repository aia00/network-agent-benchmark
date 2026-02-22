"""OnlineLLM_Zero_Shot: Zero-shot LLM-based online TCP tuning."""

import json
import os
import random
import re as _re
import subprocess
import urllib.request
import urllib.error
from typing import Any, Dict, List, Optional

from config import (
    ONLINE_CWND_CLAMP_OPTS, ONLINE_PACING_PCT_OPTS, ONLINE_RTO_MIN_OPTS,
    ONLINE_SNDBUF_OPTS, ONLINE_RCVBUF_OPTS,
)
from helpers import log, parse_rate_to_bps
from strategies._common import OnlineMetrics, OnlineParams, compute_online_reward
from strategies.td import _ONLINE_LLM_SYSTEM


class OnlineLLM_Zero_Shot:
    """Zero-shot LLM-based online TCP tuning via Ollama.

    Every N RTT samples, the agent:
    1. Summarises the last N metrics (avg RTT, throughput, loss).
    2. Calls Ollama for a tuning decision (without historical examples).
    3. Applies the new parameters until the next batch.

    Between LLM calls, the previous action is reused (no latency impact).

    For large models (e.g. 30B), use --time-scale to slow down trace replay,
    giving the LLM more time to respond between decisions.

    Configuration via environment variables:
        OLLAMA_URL      - Ollama API endpoint (default: http://localhost:11434)
        OLLAMA_MODEL    - Model name (default: qwen2.5:32b)
        OLLAMA_TIMEOUT  - Request timeout in seconds (default: 600)
        ONLINE_LLM_BATCH- RTT samples per LLM call (default: 30)
    """

    def __init__(self):
        self.backend = os.environ.get("LLM_BACKEND", "claude").lower()
        self.claude_model = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-5-20250929")
        self.ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434").rstrip("/")
        self.ollama_model = os.environ.get("OLLAMA_MODEL", "qwen2.5:32b")
        self.timeout = int(os.environ.get("LLM_TIMEOUT", "120"))
        self.batch_size = int(os.environ.get("ONLINE_LLM_BATCH", "30"))

        self._prev_metrics: Optional[OnlineMetrics] = None
        self._env_rate_bps: float = 0.0
        self._initial_params: Dict[str, Any] = {}
        self._timeseries: List[Dict[str, Any]] = []

        # Batch accumulation
        self._batch: List[OnlineMetrics] = []
        self._batch_rewards: List[float] = []

        # Current action (reused between LLM calls)
        self._current_action: Optional[Dict[str, Any]] = None
        self._sample_count: int = 0

        # Fallback action (random or default)
        self._default_action = {
            "cwnd_clamp": 0, "pacing_pct": 0, "rto_min": 0,
            "sndbuf": 0, "rcvbuf": 0,
        }

        # Check backend availability
        self._available = self._check_backend()
        if not self._available:
            log(f"{self.backend} not available — Online_LLM_Zero_Shot will use random fallback",
                "WARN")

    def _check_backend(self) -> bool:
        """Check if the selected LLM backend is reachable."""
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

    def initialize(self, env: Dict[str, str],
                   initial_params: Dict[str, Any]) -> None:
        self._prev_metrics = None
        self._env_rate_bps = parse_rate_to_bps(env["rate"])
        self._initial_params = initial_params
        self._timeseries = []
        self._batch = []
        self._batch_rewards = []
        self._current_action = None
        self._sample_count = 0

    def _summarise_batch(self) -> str:
        """Create a text summary of the current batch for the LLM."""
        if not self._batch:
            return "No metrics collected yet."

        n = len(self._batch)
        avg_rtt = sum(m.srtt_us for m in self._batch) / n
        avg_cwnd = sum(m.snd_cwnd for m in self._batch) / n
        total_retrans = self._batch[-1].total_retrans - self._batch[0].total_retrans
        avg_reward = sum(self._batch_rewards) / len(self._batch_rewards) if self._batch_rewards else 0

        # Compute approximate throughput
        if len(self._batch) >= 2:
            dt_ns = self._batch[-1].timestamp_ns - self._batch[0].timestamp_ns
            delta_bytes = self._batch[-1].bytes_acked - self._batch[0].bytes_acked
            if dt_ns > 0:
                throughput_mbps = (delta_bytes * 8) / (dt_ns / 1e9) / 1e6
            else:
                throughput_mbps = 0
        else:
            throughput_mbps = 0

        link_mbps = self._env_rate_bps / 1e6
        utilisation = (throughput_mbps / link_mbps * 100) if link_mbps > 0 else 0

        return (
            f"Batch of {n} RTT samples:\n"
            f"  avg_rtt_ms: {avg_rtt / 1000:.2f}\n"
            f"  avg_cwnd: {avg_cwnd:.0f}\n"
            f"  throughput_mbps: {throughput_mbps:.1f}\n"
            f"  link_capacity_mbps: {link_mbps:.1f}\n"
            f"  utilisation_pct: {utilisation:.1f}\n"
            f"  new_retransmits: {total_retrans}\n"
            f"  avg_reward: {avg_reward:.3f}\n"
            f"\nCurrent action: {self._current_action or 'none (first batch)'}"
        )

    def _call_llm(self, prompt: str) -> Optional[str]:
        """Dispatch LLM call to the selected backend."""
        if not self._available:
            return None
        if self.backend == "claude":
            return self._call_claude(prompt)
        return self._call_ollama(prompt)

    def _call_claude(self, prompt: str) -> Optional[str]:
        """Call Claude Code CLI in print mode."""
        full_prompt = _ONLINE_LLM_SYSTEM.strip() + "\n\n" + prompt
        try:
            result = subprocess.run(
                ["claude", "-p", full_prompt,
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
        """Call Ollama API and return the response text."""
        body = json.dumps({
            "model": self.ollama_model,
            "prompt": prompt,
            "system": _ONLINE_LLM_SYSTEM,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 200,
                "num_gpu": -1,
            },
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

    def _parse_llm_action(self, text: str) -> Optional[Dict[str, Any]]:
        """Parse LLM response to extract action dict."""
        try:
            # Find JSON object in response
            match = _re.search(r'\{[^{}]+\}', text)
            if not match:
                return None
            obj = json.loads(match.group(0))

            # Validate and clamp to allowed values
            action = {}
            for key, allowed in [
                ("cwnd_clamp", ONLINE_CWND_CLAMP_OPTS),
                ("pacing_pct", ONLINE_PACING_PCT_OPTS),
                ("rto_min", ONLINE_RTO_MIN_OPTS),
                ("sndbuf", ONLINE_SNDBUF_OPTS),
                ("rcvbuf", ONLINE_RCVBUF_OPTS),
            ]:
                val = obj.get(key, 0)
                # Find closest allowed value
                action[key] = min(allowed, key=lambda x: abs(x - val))

            return action
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def _random_action(self) -> Dict[str, Any]:
        """Return a random valid action."""
        return {
            "cwnd_clamp": random.choice(ONLINE_CWND_CLAMP_OPTS),
            "pacing_pct": random.choice(ONLINE_PACING_PCT_OPTS),
            "rto_min": random.choice(ONLINE_RTO_MIN_OPTS),
            "sndbuf": random.choice(ONLINE_SNDBUF_OPTS),
            "rcvbuf": random.choice(ONLINE_RCVBUF_OPTS),
        }

    def on_metrics(self, m: OnlineMetrics) -> Optional[OnlineParams]:
        """Process per-RTT metrics; batch and call LLM every N samples."""
        reward = compute_online_reward(m, self._prev_metrics, self._env_rate_bps)
        self._batch.append(m)
        self._batch_rewards.append(reward)
        self._sample_count += 1
        self._prev_metrics = m

        # Check if we should call LLM
        if self._sample_count >= self.batch_size:
            summary = self._summarise_batch()
            prompt = f"Based on these TCP metrics, choose optimal parameters:\n\n{summary}"

            resp = self._call_llm(prompt)
            if resp:
                action = self._parse_llm_action(resp)
                if action:
                    log(f"  LLM chose action: {action}")
                    self._current_action = action
                else:
                    log("  LLM response unparseable, using random fallback", "WARN")
                    self._current_action = self._random_action()
            else:
                log("  LLM unavailable, using random fallback", "WARN")
                self._current_action = self._random_action()

            # Reset batch
            self._batch = []
            self._batch_rewards = []
            self._sample_count = 0

        # Use current action (or default if no LLM call yet)
        if self._current_action is None:
            # First batch: use a conservative default until LLM responds
            self._current_action = self._default_action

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
            "llm_batch_trigger": self._sample_count == 0,  # True when LLM was just called
        })

        return params

    def get_timeseries(self) -> List[Dict]:
        return self._timeseries

    def save(self, path: str) -> None:
        # LLM agent has no persistent state to save
        log(f"  Online LLM agent (stateless, no save needed)")

    def load(self, path: str) -> None:
        # LLM agent has no persistent state to load
        log(f"  Online LLM agent (stateless, no load needed)")
