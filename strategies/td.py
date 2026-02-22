"""OnlineTD: TD(0) Q-learning with linear function approximation."""

import json
import random
from typing import Any, Dict, List, Optional

from config import (
    ONLINE_CWND_CLAMP_OPTS, ONLINE_PACING_PCT_OPTS, ONLINE_RTO_MIN_OPTS,
    ONLINE_SNDBUF_OPTS, ONLINE_RCVBUF_OPTS,
)
from helpers import log, parse_rate_to_bps
from strategies._common import (
    OnlineMetrics, OnlineParams, _ONLINE_ACTIONS,
    featurize_online, compute_online_reward, heuristic_online_action,
    _snap_to_action_space,
)


# Ollama LLM prompt for online TCP tuning
_ONLINE_LLM_SYSTEM = """\
You are an expert TCP congestion control agent making per-RTT tuning decisions.
You receive batched network metrics and must choose TCP parameters.

Available action dimensions (return JSON with these keys):
- cwnd_clamp: [0, 200, 500, 1000, 2000] — max congestion window (0=unlimited)
- pacing_pct: [0, 50, 80, 100] — pacing rate as % of link speed (0=no pacing)
- rto_min: [0, 50000, 100000, 200000] — min RTO in microseconds
- sndbuf: [0, 4194304, 16777216, 33554432] — send buffer bytes (0=default)
- rcvbuf: [0, 4194304, 16777216] — receive buffer bytes (0=default)

Output ONLY a JSON object with your chosen values and brief reason:
{"cwnd_clamp": <int>, "pacing_pct": <int>, "rto_min": <int>, \
"sndbuf": <int>, "rcvbuf": <int>, "reason": "<one sentence>"}
"""

# ICL (In-Context Learning) LLM prompt — focused on state-action matching
_ONLINE_LLM_ICL_SYSTEM = """\
You are a TCP congestion control tuner. Pick parameters matching the closest historical example.

Action space (use ONLY these values):
- cwnd_clamp: [0, 300, 1000, 2000, 5000, 10000, 50000]
- pacing_pct: [0, 40, 60, 80, 90, 100, 120]
- rto_min: [0, 25000, 50000, 100000, 200000, 500000]
- sndbuf: [0, 1048576, 4194304, 16777216, 67108864]
- rcvbuf: [0, 1048576, 4194304, 16777216, 67108864]

Rules:
1. Pick the action from the EXACT-match example if available (highest reward)
2. Otherwise pick from the nearest similar example
3. If previous action had good reward (>0.5), keep similar parameters
4. If previous action had poor reward (<0), try the best historical action

Output ONLY: {"cwnd_clamp": N, "pacing_pct": N, "rto_min": N, "sndbuf": N, "rcvbuf": N}
"""

# Pattern-specific metric priorities for ICL ranking
_PATTERN_METRICS = {
    "Bulk_Transfer": {
        "primary": "throughput_gbps",
        "secondary": "retransmits",
        "primary_order": "desc",
        "secondary_order": "asc",
    },
    "High_Concurrency": {
        "primary": "throughput_gbps",
        "secondary": "retransmits",
        "primary_order": "desc",
        "secondary_order": "asc",
    },
    "Short_Burst": {
        "primary": "throughput_gbps",
        "secondary": "ttfb_ms",
        "primary_order": "desc",
        "secondary_order": "asc",
    },
    "Small_Transfer": {
        "primary": "fct_seconds",
        "secondary": "ttfb_ms",
        "primary_order": "asc",
        "secondary_order": "asc",
    },
    "Reverse_Mode": {
        "primary": "throughput_gbps",
        "secondary": "retransmits",
        "primary_order": "desc",
        "secondary_order": "asc",
    },
    "Bidirectional": {
        "primary": "throughput_gbps",
        "secondary": "retransmits",
        "primary_order": "desc",
        "secondary_order": "asc",
    },
    "UDP_Streaming_100M": {
        "primary": "lost_pct",
        "secondary": "jitter_ms",
        "primary_order": "asc",
        "secondary_order": "asc",
    },
}


_TRAFFIC_PATTERN_REWARD_CONFIG = _PATTERN_METRICS  # alias for backward compat


class OnlineTD:
    """TD(0) Q-learning with linear function approximation.

    - State: 10-dim continuous features.
    - Actions: 960 online tuning combos.
    - Weight matrix: 10 x 960 (features x actions).
    - Update: Q(s,a) = w_a . phi(s), TD target = r + gamma * max_a' Q(s', a').
    - Warm start: uses heuristic actions for first N steps (default 100).
    """

    def __init__(self, lr: float = 0.01, gamma: float = 0.9,
                 epsilon: float = 0.3, epsilon_min: float = 0.05,
                 epsilon_decay: float = 0.999, warm_start_steps: int = 100):
        self.lr = lr
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.warm_start_steps = warm_start_steps
        self.n_feat = 10
        self.n_act = len(_ONLINE_ACTIONS)
        # Weight matrix: W[feature][action]
        scale = (2.0 / self.n_feat) ** 0.5
        self.W = [[random.gauss(0, scale) for _ in range(self.n_act)]
                   for _ in range(self.n_feat)]
        self._prev_metrics: Optional[OnlineMetrics] = None
        self._prev_feat: Optional[List[float]] = None
        self._prev_action: Optional[int] = None
        self._env_rate_bps: float = 0.0
        self._initial_params: Dict[str, Any] = {}
        self._timeseries: List[Dict[str, Any]] = []
        self._step_count: int = 0

    def initialize(self, env: Dict[str, str],
                   initial_params: Dict[str, Any]) -> None:
        self._prev_metrics = None
        self._prev_feat = None
        self._prev_action = None
        self._env_rate_bps = parse_rate_to_bps(env["rate"])
        self._initial_params = initial_params
        self._timeseries = []
        self._step_count = 0

    def _q_values(self, feat: List[float]) -> List[float]:
        """Compute Q(s, a) for all actions via linear function approx."""
        q = [0.0] * self.n_act
        for a in range(self.n_act):
            v = 0.0
            for i in range(self.n_feat):
                v += feat[i] * self.W[i][a]
            q[a] = v
        return q

    def on_metrics(self, m: OnlineMetrics) -> Optional[OnlineParams]:
        """Process per-RTT metrics; TD update + action selection."""
        feat = featurize_online(m, self._prev_metrics, self._env_rate_bps)
        reward = compute_online_reward(m, self._prev_metrics,
                                       self._env_rate_bps)

        q_now = self._q_values(feat)
        self._step_count += 1

        # TD update for previous (s, a) pair
        if self._prev_feat is not None and self._prev_action is not None:
            q_max_next = max(q_now)
            td_target = reward + self.gamma * q_max_next
            q_prev = self._q_values(self._prev_feat)
            td_error = td_target - q_prev[self._prev_action]
            td_error = max(-5.0, min(5.0, td_error))  # clip gradient
            for i in range(self.n_feat):
                self.W[i][self._prev_action] += (
                    self.lr * td_error * self._prev_feat[i])

        # Action selection: warm start with heuristic, then epsilon-greedy
        if self._step_count <= self.warm_start_steps:
            # Warm start: use heuristic action (zero-shot reasonable behavior)
            h_action = heuristic_online_action(m, self._env_rate_bps)
            idx = _snap_to_action_space(h_action)
        elif random.random() < self.epsilon:
            # Exploration: random action
            idx = random.randrange(self.n_act)
        else:
            # Exploitation: best Q-value action
            idx = max(range(self.n_act), key=lambda i: q_now[i])

        self._prev_feat = feat
        self._prev_action = idx
        self._prev_metrics = m
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)

        # Convert to OnlineParams
        a = _ONLINE_ACTIONS[idx]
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
            "action_idx": idx,
            "srtt_us": m.srtt_us,
            "snd_cwnd": m.snd_cwnd,
            "total_retrans": m.total_retrans,
            "cwnd_clamp": a["cwnd_clamp"],
            "pacing_pct": a["pacing_pct"],
            "rto_min": a["rto_min"],
            "sndbuf": a["sndbuf"],
            "rcvbuf": a["rcvbuf"],
        })
        return params

    def get_timeseries(self) -> List[Dict]:
        return self._timeseries

    def save(self, path: str) -> None:
        data = {"W": self.W, "epsilon": self.epsilon}
        with open(path, "w") as f:
            json.dump(data, f)
        log(f"  Online TD agent saved to {path}")

    def load(self, path: str) -> None:
        with open(path) as f:
            data = json.load(f)
        self.W = data["W"]
        self.epsilon = data.get("epsilon", self.epsilon)
        log(f"  Online TD agent loaded from {path}")
