"""OnlineBandit: Epsilon-greedy contextual bandit over discretised per-RTT TCP features."""

import json
import random
from typing import Any, Dict, List, Optional, Tuple

from helpers import log, parse_rate_to_bps
from strategies._common import (
    OnlineMetrics, OnlineParams, _ONLINE_ACTIONS,
    featurize_online, compute_online_reward, heuristic_online_action,
    _snap_to_action_space,
)


class OnlineBandit:
    """Epsilon-greedy contextual bandit over discretised per-RTT TCP features.

    - State: 10-dim continuous features discretised into bins for Q-table.
    - Actions: 960 online tuning combos.
    - Reward: throughput_fraction - 0.5 * delta_retransmits (per RTT).
    - Warm start: uses heuristic actions for first N steps (default 100).
    """

    def __init__(self, epsilon: float = 0.3, epsilon_min: float = 0.05,
                 epsilon_decay: float = 0.999, n_bins: int = 4,
                 warm_start_steps: int = 100):
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.n_bins = n_bins
        self.warm_start_steps = warm_start_steps
        self.n_feat = 10
        self.n_act = len(_ONLINE_ACTIONS)
        # Q-table: discretised state -> (action -> (total_reward, count))
        self.q: Dict[tuple, Dict[int, Tuple[float, int]]] = {}
        self._prev_metrics: Optional[OnlineMetrics] = None
        self._env_rate_bps: float = 0.0
        self._initial_params: Dict[str, Any] = {}
        self._timeseries: List[Dict[str, Any]] = []
        self._step_count: int = 0

    def initialize(self, env: Dict[str, str],
                   initial_params: Dict[str, Any]) -> None:
        self._prev_metrics = None
        self._env_rate_bps = parse_rate_to_bps(env["rate"])
        self._initial_params = initial_params
        self._timeseries = []
        self._step_count = 0

    def _discretize_features(self, feat: List[float]) -> tuple:
        """Discretise continuous features into bins."""
        bins = []
        for v in feat:
            b = min(int(v * self.n_bins), self.n_bins - 1)
            b = max(b, 0)
            bins.append(b)
        return tuple(bins)

    def on_metrics(self, m: OnlineMetrics) -> Optional[OnlineParams]:
        """Process a per-RTT metrics event; return new params or None."""
        feat = featurize_online(m, self._prev_metrics, self._env_rate_bps)
        reward = compute_online_reward(m, self._prev_metrics,
                                       self._env_rate_bps)

        state = self._discretize_features(feat)
        self._step_count += 1

        # Update Q for previous action
        if hasattr(self, "_last_state") and self._last_state is not None:
            bucket = self.q.setdefault(self._last_state, {})
            prev_total, prev_n = bucket.get(self._last_action, (0.0, 0))
            bucket[self._last_action] = (prev_total + reward, prev_n + 1)

        # Select action: warm start with heuristic, then epsilon-greedy
        if self._step_count <= self.warm_start_steps:
            # Warm start: use heuristic action (zero-shot reasonable behavior)
            h_action = heuristic_online_action(m, self._env_rate_bps)
            idx = _snap_to_action_space(h_action)
        elif random.random() < self.epsilon or state not in self.q:
            # Exploration: random action
            idx = random.randrange(self.n_act)
        else:
            # Exploitation: best Q-value action
            idx = max(
                range(self.n_act),
                key=lambda i: (
                    self.q[state].get(i, (0.0, 0))[0]
                    / max(self.q[state].get(i, (0.0, 0))[1], 1)
                ),
            )

        self._last_state = state
        self._last_action = idx
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)
        self._prev_metrics = m

        # Convert action to OnlineParams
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
        data = {
            "epsilon": self.epsilon,
            "q": {"|".join(str(x) for x in k):
                  {str(a): list(v) for a, v in acts.items()}
                  for k, acts in self.q.items()},
        }
        with open(path, "w") as f:
            json.dump(data, f)
        log(f"  Online bandit saved to {path}")

    def load(self, path: str) -> None:
        with open(path) as f:
            data = json.load(f)
        self.epsilon = data.get("epsilon", self.epsilon)
        self.q = {}
        for k_str, acts in data.get("q", {}).items():
            k = tuple(int(x) for x in k_str.split("|"))
            self.q[k] = {int(a): tuple(v) for a, v in acts.items()}
        log(f"  Online bandit loaded from {path} ({len(self.q)} states)")
