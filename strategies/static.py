"""Static baselines using the same online action space (for fair comparison)."""

import random
from typing import Any, Dict, List, Optional

from helpers import parse_rate_to_bps
from strategies._common import (
    OnlineMetrics, OnlineParams, _ONLINE_ACTIONS,
    compute_online_reward, heuristic_online_action, _snap_to_action_space,
)


class StaticDefault:
    """Static baseline: use default/neutral action (all zeros) throughout.

    This represents "no tuning" within the online action space.
    Action: cwnd_clamp=0, pacing_pct=0, rto_min=0, sndbuf=0, rcvbuf=0
    """

    def __init__(self):
        self._env_rate_bps: float = 0.0
        self._initial_params: Dict[str, Any] = {}
        self._timeseries: List[Dict[str, Any]] = []
        self._prev_metrics: Optional[OnlineMetrics] = None
        # Default action: all zeros (no constraints)
        self._action = {
            "cwnd_clamp": 0, "pacing_pct": 0, "rto_min": 0,
            "sndbuf": 0, "rcvbuf": 0,
        }
        self._action_idx = _snap_to_action_space(self._action)

    def initialize(self, env: Dict[str, str],
                   initial_params: Dict[str, Any]) -> None:
        self._env_rate_bps = parse_rate_to_bps(env["rate"])
        self._initial_params = initial_params
        self._timeseries = []
        self._prev_metrics = None

    def on_metrics(self, m: OnlineMetrics) -> Optional[OnlineParams]:
        """Always return the same default action."""
        reward = compute_online_reward(m, self._prev_metrics, self._env_rate_bps)
        self._prev_metrics = m

        a = self._action
        pacing_rate = 0  # No pacing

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
            "action_idx": self._action_idx,
            "srtt_us": m.srtt_us,
            "snd_cwnd": m.snd_cwnd,
            "total_retrans": m.total_retrans,
            **a,
        })
        return params

    def get_timeseries(self) -> List[Dict]:
        return self._timeseries

    def save(self, path: str) -> None:
        pass  # Stateless

    def load(self, path: str) -> None:
        pass  # Stateless


class StaticHeuristic:
    """Static baseline: choose action via heuristic at first RTT, then hold.

    Uses heuristic_online_action() on the first metrics sample to pick
    a reasonable action, then keeps it fixed for the entire connection.
    """

    def __init__(self):
        self._env_rate_bps: float = 0.0
        self._initial_params: Dict[str, Any] = {}
        self._timeseries: List[Dict[str, Any]] = []
        self._prev_metrics: Optional[OnlineMetrics] = None
        self._action: Optional[Dict[str, Any]] = None
        self._action_idx: int = 0
        self._initialized: bool = False

    def initialize(self, env: Dict[str, str],
                   initial_params: Dict[str, Any]) -> None:
        self._env_rate_bps = parse_rate_to_bps(env["rate"])
        self._initial_params = initial_params
        self._timeseries = []
        self._prev_metrics = None
        self._action = None
        self._initialized = False

    def on_metrics(self, m: OnlineMetrics) -> Optional[OnlineParams]:
        """On first call, compute heuristic action; then hold it fixed."""
        reward = compute_online_reward(m, self._prev_metrics, self._env_rate_bps)

        if not self._initialized:
            # First RTT: use heuristic to pick action
            self._action = heuristic_online_action(m, self._env_rate_bps)
            self._action_idx = _snap_to_action_space(self._action)
            # Use the snapped action for consistency
            self._action = _ONLINE_ACTIONS[self._action_idx]
            self._initialized = True

        self._prev_metrics = m
        a = self._action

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
            "action_idx": self._action_idx,
            "srtt_us": m.srtt_us,
            "snd_cwnd": m.snd_cwnd,
            "total_retrans": m.total_retrans,
            **a,
        })
        return params

    def get_timeseries(self) -> List[Dict]:
        return self._timeseries

    def save(self, path: str) -> None:
        pass  # Stateless

    def load(self, path: str) -> None:
        pass  # Stateless


class StaticRandom:
    """Static baseline: pick a random action at start, then hold it fixed.

    Randomly selects one of the 960 actions at initialization and keeps
    it for the entire connection. Useful as a lower-bound baseline.
    """

    def __init__(self):
        self._env_rate_bps: float = 0.0
        self._initial_params: Dict[str, Any] = {}
        self._timeseries: List[Dict[str, Any]] = []
        self._prev_metrics: Optional[OnlineMetrics] = None
        self._action: Optional[Dict[str, Any]] = None
        self._action_idx: int = 0

    def initialize(self, env: Dict[str, str],
                   initial_params: Dict[str, Any]) -> None:
        self._env_rate_bps = parse_rate_to_bps(env["rate"])
        self._initial_params = initial_params
        self._timeseries = []
        self._prev_metrics = None
        # Pick random action at initialization
        self._action_idx = random.randrange(len(_ONLINE_ACTIONS))
        self._action = _ONLINE_ACTIONS[self._action_idx]

    def on_metrics(self, m: OnlineMetrics) -> Optional[OnlineParams]:
        """Always return the same random action chosen at init."""
        reward = compute_online_reward(m, self._prev_metrics, self._env_rate_bps)
        self._prev_metrics = m

        a = self._action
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
            "action_idx": self._action_idx,
            "srtt_us": m.srtt_us,
            "snd_cwnd": m.snd_cwnd,
            "total_retrans": m.total_retrans,
            **a,
        })
        return params

    def get_timeseries(self) -> List[Dict]:
        return self._timeseries

    def save(self, path: str) -> None:
        pass  # Stateless

    def load(self, path: str) -> None:
        pass  # Stateless
