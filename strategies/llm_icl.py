"""OnlineLLM_ICL: In-Context Learning LLM agent with historical data lookup."""

import csv
import glob as _glob
import json
import os
import re as _re
import subprocess
import urllib.request
import urllib.error
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from config import (
    ONLINE_CWND_CLAMP_OPTS, ONLINE_PACING_PCT_OPTS, ONLINE_RTO_MIN_OPTS,
    ONLINE_SNDBUF_OPTS, ONLINE_RCVBUF_OPTS,
)
from helpers import log, parse_delay_to_ms, parse_loss_to_pct, parse_rate_to_bps
from strategies._common import (
    OnlineMetrics, OnlineParams, _STATE_BUCKET_ORDER,
    compute_online_reward, heuristic_online_action,
)
from strategies.td import _ONLINE_LLM_ICL_SYSTEM, _PATTERN_METRICS


# ============================================================================
# ICL Historical Data Loader
# ============================================================================

def _load_historical_results(output_dir: str = "output") -> List[Dict[str, Any]]:
    """Load historical benchmark results from all runs in the output directory.

    Returns a list of result dicts with keys: env, traffic, strategy, and all metrics.
    """
    results = []
    output_path = Path(output_dir)

    # Find all results.csv files in run_* directories
    for csv_path in output_path.glob("run_*/results.csv"):
        try:
            with open(csv_path, newline='') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # Skip rows with errors
                    if row.get("error"):
                        continue
                    # Convert numeric fields
                    result = {
                        "env": row["env"],
                        "traffic": row["traffic"],
                        "strategy": row["strategy"],
                        "throughput_gbps": float(row.get("throughput_gbps", 0) or 0),
                        "goodput_gbps": float(row.get("goodput_gbps", 0) or 0),
                        "retransmits": int(row.get("retransmits", 0) or 0),
                        "fct_seconds": float(row.get("fct_seconds", 0) or 0),
                        "ttfb_ms": float(row.get("ttfb_ms", 0) or 0),
                        "avg_rtt_ms": float(row.get("avg_rtt_ms", 0) or 0),
                        "jitter_ms": float(row.get("jitter_ms", 0) or 0),
                        "lost_pct": float(row.get("lost_pct", 0) or 0),
                        "cpu_pct": float(row.get("cpu_pct", 0) or 0),
                        "run_dir": str(csv_path.parent),
                    }
                    results.append(result)
        except Exception as e:
            log(f"Failed to load {csv_path}: {e}", "WARN")
            continue

    return results


def _rank_strategies_for_pattern(
    results: List[Dict[str, Any]],
    env_name: str,
    traffic_name: str,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Rank strategies for a specific (env, traffic) combination.

    Uses pattern-specific metrics defined in _PATTERN_METRICS.
    Returns top_k best-performing strategies with their metrics.
    """
    # Filter results for this env+traffic combination
    filtered = [r for r in results
                if r["env"] == env_name and r["traffic"] == traffic_name]

    if not filtered:
        return []

    # Get metric configuration for this pattern
    metric_config = _PATTERN_METRICS.get(traffic_name, {
        "primary": "throughput_gbps",
        "secondary": "retransmits",
        "primary_order": "desc",
        "secondary_order": "asc",
    })

    primary = metric_config["primary"]
    secondary = metric_config["secondary"]
    primary_desc = metric_config["primary_order"] == "desc"
    secondary_desc = metric_config["secondary_order"] == "desc"

    # Group by strategy and compute average metrics
    strategy_stats: Dict[str, Dict[str, Any]] = {}
    for r in filtered:
        strat = r["strategy"]
        if strat not in strategy_stats:
            strategy_stats[strat] = {
                "strategy": strat,
                "count": 0,
                "primary_sum": 0.0,
                "secondary_sum": 0.0,
                "samples": [],
            }
        strategy_stats[strat]["count"] += 1
        strategy_stats[strat]["primary_sum"] += r.get(primary, 0)
        strategy_stats[strat]["secondary_sum"] += r.get(secondary, 0)
        strategy_stats[strat]["samples"].append(r)

    # Compute averages and sort
    ranked = []
    for strat, stats in strategy_stats.items():
        n = stats["count"]
        avg_primary = stats["primary_sum"] / n if n > 0 else 0
        avg_secondary = stats["secondary_sum"] / n if n > 0 else 0
        ranked.append({
            "strategy": strat,
            "primary_metric": primary,
            "primary_value": avg_primary,
            "secondary_metric": secondary,
            "secondary_value": avg_secondary,
            "sample_count": n,
            "best_sample": max(stats["samples"],
                               key=lambda x: x.get(primary, 0) if primary_desc
                               else -x.get(primary, 0)),
        })

    # Sort by primary metric (desc or asc), then secondary
    ranked.sort(key=lambda x: (
        -x["primary_value"] if primary_desc else x["primary_value"],
        -x["secondary_value"] if secondary_desc else x["secondary_value"],
    ))

    return ranked[:top_k]


def _find_similar_environments(
    results: List[Dict[str, Any]],
    target_env: Dict[str, str],
    traffic_name: str,
    max_similar: int = 3,
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Find environments similar to the target and return their best strategies.

    Similarity is based on delay, loss, and rate brackets.
    """
    target_delay = parse_delay_to_ms(target_env.get("delay", "0ms"))
    target_loss = parse_loss_to_pct(target_env.get("loss", "0%"))
    target_rate = parse_rate_to_bps(target_env.get("rate", "1gbit"))

    # Get unique environments from results
    env_names = set(r["env"] for r in results if r["traffic"] == traffic_name)

    # Score similarity based on brackets
    def similarity_score(env_name: str) -> float:
        name_lower = env_name.lower()

        # Delay bracket scoring
        delay_score = 0
        if target_delay < 10:
            if any(x in name_lower for x in ["lan", "datacenter", "wired"]):
                delay_score = 1.0
            elif any(x in name_lower for x in ["4g", "wifi"]):
                delay_score = 0.5
        elif target_delay < 50:
            if any(x in name_lower for x in ["4g", "wifi", "vpn", "dsl"]):
                delay_score = 1.0
            elif any(x in name_lower for x in ["3g", "satellite"]):
                delay_score = 0.3
        elif target_delay < 200:
            if any(x in name_lower for x in ["3g", "satellite", "transcontinental"]):
                delay_score = 1.0
        else:
            if any(x in name_lower for x in ["satellite", "geosat"]):
                delay_score = 1.0

        # Loss bracket scoring
        loss_score = 0
        if target_loss < 0.5:
            if not any(x in name_lower for x in ["loss", "bad", "congested"]):
                loss_score = 1.0
        elif target_loss < 2:
            if any(x in name_lower for x in ["wifi", "4g", "congested"]):
                loss_score = 1.0
        else:
            if any(x in name_lower for x in ["loss", "3g", "bad"]):
                loss_score = 1.0

        # Rate bracket scoring
        rate_score = 0
        if target_rate >= 1e9:
            if any(x in name_lower for x in ["gbit", "datacenter", "fiber"]):
                rate_score = 1.0
        elif target_rate >= 100e6:
            if any(x in name_lower for x in ["4g", "wifi", "cable"]):
                rate_score = 1.0
        elif target_rate >= 10e6:
            if any(x in name_lower for x in ["dsl", "3g"]):
                rate_score = 1.0
        else:
            if any(x in name_lower for x in ["3g", "rural"]):
                rate_score = 1.0

        return delay_score + loss_score + rate_score

    # Score and rank environments
    scored_envs = [(env, similarity_score(env)) for env in env_names]
    scored_envs.sort(key=lambda x: -x[1])

    # Get top strategies for each similar environment
    similar_results = []
    for env_name, score in scored_envs[:max_similar]:
        if score > 0:
            best_strats = _rank_strategies_for_pattern(results, env_name, traffic_name)
            if best_strats:
                similar_results.append((env_name, best_strats))

    return similar_results


# ============================================================================
# Timeseries-based State-Action Learning for ICL
# ============================================================================

def _discretize_state(srtt_us: float, snd_cwnd: int, loss_rate: float) -> Tuple[str, str, str]:
    """Discretize TCP state into human-readable buckets.

    Returns (rtt_bucket, cwnd_bucket, loss_bucket) for grouping similar states.
    """
    # RTT buckets
    rtt_ms = srtt_us / 1000.0
    if rtt_ms < 10:
        rtt_bucket = "low_rtt(<10ms)"
    elif rtt_ms < 50:
        rtt_bucket = "medium_rtt(10-50ms)"
    elif rtt_ms < 150:
        rtt_bucket = "high_rtt(50-150ms)"
    else:
        rtt_bucket = "very_high_rtt(>150ms)"

    # CWND buckets
    if snd_cwnd < 20:
        cwnd_bucket = "small_cwnd(<20)"
    elif snd_cwnd < 100:
        cwnd_bucket = "medium_cwnd(20-100)"
    elif snd_cwnd < 500:
        cwnd_bucket = "large_cwnd(100-500)"
    else:
        cwnd_bucket = "very_large_cwnd(>500)"

    # Loss buckets
    if loss_rate < 0.01:
        loss_bucket = "no_loss(<1%)"
    elif loss_rate < 0.05:
        loss_bucket = "low_loss(1-5%)"
    elif loss_rate < 0.15:
        loss_bucket = "medium_loss(5-15%)"
    else:
        loss_bucket = "high_loss(>15%)"

    return (rtt_bucket, cwnd_bucket, loss_bucket)


def _load_timeseries_data(
    output_dir: str = "output",
    env_filter: Optional[str] = None,
    traffic_filter: Optional[str] = None,
    min_reward: float = 0.0,
) -> List[Dict[str, Any]]:
    """Load timeseries data from all runs, filtering for high-reward samples.

    Returns list of (state, action, reward) records.
    """
    output_path = Path(output_dir)
    records = []

    # Find all timeseries files
    for ts_path in output_path.glob("run_*/timeseries_*.jsonl"):
        # Parse filename: timeseries_<Strategy>_<Env>_<Traffic>.jsonl
        parts = ts_path.stem.split("_", 2)  # ['timeseries', 'Strategy', 'Env_Traffic']
        if len(parts) < 3:
            continue

        # Extract strategy, env, traffic from filename
        remaining = parts[2]
        for pattern_name in ["Bulk_Transfer", "High_Concurrency", "Short_Burst",
                            "Small_Transfer", "Reverse_Mode", "Bidirectional",
                            "UDP_Streaming_100M"]:
            if remaining.endswith(pattern_name):
                traffic = pattern_name
                env_part = remaining[:-len(pattern_name)-1]
                strategy_prefixes = [
                    "Online_LLM_Zero_Shot", "Online_LLM_ICL",
                    "Online_Claude_Code",
                    "Online_Bandit", "Online_TD", "Online_LLM",
                    "Static_Default", "Static_Heuristic", "Static_Random",
                ]
                env_name = env_part
                for prefix in strategy_prefixes:
                    if env_part.startswith(prefix + "_"):
                        env_name = env_part[len(prefix)+1:]
                        break
                break
        else:
            continue  # Unknown traffic pattern

        # Apply filters
        if env_filter and env_name != env_filter:
            continue
        if traffic_filter and traffic != traffic_filter:
            continue

        # Load and filter records
        try:
            with open(ts_path) as f:
                for line in f:
                    d = json.loads(line)
                    reward = d.get("reward", 0)

                    if reward < min_reward:
                        continue

                    if d.get("srtt_us", 0) < 100:
                        continue

                    total_retrans = d.get("total_retrans", 0)
                    loss_rate = min(total_retrans / 100.0, 1.0) if total_retrans > 0 else 0

                    records.append({
                        "env": env_name,
                        "traffic": traffic,
                        "srtt_us": d.get("srtt_us", 0),
                        "snd_cwnd": d.get("snd_cwnd", 0),
                        "total_retrans": total_retrans,
                        "loss_rate": loss_rate,
                        "reward": reward,
                        "action": {
                            "cwnd_clamp": d.get("cwnd_clamp", 0),
                            "pacing_pct": d.get("pacing_pct", 0),
                            "rto_min": d.get("rto_min", 0),
                            "sndbuf": d.get("sndbuf", 0),
                            "rcvbuf": d.get("rcvbuf", 0),
                        },
                    })
        except Exception:
            continue

    return records


def _aggregate_state_action_rewards(
    records: List[Dict[str, Any]],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Aggregate records by discretized state, find best actions for each state."""
    state_actions: Dict[Tuple, Dict[Tuple, List[float]]] = defaultdict(lambda: defaultdict(list))

    for r in records:
        state = _discretize_state(r["srtt_us"], r["snd_cwnd"], r["loss_rate"])
        action = (r["action"]["cwnd_clamp"], r["action"]["pacing_pct"], r["action"]["rto_min"])
        state_actions[state][action].append(r["reward"])

    results = []
    for state, actions in state_actions.items():
        if not actions:
            continue

        best_action = None
        best_avg_reward = float("-inf")
        best_count = 0

        for action, rewards in actions.items():
            avg_reward = sum(rewards) / len(rewards)
            if avg_reward > best_avg_reward and len(rewards) >= 3:
                best_avg_reward = avg_reward
                best_action = action
                best_count = len(rewards)

        if best_action is not None:
            results.append({
                "state": {
                    "rtt": state[0],
                    "cwnd": state[1],
                    "loss": state[2],
                },
                "best_action": {
                    "cwnd_clamp": best_action[0],
                    "pacing_pct": best_action[1],
                    "rto_min": best_action[2],
                },
                "avg_reward": best_avg_reward,
                "sample_count": best_count,
            })

    results.sort(key=lambda x: -x["avg_reward"])
    return results[:top_k]


def _build_state_action_examples(
    output_dir: str = "output",
    env_name: Optional[str] = None,
    traffic_name: Optional[str] = None,
    top_k: int = 5,
) -> str:
    """Build state-action examples text for ICL prompt."""
    records = _load_timeseries_data(
        output_dir=output_dir,
        env_filter=env_name,
        traffic_filter=traffic_name,
        min_reward=0.1,
    )

    if not records:
        records = _load_timeseries_data(
            output_dir=output_dir,
            traffic_filter=traffic_name,
            min_reward=0.1,
        )

    if not records:
        return ""

    state_actions = _aggregate_state_action_rewards(records, top_k=top_k)

    if not state_actions:
        return ""

    lines = ["=== State-Action Examples from Historical Data ==="]
    lines.append("(What actions worked well in different network conditions)")
    lines.append("")

    for i, sa in enumerate(state_actions, 1):
        state = sa["state"]
        action = sa["best_action"]
        lines.append(f"Example {i}: {state['rtt']}, {state['cwnd']}, {state['loss']}")
        lines.append(f"  Best action: cwnd_clamp={action['cwnd_clamp']}, "
                    f"pacing_pct={action['pacing_pct']}, rto_min={action['rto_min']}")
        lines.append(f"  Avg reward: {sa['avg_reward']:.3f} ({sa['sample_count']} samples)")
        lines.append("")

    return "\n".join(lines)


# ============================================================================
# k-NN State-Action Lookup for ICL v2
# ============================================================================

def _state_distance(s1: Tuple[str, str, str], s2: Tuple[str, str, str]) -> float:
    """Manhattan distance between two discretized states."""
    d = 0
    for a, b in zip(s1, s2):
        d += abs(_STATE_BUCKET_ORDER.get(a, 0) - _STATE_BUCKET_ORDER.get(b, 0))
    return d


def _build_state_action_table(
    output_dir: str = "output",
    traffic_filter: Optional[str] = None,
    min_reward: float = 0.0,
) -> Dict[Tuple[str, str, str], List[Dict[str, Any]]]:
    """Pre-build lookup table: discretized_state -> sorted list of {action, avg_reward, count}."""
    records = _load_timeseries_data(
        output_dir=output_dir,
        traffic_filter=traffic_filter,
        min_reward=min_reward,
    )

    state_actions: Dict[Tuple, Dict[Tuple, List[float]]] = defaultdict(
        lambda: defaultdict(list))

    for r in records:
        state = _discretize_state(r["srtt_us"], r["snd_cwnd"], r["loss_rate"])
        action_key = (
            r["action"]["cwnd_clamp"], r["action"]["pacing_pct"],
            r["action"]["rto_min"], r["action"]["sndbuf"], r["action"]["rcvbuf"],
        )
        state_actions[state][action_key].append(r["reward"])

    table: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for state, actions in state_actions.items():
        action_list = []
        for action_key, rewards in actions.items():
            if len(rewards) >= 2:
                action_list.append({
                    "action": {
                        "cwnd_clamp": action_key[0],
                        "pacing_pct": action_key[1],
                        "rto_min": action_key[2],
                        "sndbuf": action_key[3],
                        "rcvbuf": action_key[4],
                    },
                    "avg_reward": sum(rewards) / len(rewards),
                    "count": len(rewards),
                })
        action_list.sort(key=lambda x: -x["avg_reward"])
        if action_list:
            table[state] = action_list

    return table


def _query_knn_examples(
    table: Dict[Tuple[str, str, str], List[Dict[str, Any]]],
    current_state: Tuple[str, str, str],
    k: int = 5,
) -> str:
    """Find k-nearest state-action examples from pre-built table."""
    if not table:
        return ""

    scored = []
    for state, actions in table.items():
        dist = _state_distance(current_state, state)
        best = actions[0]
        scored.append((dist, state, best))

    scored.sort(key=lambda x: (x[0], -x[2]["avg_reward"]))

    lines = []
    for dist, state, best in scored[:k]:
        a = best["action"]
        tag = "EXACT" if dist == 0 else f"similar(d={dist:.0f})"
        lines.append(
            f"  [{tag}] {state[0]}, {state[1]}, {state[2]}\n"
            f"    -> cwnd_clamp={a['cwnd_clamp']}, pacing_pct={a['pacing_pct']}, "
            f"rto_min={a['rto_min']}, sndbuf={a['sndbuf']}, rcvbuf={a['rcvbuf']}\n"
            f"    reward={best['avg_reward']:.3f} ({best['count']} samples)"
        )

    return "\n".join(lines)


class OnlineLLM_ICL:
    """In-Context Learning LLM agent for online TCP tuning (v2).

    Improvements over v1:
    1. Cold-start: calls LLM on the very first RTT sample (no heuristic warmup)
    2. Dynamic k-NN: selects historical examples matching CURRENT network state
    3. Adaptive batch: adjusts LLM call frequency based on reward variance
    4. Reward feedback: tells LLM whether its previous action was good/bad
    5. Focused prompt: only state->action->reward triples, no strategy names

    Configuration via environment variables:
        LLM_BACKEND      - "claude" (default) or "ollama"
        CLAUDE_MODEL     - Claude model (default: claude-sonnet-4-5-20250929)
        OLLAMA_URL       - Ollama API endpoint (default: http://localhost:11434)
        OLLAMA_MODEL     - Ollama model name (default: qwen2.5:32b)
        LLM_TIMEOUT      - Request timeout in seconds (default: 120)
        ONLINE_LLM_BATCH - Base RTT samples per LLM call (default: 30)
        ICL_OUTPUT_DIR   - Directory containing historical runs (default: output)
    """

    def __init__(self):
        # Backend selection: "claude" or "ollama"
        self.backend = os.environ.get("LLM_BACKEND", "claude").lower()

        # Claude Code settings
        self.claude_model = os.environ.get(
            "CLAUDE_MODEL", "claude-sonnet-4-5-20250929")

        # Ollama settings
        self.ollama_url = os.environ.get(
            "OLLAMA_URL", "http://localhost:11434"
        ).rstrip("/")
        self.ollama_model = os.environ.get("OLLAMA_MODEL", "qwen2.5:32b")

        self.timeout = int(os.environ.get("LLM_TIMEOUT", "120"))
        self.batch_size = int(os.environ.get("ONLINE_LLM_BATCH", "30"))
        self.output_dir = os.environ.get("ICL_OUTPUT_DIR", "output")

        self._prev_metrics: Optional[OnlineMetrics] = None
        self._env: Optional[Dict[str, str]] = None
        self._traffic: Optional[str] = None
        self._env_rate_bps: float = 0.0
        self._initial_params: Dict[str, Any] = {}
        self._timeseries: List[Dict[str, Any]] = []

        # Batch accumulation
        self._batch: List[OnlineMetrics] = []
        self._batch_rewards: List[float] = []
        self._sample_count: int = 0

        # Current action (reused between LLM calls)
        self._current_action: Optional[Dict[str, Any]] = None
        self._llm_call_count: int = 0

        # Reward tracking for adaptive batch & feedback
        self._prev_batch_avg_reward: Optional[float] = None
        self._reward_history: List[float] = []

        # Pre-built state-action lookup table (populated at initialize)
        self._state_action_table: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}

        # Static env context (built once per test)
        self._env_context: str = ""

        # Check backend availability
        self._available = self._check_backend()
        if not self._available:
            log(f"LLM backend '{self.backend}' not available — "
                "Online_LLM_ICL will use heuristic fallback", "WARN")
        else:
            log(f"  ICL using LLM backend: {self.backend} "
                f"(model: {self.claude_model if self.backend == 'claude' else self.ollama_model})")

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

    def set_traffic_pattern(self, traffic: str) -> None:
        """Set the current traffic pattern (called before initialize)."""
        self._traffic = traffic

    def initialize(self, env: Dict[str, str],
                   initial_params: Dict[str, Any]) -> None:
        self._prev_metrics = None
        self._env = env
        self._env_rate_bps = parse_rate_to_bps(env.get("rate", "1gbit"))
        self._initial_params = initial_params
        self._timeseries = []
        self._batch = []
        self._batch_rewards = []
        self._current_action = None
        self._sample_count = 0
        self._llm_call_count = 0
        self._prev_batch_avg_reward = None
        self._reward_history = []

        # Build static env context (traffic + env characteristics)
        metric_config = _PATTERN_METRICS.get(self._traffic or "", {
            "primary": "throughput_gbps", "primary_order": "desc",
            "secondary": "retransmits", "secondary_order": "asc",
        })
        p_dir = "higher" if metric_config["primary_order"] == "desc" else "lower"
        s_dir = "higher" if metric_config["secondary_order"] == "desc" else "lower"
        self._env_context = (
            f"Traffic: {self._traffic} "
            f"(optimize: {metric_config['primary']} {p_dir}, "
            f"{metric_config['secondary']} {s_dir})\n"
            f"Environment: rate={env.get('rate', '?')}, "
            f"delay={env.get('delay', '?')}, "
            f"loss={env.get('loss', '?')}, "
            f"jitter={env.get('jitter', '?')}"
        )

        # Pre-build state-action table from ALL historical timeseries
        if self._traffic:
            self._state_action_table = _build_state_action_table(
                output_dir=self.output_dir,
                traffic_filter=self._traffic,
                min_reward=0.0,
            )
            n_states = len(self._state_action_table)
            n_actions = sum(len(v) for v in self._state_action_table.values())
            if n_states:
                log(f"  ICL: Built state-action table: "
                    f"{n_states} states, {n_actions} action entries")
            else:
                log("  ICL: No historical timeseries data, cold-start only", "WARN")

    def _effective_batch_size(self) -> int:
        """Adaptive batch size based on reward variance."""
        if len(self._reward_history) < 5:
            return self.batch_size
        recent = self._reward_history[-20:]
        mean = sum(recent) / len(recent)
        variance = sum((r - mean) ** 2 for r in recent) / len(recent)
        if variance > 0.5:
            return max(5, self.batch_size // 3)
        elif variance > 0.1:
            return max(10, self.batch_size // 2)
        return self.batch_size

    def _build_prompt(self, m: OnlineMetrics) -> str:
        """Build focused prompt with dynamic k-NN examples and reward feedback."""
        parts = [self._env_context, ""]

        # Current network state (discretized for k-NN matching)
        loss_rate = min(m.total_retrans / 100.0, 1.0) if m.total_retrans > 0 else 0
        current_state = _discretize_state(m.srtt_us, m.snd_cwnd, loss_rate)
        parts.append(
            f"Current state: {current_state[0]}, "
            f"{current_state[1]}, {current_state[2]}")

        # Batch summary (compact)
        if self._batch:
            n = len(self._batch)
            avg_rtt = sum(x.srtt_us for x in self._batch) / n
            avg_cwnd = sum(x.snd_cwnd for x in self._batch) / n
            retrans = (self._batch[-1].total_retrans - self._batch[0].total_retrans
                       if n >= 2 else 0)
            avg_rew = (sum(self._batch_rewards) / len(self._batch_rewards)
                       if self._batch_rewards else 0)
            if n >= 2:
                dt_ns = self._batch[-1].timestamp_ns - self._batch[0].timestamp_ns
                d_bytes = self._batch[-1].bytes_acked - self._batch[0].bytes_acked
                tput = (d_bytes * 8) / (dt_ns / 1e9) / 1e6 if dt_ns > 0 else 0
            else:
                tput = 0
            link_mbps = self._env_rate_bps / 1e6
            util = (tput / link_mbps * 100) if link_mbps > 0 else 0
            parts.append(
                f"Batch ({n} samples): rtt={avg_rtt / 1000:.1f}ms, cwnd={avg_cwnd:.0f}, "
                f"throughput={tput:.1f}/{link_mbps:.0f}Mbps ({util:.0f}%), "
                f"retrans={retrans}, reward={avg_rew:.3f}")
        parts.append("")

        # Dynamic k-NN examples matching current state
        examples = _query_knn_examples(
            self._state_action_table, current_state, k=5)
        if examples:
            parts.append("Historical examples for similar states:")
            parts.append(examples)
        else:
            parts.append("No historical examples — choose based on network state.")
        parts.append("")

        # Reward feedback on previous action
        if self._current_action and self._prev_batch_avg_reward is not None:
            r = self._prev_batch_avg_reward
            if r > 0.5:
                verdict = "GOOD — keep similar parameters"
            elif r > 0.0:
                verdict = "MODERATE — room for improvement"
            else:
                verdict = "POOR — try different parameters"
            parts.append(
                f"Previous action: {self._current_action} "
                f"-> reward={r:.3f} ({verdict})")
        elif self._llm_call_count == 0:
            parts.append("First decision — no previous action feedback.")
        parts.append("")

        parts.append("Choose optimal TCP parameters:")
        return "\n".join(parts)

    def _call_llm(self, prompt: str) -> Optional[str]:
        """Dispatch LLM call to the selected backend."""
        if not self._available:
            return None
        if self.backend == "claude":
            return self._call_claude(prompt)
        return self._call_ollama(prompt)

    def _call_claude(self, prompt: str) -> Optional[str]:
        """Call Claude Code CLI in print mode."""
        full_prompt = _ONLINE_LLM_ICL_SYSTEM.strip() + "\n\n" + prompt
        try:
            result = subprocess.run(
                ["claude", "-p", full_prompt,
                 "--output-format", "text",
                 "--model", self.claude_model,
                 "--max-turns", "1",
                 "--no-session-persistence"],
                capture_output=True, text=True,
                timeout=self.timeout,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
            log(f"Claude Code rc={result.returncode}: "
                f"{result.stderr[:200]}", "WARN")
            return None
        except subprocess.TimeoutExpired:
            log(f"Claude Code timed out after {self.timeout}s", "WARN")
            return None
        except Exception as e:
            log(f"Claude Code call failed: {e}", "WARN")
            return None

    def _call_ollama(self, prompt: str) -> Optional[str]:
        """Call Ollama API with ICL system prompt."""
        body = json.dumps({
            "model": self.ollama_model,
            "prompt": prompt,
            "system": _ONLINE_LLM_ICL_SYSTEM,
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
            match = _re.search(r'\{[^{}]+\}', text)
            if not match:
                return None
            obj = json.loads(match.group(0))

            action = {}
            for key, allowed in [
                ("cwnd_clamp", ONLINE_CWND_CLAMP_OPTS),
                ("pacing_pct", ONLINE_PACING_PCT_OPTS),
                ("rto_min", ONLINE_RTO_MIN_OPTS),
                ("sndbuf", ONLINE_SNDBUF_OPTS),
                ("rcvbuf", ONLINE_RCVBUF_OPTS),
            ]:
                val = obj.get(key, 0)
                action[key] = min(allowed, key=lambda x: abs(x - val))

            return action
        except (json.JSONDecodeError, KeyError, TypeError, ValueError):
            return None

    def _snap_heuristic(self, m: OnlineMetrics) -> Dict[str, Any]:
        """Snap heuristic action to the discrete online action space."""
        h = heuristic_online_action(m, self._env_rate_bps)
        return {
            "cwnd_clamp": min(ONLINE_CWND_CLAMP_OPTS,
                              key=lambda x: abs(x - h.get("cwnd_clamp", 0))),
            "pacing_pct": min(ONLINE_PACING_PCT_OPTS,
                              key=lambda x: abs(x - h.get("pacing_pct", 0))),
            "rto_min": min(ONLINE_RTO_MIN_OPTS,
                           key=lambda x: abs(x - h.get("rto_min", 0))),
            "sndbuf": min(ONLINE_SNDBUF_OPTS,
                          key=lambda x: abs(x - h.get("sndbuf", 0))),
            "rcvbuf": min(ONLINE_RCVBUF_OPTS,
                          key=lambda x: abs(x - h.get("rcvbuf", 0))),
        }

    def on_metrics(self, m: OnlineMetrics) -> Optional[OnlineParams]:
        """Process per-RTT metrics with cold-start and adaptive batching."""
        reward = compute_online_reward(m, self._prev_metrics, self._env_rate_bps)
        self._batch.append(m)
        self._batch_rewards.append(reward)
        self._reward_history.append(reward)
        self._sample_count += 1
        self._prev_metrics = m

        # Determine if we should call LLM
        should_call = False
        if self._llm_call_count == 0 and self._sample_count >= 1:
            should_call = True
        elif self._sample_count >= self._effective_batch_size():
            should_call = True

        if should_call:
            prompt = self._build_prompt(m)
            resp = self._call_llm(prompt)

            if resp:
                action = self._parse_llm_action(resp)
                if action:
                    log(f"  ICL-LLM #{self._llm_call_count + 1} chose: {action}")
                    self._current_action = action
                else:
                    log("  ICL-LLM response unparseable, heuristic fallback", "WARN")
                    self._current_action = self._snap_heuristic(m)
            else:
                log("  ICL-LLM unavailable, heuristic fallback", "WARN")
                self._current_action = self._snap_heuristic(m)

            self._prev_batch_avg_reward = (
                sum(self._batch_rewards) / len(self._batch_rewards)
                if self._batch_rewards else 0
            )
            self._llm_call_count += 1

            self._batch = []
            self._batch_rewards = []
            self._sample_count = 0

        if self._current_action is None:
            self._current_action = self._snap_heuristic(m)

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
            "llm_batch_trigger": self._sample_count == 0,
            "llm_call_count": self._llm_call_count,
        })

        return params

    def get_timeseries(self) -> List[Dict]:
        return self._timeseries

    def save(self, path: str) -> None:
        log(f"  Online LLM ICL agent (stateless, no save needed)")

    def load(self, path: str) -> None:
        log(f"  Online LLM ICL agent (stateless, no load needed)")
