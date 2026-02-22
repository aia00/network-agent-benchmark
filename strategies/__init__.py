"""Strategy package — re-exports all public symbols for backward compatibility."""

from strategies._common import (
    OnlineMetrics, OnlineParams,
    _ONLINE_ACTIONS, _STATE_BUCKET_ORDER,
    featurize_online, compute_online_reward,
    get_initial_online_params, heuristic_online_action,
    _snap_to_action_space,
)
from strategies.heuristics import (
    _apply_fixed_baseline, _apply_ebpf_tuning,
    _HEURISTICS,
    apply_default, apply_bbr_always, apply_aggressive,
    apply_conservative, apply_latency_optimized, apply_smart_heuristic,
)
from strategies.bandit import OnlineBandit
from strategies.td import OnlineTD
from strategies.llm_zero_shot import OnlineLLM_Zero_Shot
from strategies.llm_icl import OnlineLLM_ICL
from strategies.claude_code import OnlineClaude_Code
from strategies.sage import OnlineSage
from strategies.static import StaticDefault, StaticHeuristic, StaticRandom
from strategies.dispatch import (
    is_online_strategy, create_online_agent,
    apply_strategy, get_reward,
    init_bpf, cleanup_bpf, get_bpf_tuner,
)
