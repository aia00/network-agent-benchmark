"""Strategy dispatch, factory, and eBPF lifecycle management."""

from typing import Any, Dict

from helpers import log
from strategies.heuristics import _HEURISTICS, apply_default


# eBPF tuner singleton (initialised lazily via init_bpf())
_bpf_tuner = None  # type: ignore[assignment]


_ONLINE_STRATEGIES = {
    "Online_Bandit", "Online_TD", "Online_LLM_Zero_Shot", "Online_LLM_ICL",
    "Online_Claude_Code", "Online_Sage",
    "Static_Default", "Static_Heuristic", "Static_Random",
}


def is_online_strategy(name: str) -> bool:
    return name in _ONLINE_STRATEGIES


def create_online_agent(name: str):
    if name == "Online_Bandit":
        from strategies.bandit import OnlineBandit
        return OnlineBandit()
    if name == "Online_TD":
        from strategies.td import OnlineTD
        return OnlineTD()
    if name == "Online_LLM_Zero_Shot":
        from strategies.llm_zero_shot import OnlineLLM_Zero_Shot
        return OnlineLLM_Zero_Shot()
    if name == "Online_LLM_ICL":
        from strategies.llm_icl import OnlineLLM_ICL
        return OnlineLLM_ICL()
    if name == "Online_Claude_Code":
        from strategies.claude_code import OnlineClaude_Code
        return OnlineClaude_Code()
    if name == "Online_Sage":
        from strategies.sage import OnlineSage
        return OnlineSage()
    if name == "Static_Default":
        from strategies.static import StaticDefault
        return StaticDefault()
    if name == "Static_Heuristic":
        from strategies.static import StaticHeuristic
        return StaticHeuristic()
    if name == "Static_Random":
        from strategies.static import StaticRandom
        return StaticRandom()
    return None


# ============================================================================
# Dispatch
# ============================================================================

def get_bpf_tuner():
    """Return the global BPF tuner instance (for online control loop)."""
    return _bpf_tuner


def apply_strategy(
    name: str, env: dict, phy_iface: str,
    nic_defaults: dict, client_ns: str,
) -> Dict[str, Any]:
    """Apply the named heuristic strategy. Returns the applied action dict."""
    if name in _HEURISTICS:
        return _HEURISTICS[name](env, phy_iface, nic_defaults, client_ns)
    else:
        log(f"Unknown strategy '{name}', falling back to Default.", "WARN")
        return apply_default(env, phy_iface, nic_defaults, client_ns)


def get_reward(result: Dict[str, Any]) -> float:
    """Extract scalar reward from an iperf result dict."""
    if result.get("error"):
        return 0.0
    return result["throughput_gbps"]


# ============================================================================
# eBPF lifecycle (called by benchmark runner)
# ============================================================================

def init_bpf() -> bool:
    """Load the eBPF sock_ops tuner.  Returns True on success."""
    global _bpf_tuner
    try:
        from ebpf_tuner import BpfTuner
        _bpf_tuner = BpfTuner()
        return _bpf_tuner.setup()
    except Exception as e:
        log(f"eBPF init skipped: {e}", "WARN")
        _bpf_tuner = None
        return False


def cleanup_bpf() -> None:
    """Unload the eBPF sock_ops tuner."""
    global _bpf_tuner
    if _bpf_tuner is not None:
        try:
            _bpf_tuner.cleanup()
        except Exception:
            pass
        _bpf_tuner = None
