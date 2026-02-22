#!/usr/bin/env python3
"""
Entry point for the macvlan network benchmark.

Usage:
    sudo python3 run.py
    sudo python3 run.py --quick
    sudo python3 run.py --envs static
    sudo python3 run.py --envs Ideal_LAN Satellite_Link Home_DSL
    sudo python3 run.py --patterns Bulk_Transfer Short_Burst Small_Transfer
    sudo python3 run.py --strategies all
    sudo python3 run.py --envs traces --patterns all --strategies Default BBR_Always
"""

import argparse
import textwrap

from config import (
    ALL_ENVIRONMENTS, ALL_STRATEGIES, DEFAULT_PHY_IFACE,
    DEFAULT_STRATEGIES, ENVIRONMENTS, TRACE_ENVIRONMENTS,
    TRAFFIC_PATTERNS,
)
from topology import Testbed
from benchmark import BenchmarkRunner


_ENV_NAMES = [e["name"] for e in ALL_ENVIRONMENTS]
_PATTERN_NAMES = [p["name"] for p in TRAFFIC_PATTERNS]


def _resolve_envs(args):
    """Resolve --envs / --quick into a list of environment dicts."""
    if args.quick and args.envs is None:
        # --quick default: 4 static + 2 trace
        static = [e for e in ENVIRONMENTS][:4]
        trace = [e for e in TRACE_ENVIRONMENTS][:2]
        return static + trace

    if args.envs is None or args.envs == ["all"]:
        return list(ALL_ENVIRONMENTS)

    if args.envs == ["static"]:
        return list(ENVIRONMENTS)

    if args.envs == ["traces"]:
        return list(TRACE_ENVIRONMENTS)

    # Specific names
    by_name = {e["name"]: e for e in ALL_ENVIRONMENTS}
    result = []
    bad = []
    for name in args.envs:
        if name in by_name:
            result.append(by_name[name])
        else:
            bad.append(name)
    if bad:
        raise SystemExit(
            f"Unknown environments: {', '.join(bad)}\n"
            f"Use 'all', 'static', 'traces', or names from:\n"
            f"  {', '.join(_ENV_NAMES[:10])}..."
        )
    return result


def _resolve_patterns(args):
    """Resolve --patterns / --quick into a list of traffic pattern dicts."""
    if args.quick and args.patterns is None:
        return TRAFFIC_PATTERNS[:2]

    if args.patterns is None or args.patterns == ["all"]:
        return list(TRAFFIC_PATTERNS)

    by_name = {p["name"]: p for p in TRAFFIC_PATTERNS}
    result = []
    bad = []
    for name in args.patterns:
        if name in by_name:
            result.append(by_name[name])
        else:
            bad.append(name)
    if bad:
        raise SystemExit(
            f"Unknown patterns: {', '.join(bad)}\n"
            f"Choose from: {', '.join(_PATTERN_NAMES)}"
        )
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Macvlan-based network benchmark with strategy comparison.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(f"""\
            Environments: all (default), static, traces, or specific names
            Patterns:     {', '.join(_PATTERN_NAMES)}
            Strategies:   {', '.join(ALL_STRATEGIES)}

            Examples:
              sudo python3 run.py                               # full benchmark
              sudo python3 run.py --quick                       # smoke test
              sudo python3 run.py --envs static                 # static envs only
              sudo python3 run.py --envs traces                 # trace envs only
              sudo python3 run.py --envs Ideal_LAN Home_DSL     # specific envs
              sudo python3 run.py --patterns Bulk_Transfer Small_Transfer
              sudo python3 run.py --strategies all
              sudo python3 run.py --envs static --patterns Bulk_Transfer --strategies all
        """),
    )
    parser.add_argument(
        "--phy-iface", default=DEFAULT_PHY_IFACE,
        help=f"Physical NIC name (auto-detected: {DEFAULT_PHY_IFACE})",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Shorthand: 6 envs x 2 patterns (smoke test). "
             "Overridden by explicit --envs / --patterns.",
    )
    parser.add_argument(
        "--envs", nargs="+", default=None,
        metavar="ENV",
        help="Environments to test: 'all' (default), 'static', 'traces', "
             "or specific names.",
    )
    parser.add_argument(
        "--patterns", nargs="+", default=None,
        metavar="PAT",
        help="Traffic patterns to test: 'all' (default) or specific names.",
    )
    parser.add_argument(
        "--strategies", nargs="+", default=DEFAULT_STRATEGIES,
        metavar="STRAT",
        help=f"Strategies to test (default: {' '.join(DEFAULT_STRATEGIES)}). "
             f"Use 'all' for every strategy.",
    )
    parser.add_argument(
        "--time-scale", type=float, default=1.0,
        metavar="SCALE",
        help="Time scale for trace replay. <1 = slower (e.g. 0.2 = 5x slower), "
             ">1 = faster. Use slower values for Online_LLM with large models. "
             "(default: 1.0)",
    )
    args = parser.parse_args()

    # Resolve strategies
    strategies = ALL_STRATEGIES if "all" in args.strategies else args.strategies
    invalid = [s for s in strategies if s not in ALL_STRATEGIES]
    if invalid:
        parser.error(f"Unknown strategies: {', '.join(invalid)}. "
                     f"Choose from: {', '.join(ALL_STRATEGIES)}")

    envs = _resolve_envs(args)
    patterns = _resolve_patterns(args)

    tb = Testbed(phy_iface=args.phy_iface, time_scale=args.time_scale)
    BenchmarkRunner(
        tb, strategies=strategies, envs=envs, patterns=patterns,
    ).run()


if __name__ == "__main__":
    main()
