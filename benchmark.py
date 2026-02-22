"""
BenchmarkRunner: test-matrix loop, iperf3 execution, result collection,
summary table, CSV export, and online closed-loop control.
"""

import csv
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from typing import Any, Dict, List, Optional

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

from config import (
    ALL_ENVIRONMENTS, CLIENT_NS, IPERF_PORT,
    SERVER_IP, SETTLE_TIME, TRAFFIC_PATTERNS,
)
from helpers import log, parse_rate_to_bps, run_cmd
from topology import Testbed
from strategies import (
    OnlineMetrics, OnlineParams,
    _apply_ebpf_tuning,
    apply_strategy, cleanup_bpf, create_online_agent,
    get_bpf_tuner, get_initial_online_params, get_reward,
    init_bpf, is_online_strategy,
)


class BenchmarkRunner:
    """Drives the Environment x Traffic x Strategy test matrix."""

    def __init__(
        self, testbed: Testbed,
        strategies: List[str],
        envs: Optional[List[Dict[str, Any]]] = None,
        patterns: Optional[List[Dict[str, Any]]] = None,
    ):
        self.tb = testbed
        self.strategies = strategies
        self.envs = envs if envs is not None else list(ALL_ENVIRONMENTS)
        self.patterns = patterns if patterns is not None else list(TRAFFIC_PATTERNS)
        self.results: List[Dict[str, Any]] = []
        # One online agent instance per online strategy
        self.online_agents: Dict[str, Any] = {}
        for s in strategies:
            if is_online_strategy(s):
                self.online_agents[s] = create_online_agent(s)

    # -- public entry point ------------------------------------------------

    def run(self) -> None:
        self.tb.preflight()
        self.tb.save_nic_defaults()
        init_bpf()
        try:
            self.tb.setup()
            self.tb.start_iperf_server()
            time.sleep(1)
            if not self.tb.preflight_iperf():
                log("Pre-flight iperf3 check failed. "
                    "Aborting benchmark — check diagnostics above.", "ERROR")
                return
            self._run_matrix()
        except KeyboardInterrupt:
            log("Interrupted -- cleaning up...", "WARN")
        except SystemExit:
            log("Terminated -- cleaning up...", "WARN")
        except Exception as e:
            log(f"Fatal: {e}", "ERROR")
            traceback.print_exc(file=sys.stderr)
        finally:
            log("Cleanup (guaranteed)...")
            for fn in (self.tb.stop_iperf_server,
                       self.tb.restore_nic_defaults,
                       self.tb.teardown,
                       cleanup_bpf):
                try:
                    fn()
                except Exception:
                    pass
            log("Cleanup complete.")
        if self.results:
            self._print_summary()
            self._make_run_dir()
            self._export_online_timeseries()
            self._export_actions()
            self._export_csv()
            self._export_html()

    # -- iperf3 test -------------------------------------------------------

    def _run_iperf(self, traffic: dict, env: dict, strategy: str) -> dict:
        cmd = [
            "iperf3", "-c", SERVER_IP, "-p", str(IPERF_PORT), "-J",
        ] + traffic["iperf_args"]
        timeout = max(traffic["duration"] * 3, 30) + 10

        # Ensure server is alive before each test
        self.tb.ensure_iperf_server()

        try:
            r = run_cmd(cmd, ns=CLIENT_NS, capture=True,
                        check=False, timeout=timeout)
        except subprocess.TimeoutExpired:
            # Kill orphaned iperf3 client that survives the timeout kill
            self.tb.kill_stale_clients()
            time.sleep(1)
            return self._err(env, traffic, strategy, "TIMEOUT")

        if not r.stdout.strip():
            return self._err(env, traffic, strategy, "NO_OUTPUT")
        try:
            data = json.loads(r.stdout)
        except json.JSONDecodeError:
            return self._err(env, traffic, strategy, "JSON_ERROR")
        if "error" in data:
            # Clean up after iperf3-level errors (e.g. server busy)
            self.tb.kill_stale_clients()
            return self._err(env, traffic, strategy, data["error"][:60])

        end = data.get("end", {})
        res = {
            "env": env["name"], "traffic": traffic["name"],
            "strategy": strategy, "throughput_gbps": 0.0,
            "retransmits": 0, "jitter_ms": 0.0,
            "lost_pct": 0.0, "cpu_pct": 0.0, "error": None,
            # New metrics
            "fct_seconds": 0.0,      # Flow Completion Time
            "ttfb_ms": 0.0,          # Time to First Byte
            "goodput_gbps": 0.0,     # Effective throughput (excl. retrans)
            "bytes_transferred": 0,   # Total bytes moved
            "avg_rtt_ms": 0.0,       # Average RTT during transfer
        }
        if traffic["protocol"] == "tcp":
            sent = end.get("sum_sent", {})
            res["throughput_gbps"] = sent.get("bits_per_second", 0) / 1e9
            res["retransmits"] = sent.get("retransmits", 0)

            # FCT: total transfer duration
            res["fct_seconds"] = sent.get("seconds", 0)

            # Bytes transferred
            res["bytes_transferred"] = sent.get("bytes", 0)

            # Goodput: effective throughput excluding retransmissions
            # goodput = bytes / time (already excludes retransmitted bytes in iperf3)
            if res["fct_seconds"] > 0:
                res["goodput_gbps"] = (res["bytes_transferred"] * 8) / res["fct_seconds"] / 1e9

            # TTFB: time to first byte (first interval start + duration)
            intervals = data.get("intervals", [])
            if intervals:
                first = intervals[0].get("sum", {})
                # First interval's end time approximates TTFB
                res["ttfb_ms"] = first.get("end", 0) * 1000

            # Average RTT: from streams (iperf3 3.9+ with --get-server-output)
            streams = end.get("streams", [])
            if streams:
                rtts = []
                for stream in streams:
                    sender = stream.get("sender", {})
                    if "mean_rtt" in sender:
                        rtts.append(sender["mean_rtt"])
                if rtts:
                    res["avg_rtt_ms"] = sum(rtts) / len(rtts) / 1000  # μs -> ms

            # --bidir: add server→client throughput for total aggregate
            if traffic.get("bidir"):
                rcv = end.get("sum_received", {})
                res["throughput_gbps"] += rcv.get("bits_per_second", 0) / 1e9
                res["bytes_transferred"] += rcv.get("bytes", 0)
                # Recalculate goodput for bidir
                total_seconds = max(sent.get("seconds", 0), rcv.get("seconds", 0))
                if total_seconds > 0:
                    res["goodput_gbps"] = (res["bytes_transferred"] * 8) / total_seconds / 1e9
        else:
            s = end.get("sum", {})
            res["throughput_gbps"] = s.get("bits_per_second", 0) / 1e9
            res["jitter_ms"] = s.get("jitter_ms", 0)
            res["lost_pct"] = s.get("lost_percent", 0)
            res["fct_seconds"] = s.get("seconds", 0)
            res["bytes_transferred"] = s.get("bytes", 0)
            if res["fct_seconds"] > 0:
                res["goodput_gbps"] = (res["bytes_transferred"] * 8) / res["fct_seconds"] / 1e9
        res["cpu_pct"] = end.get("cpu_utilization_percent", {}).get("host_total", 0)
        return res

    @staticmethod
    def _err(env, traffic, strategy, error):
        return {
            "env": env["name"], "traffic": traffic["name"],
            "strategy": strategy, "throughput_gbps": 0.0,
            "retransmits": 0, "jitter_ms": 0.0,
            "lost_pct": 0.0, "cpu_pct": 0.0, "error": error,
            # New metrics (default to 0 on error)
            "fct_seconds": 0.0,
            "ttfb_ms": 0.0,
            "goodput_gbps": 0.0,
            "bytes_transferred": 0,
            "avg_rtt_ms": 0.0,
        }

    # -- online closed-loop control ----------------------------------------

    @staticmethod
    def _online_control_loop(
        reader_proc: subprocess.Popen,
        agent,
        bpf_tuner,
        initial_params: Dict[str, Any],
        stop_event: threading.Event,
    ) -> None:
        """Read metrics from ringbuf reader stdout, feed agent, update BPF map.

        Runs in a background thread.  Exits when stop_event is set or the
        reader process ends.
        """
        import struct as _struct
        cc_val = bpf_tuner.CC_MAP.get(initial_params.get("cc", ""), 0)
        initcwnd = initial_params.get("initcwnd", 10)

        for line in reader_proc.stdout:
            if stop_event.is_set():
                break
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
                m = OnlineMetrics.from_json(d)
            except (json.JSONDecodeError, Exception):
                continue

            new_params = agent.on_metrics(m)
            if new_params is None:
                continue

            # Write updated tune_map: pack full 9-field struct
            # (initcwnd and cc stay unchanged from initial)
            val = _struct.pack(
                "<IIIIIIIII",
                initcwnd,
                new_params.cwnd_clamp,
                new_params.rto_min_us,
                new_params.delack_max_us,
                new_params.tcp_nodelay,
                cc_val,
                new_params.sndbuf,
                new_params.rcvbuf,
                new_params.pacing_rate,
            )
            hex_parts = [f"{b:02x}" for b in val]
            subprocess.run(
                ["bpftool", "map", "update", "pinned",
                 "/sys/fs/bpf/bench/tune_map",
                 "key", "hex", "00", "00", "00", "00",
                 "value", "hex"] + hex_parts,
                check=False, capture_output=True,
            )

    def _run_iperf_online(
        self, traffic: dict, env: dict, strategy: str, agent,
    ) -> dict:
        """Run iperf3 with online closed-loop control.

        1. Apply initial params (heuristic-derived).
        2. Start ringbuf reader.
        3. Start control loop thread.
        4. Launch iperf3 (blocking).
        5. Stop control loop + reader.
        6. Return result + attach timeseries.
        """
        bpf_tuner = get_bpf_tuner()
        if bpf_tuner is None or not bpf_tuner.available:
            return self._err(env, traffic, strategy, "BPF_NOT_AVAILABLE")

        # 1. Initial params
        init_p = get_initial_online_params(env)
        # For ICL agents, set the traffic pattern before initialization
        if hasattr(agent, 'set_traffic_pattern'):
            agent.set_traffic_pattern(traffic["name"])
        agent.initialize(env, init_p)
        _apply_ebpf_tuning(
            self.tb.phy_iface, CLIENT_NS,
            cc=init_p["cc"], sndbuf=init_p["sndbuf"], rcvbuf=init_p["rcvbuf"],
            initcwnd=init_p["initcwnd"], cwnd_clamp=init_p["cwnd_clamp"],
            rto_min=init_p["rto_min"], delack_max=init_p["delack_max"],
            tcp_nodelay=init_p["tcp_nodelay"],
            pacing_pct=init_p["pacing_pct"],
            env_rate_bps=init_p["env_rate_bps"],
        )

        # 2. Start reader
        reader = bpf_tuner.start_reader()
        if reader is None:
            log(f"  {strategy}: ringbuf reader unavailable, "
                "falling back to static", "WARN")
            return self._run_iperf(traffic, env, strategy)

        # 3. Start control loop
        stop_event = threading.Event()
        loop_thread = threading.Thread(
            target=self._online_control_loop,
            args=(reader, agent, bpf_tuner, init_p, stop_event),
            daemon=True,
        )
        loop_thread.start()

        # 4. Run iperf3
        result = self._run_iperf(traffic, env, strategy)

        # 5. Stop control loop + reader
        stop_event.set()
        if reader.poll() is None:
            reader.terminate()
            try:
                reader.wait(timeout=5)
            except subprocess.TimeoutExpired:
                reader.kill()
                reader.wait()
        loop_thread.join(timeout=5)

        # Attach timeseries metadata
        result["_online_timeseries"] = agent.get_timeseries()
        return result

    # -- matrix loop -------------------------------------------------------

    def _run_matrix(self) -> None:
        envs = self.envs
        pats = self.patterns
        total = len(envs) * len(pats) * len(self.strategies)
        log(f"Matrix: {len(envs)} envs x {len(pats)} patterns x "
            f"{len(self.strategies)} strategies = {total} tests")

        hdr = (f"{'#':>4}  {'Environment':<25} {'Traffic':<18} {'Strategy':<18} "
               f"{'Tput':>9} {'Goodput':>9} {'FCT':>7} {'TTFB':>6} "
               f"{'RTT':>6} {'Retr':>6} {'Status':<8}")
        print(f"\n{hdr}\n{'=' * len(hdr)}")

        n = 0
        for env in envs:
            self.tb.apply_environment(env)
            for pat in pats:
                for strat in self.strategies:
                    n += 1
                    if strat in self.online_agents:
                        # Online strategy: closed-loop control
                        time.sleep(SETTLE_TIME)
                        result = self._run_iperf_online(
                            pat, env, strat, self.online_agents[strat])
                        # Online strategies track actions in timeseries
                        result["_initial_action"] = None
                    else:
                        # Static heuristic strategy
                        action = apply_strategy(
                            strat, env, self.tb.phy_iface,
                            self.tb.nic_defaults, CLIENT_NS,
                        )
                        time.sleep(SETTLE_TIME)
                        result = self._run_iperf(pat, env, strat)
                        result["_initial_action"] = action

                    self.results.append(result)
                    st = result.get("error") or "OK"
                    print(
                        f"{n:>4}  {result['env']:<25} {result['traffic']:<18} "
                        f"{result['strategy']:<18} "
                        f"{result['throughput_gbps']:>7.3f}G "
                        f"{result['goodput_gbps']:>7.3f}G "
                        f"{result['fct_seconds']:>6.2f}s "
                        f"{result['ttfb_ms']:>5.0f}ms "
                        f"{result['avg_rtt_ms']:>5.1f}ms "
                        f"{result['retransmits']:>6} "
                        f"{st:<8}", flush=True,
                    )
                    time.sleep(0.5)
            self.tb.clear_environment()
        print(f"{'=' * len(hdr)}\nCompleted {n}/{total} tests.")

    # -- summary / export --------------------------------------------------

    def _print_summary(self) -> None:
        strats = self.strategies
        pats_seen = list(dict.fromkeys(r["traffic"] for r in self.results))
        envs_seen = list(dict.fromkeys(r["env"] for r in self.results))
        w = 30 + 16 * len(strats)

        for pat in pats_seen:
            print(f"\n{'=' * w}")
            print(f"STRATEGY COMPARISON  ({pat})")
            print(f"{'=' * w}")
            header = f"{'Environment':<28}"
            for s in strats:
                header += f" {s:>14}"
            print(header)
            print("-" * w)

            for env_name in envs_seen:
                row = f"{env_name:<28}"
                for s in strats:
                    matches = [
                        r for r in self.results
                        if r["env"] == env_name
                        and r["traffic"] == pat
                        and r["strategy"] == s
                        and r["error"] is None
                    ]
                    if matches:
                        t = matches[0]["throughput_gbps"]
                        row += f" {t:>13.4f}"
                    else:
                        row += f" {'ERR':>14}"
                print(row)
            print("-" * w)

        # Wins summary
        print(f"\n{'=' * w}")
        print("WINS (best throughput per env x traffic)")
        print(f"{'=' * w}")
        wins = {s: 0 for s in strats}
        for env_name in envs_seen:
            for pat in pats_seen:
                cands = [r for r in self.results
                         if r["env"] == env_name and r["traffic"] == pat
                         and r["error"] is None]
                if cands:
                    best = max(cands, key=lambda r: r["throughput_gbps"])
                    wins[best["strategy"]] += 1
        for s in sorted(strats, key=lambda s: -wins[s]):
            print(f"  {s:<24} {wins[s]:>3} wins")
        print("-" * w)

    def _make_run_dir(self) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._ts = ts
        self._run_dir = os.path.join(OUTPUT_DIR, f"run_{ts}")
        os.makedirs(self._run_dir, exist_ok=True)
        log(f"Run output dir -> {self._run_dir}")
        return self._run_dir

    def _export_csv(self) -> None:
        path = os.path.join(self._run_dir, "results.csv")
        fields = ["env", "traffic", "strategy", "throughput_gbps",
                  "retransmits", "jitter_ms", "lost_pct", "cpu_pct",
                  "fct_seconds", "ttfb_ms", "goodput_gbps",
                  "bytes_transferred", "avg_rtt_ms", "error"]
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for row in self.results:
                out = dict(row)
                out["throughput_gbps"] = f"{row['throughput_gbps']:.4f}"
                out["jitter_ms"] = f"{row['jitter_ms']:.2f}"
                out["lost_pct"] = f"{row['lost_pct']:.2f}"
                out["cpu_pct"] = f"{row['cpu_pct']:.1f}"
                out["fct_seconds"] = f"{row['fct_seconds']:.3f}"
                out["ttfb_ms"] = f"{row['ttfb_ms']:.2f}"
                out["goodput_gbps"] = f"{row['goodput_gbps']:.4f}"
                out["bytes_transferred"] = row["bytes_transferred"]
                out["avg_rtt_ms"] = f"{row['avg_rtt_ms']:.2f}"
                w.writerow(out)
        log(f"Results -> {path}")

    # -- HTML report ---------------------------------------------------------

    def _export_html(self) -> None:
        path = os.path.join(self._run_dir, "report.html")
        strats = self.strategies
        results = self.results

        # --- helpers ---
        def _ok(r):
            return r["error"] is None

        def _tput(r):
            return r["throughput_gbps"]

        # Collect unique envs and patterns actually tested
        envs_seen = list(dict.fromkeys(r["env"] for r in results))
        pats_seen = list(dict.fromkeys(r["traffic"] for r in results))

        # --- leaderboard: avg throughput per strategy (TCP only) ---
        leader = {}
        for s in strats:
            tcp = [r for r in results
                   if r["strategy"] == s and _ok(r)
                   and r["traffic"] not in ("UDP_Streaming_10M",
                                             "UDP_Streaming_100M")]
            avg = sum(_tput(r) for r in tcp) / max(len(tcp), 1)
            wins = 0
            for env in envs_seen:
                for pat in pats_seen:
                    cands = [r for r in results
                             if r["env"] == env and r["traffic"] == pat
                             and _ok(r)]
                    if cands and max(cands, key=_tput)["strategy"] == s:
                        wins += 1
            errs = sum(1 for r in results
                       if r["strategy"] == s and not _ok(r))
            leader[s] = {"avg": avg, "wins": wins, "errors": errs}

        # --- build HTML ---
        css = """
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,
  Helvetica,Arial,sans-serif;margin:2em auto;max-width:1400px;
  color:#1a1a1a;background:#fafafa;line-height:1.5}
h1{border-bottom:3px solid #2563eb;padding-bottom:.3em}
h2{color:#2563eb;margin-top:2em}
h3{color:#374151;margin-top:1.5em}
table{border-collapse:collapse;width:100%;margin:1em 0}
th,td{padding:6px 12px;text-align:right;border:1px solid #d1d5db;
  font-size:0.9em}
th{background:#2563eb;color:#fff;font-weight:600}
td:first-child,th:first-child{text-align:left}
tr:nth-child(even){background:#f3f4f6}
tr:hover{background:#e5e7eb}
.best{background:#d1fae5;font-weight:700}
.worst{background:#fee2e2}
.err{background:#fef3c7;color:#92400e;font-style:italic}
.meta{color:#6b7280;font-size:0.85em}
.card{background:#fff;border-radius:8px;padding:1.2em;
  box-shadow:0 1px 3px rgba(0,0,0,.1);margin:1em 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));
  gap:1em;margin:1em 0}
.stat{text-align:center;padding:1em;background:#fff;border-radius:8px;
  box-shadow:0 1px 3px rgba(0,0,0,.08)}
.stat .val{font-size:1.8em;font-weight:700;color:#2563eb}
.stat .lbl{font-size:0.8em;color:#6b7280;margin-top:.3em}
"""
        parts = [
            "<!DOCTYPE html><html lang='en'><head>",
            "<meta charset='utf-8'>",
            "<meta name='viewport' content='width=device-width,initial-scale=1'>",
            f"<title>Benchmark Report {self._ts}</title>",
            f"<style>{css}</style></head><body>",
            "<h1>Network Benchmark Report</h1>",
            f"<p class='meta'>Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
            f" &middot; {len(envs_seen)} environments &middot; "
            f"{len(pats_seen)} traffic patterns &middot; "
            f"{len(strats)} strategies &middot; "
            f"{len(results)} total tests</p>",
        ]

        # --- summary cards ---
        best_s = max(leader, key=lambda s: leader[s]["avg"])
        most_wins = max(leader, key=lambda s: leader[s]["wins"])
        parts.append("<div class='grid'>")
        parts.append(f"<div class='stat'><div class='val'>"
                     f"{len(results)}</div>"
                     f"<div class='lbl'>Total Tests</div></div>")
        parts.append(f"<div class='stat'><div class='val'>"
                     f"{sum(1 for r in results if _ok(r))}</div>"
                     f"<div class='lbl'>Passed</div></div>")
        parts.append(f"<div class='stat'><div class='val'>"
                     f"{best_s}</div>"
                     f"<div class='lbl'>Highest Avg TCP Tput</div></div>")
        parts.append(f"<div class='stat'><div class='val'>"
                     f"{most_wins}</div>"
                     f"<div class='lbl'>Most Wins</div></div>")
        parts.append("</div>")

        # --- leaderboard table ---
        parts.append("<h2>Strategy Leaderboard</h2>")
        parts.append("<div class='card'><table>")
        parts.append("<tr><th>Strategy</th><th>Avg TCP Tput (Gbps)</th>"
                     "<th>Wins</th><th>Errors</th></tr>")
        for s in sorted(strats, key=lambda s: -leader[s]["avg"]):
            lb = leader[s]
            parts.append(
                f"<tr><td>{s}</td>"
                f"<td>{lb['avg']:.4f}</td>"
                f"<td>{lb['wins']}</td>"
                f"<td>{lb['errors'] or '&mdash;'}</td></tr>")
        parts.append("</table></div>")

        # --- per-traffic-pattern tables ---
        parts.append("<h2>Results by Traffic Pattern</h2>")

        for pat in pats_seen:
            pat_results = [r for r in results if r["traffic"] == pat]
            is_udp = any(r["traffic"].startswith("UDP")
                         for r in pat_results[:1])
            parts.append(f"<h3>{pat}"
                         f" <span class='meta'>({'UDP' if is_udp else 'TCP'})"
                         f"</span></h3>")
            parts.append("<div class='card'><table>")

            # header
            parts.append("<tr><th>Environment</th>")
            for s in strats:
                parts.append(f"<th>{s}</th>")
            parts.append("</tr>")

            for env in envs_seen:
                parts.append("<tr>")
                parts.append(f"<td>{env}</td>")
                row_vals = {}
                for s in strats:
                    m = [r for r in pat_results
                         if r["env"] == env and r["strategy"] == s]
                    if m and _ok(m[0]):
                        row_vals[s] = m[0]
                    else:
                        row_vals[s] = None

                ok_tputs = {s: _tput(v) for s, v in row_vals.items()
                            if v is not None}
                best_v = max(ok_tputs.values()) if ok_tputs else None
                worst_v = min(ok_tputs.values()) if ok_tputs else None

                for s in strats:
                    v = row_vals[s]
                    if v is None:
                        err_rows = [r for r in pat_results
                                    if r["env"] == env
                                    and r["strategy"] == s]
                        emsg = (err_rows[0]["error"][:20]
                                if err_rows else "N/A")
                        parts.append(f"<td class='err'>{emsg}</td>")
                    else:
                        t = _tput(v)
                        cls = ""
                        if best_v is not None and t == best_v and len(ok_tputs) > 1:
                            cls = " class='best'"
                        elif worst_v is not None and t == worst_v and len(ok_tputs) > 1:
                            cls = " class='worst'"
                        cell = f"{t:.4f}"
                        if not is_udp:
                            # TCP: show goodput, FCT, RTT, retransmits
                            cell += f"<br><span class='meta'>"
                            cell += f"gp:{v['goodput_gbps']:.3f} "
                            cell += f"fct:{v['fct_seconds']:.1f}s"
                            if v['avg_rtt_ms'] > 0:
                                cell += f" rtt:{v['avg_rtt_ms']:.1f}ms"
                            if v["retransmits"]:
                                cell += f" ret:{v['retransmits']:,}"
                            cell += "</span>"
                        else:
                            # UDP: jitter and loss
                            cell += f"<br><span class='meta'>"
                            cell += f"jit {v['jitter_ms']:.2f}ms "
                            cell += f"loss {v['lost_pct']:.1f}%</span>"
                        parts.append(f"<td{cls}>{cell}</td>")
                parts.append("</tr>")
            parts.append("</table></div>")

        # --- best strategy per environment ---
        parts.append("<h2>Best Strategy per Environment</h2>")
        parts.append("<div class='card'><table>")
        parts.append("<tr><th>Environment</th><th>Traffic</th>"
                     "<th>Best Strategy</th><th>Throughput</th>"
                     "<th>Goodput</th><th>FCT</th><th>Avg RTT</th></tr>")
        for env in envs_seen:
            for pat in pats_seen:
                cands = [r for r in results
                         if r["env"] == env and r["traffic"] == pat
                         and _ok(r)]
                if cands:
                    best = max(cands, key=_tput)
                    rtt_str = (f"{best['avg_rtt_ms']:.1f}ms"
                               if best['avg_rtt_ms'] > 0 else "&mdash;")
                    parts.append(
                        f"<tr><td>{env}</td><td>{pat}</td>"
                        f"<td>{best['strategy']}</td>"
                        f"<td>{_tput(best):.4f} Gbps</td>"
                        f"<td>{best['goodput_gbps']:.4f} Gbps</td>"
                        f"<td>{best['fct_seconds']:.2f}s</td>"
                        f"<td>{rtt_str}</td></tr>")
                else:
                    parts.append(
                        f"<tr><td>{env}</td><td>{pat}</td>"
                        f"<td class='err'>all failed</td>"
                        f"<td colspan='4'>&mdash;</td></tr>")
        parts.append("</table></div>")

        parts.append("</body></html>")

        with open(path, "w") as f:
            f.write("\n".join(parts))
        log(f"HTML report -> {path}")

    def _save_online_agents(self) -> None:
        for name, agent in self.online_agents.items():
            agent.save(os.path.join(self._run_dir, f"online_{name}.json"))

    def _export_online_timeseries(self) -> None:
        """Export per-RTT timeseries for online strategies as JSONL files."""
        for r in self.results:
            ts = r.pop("_online_timeseries", None)
            if ts:
                fname = (f"timeseries_{r['strategy']}_{r['env']}_"
                         f"{r['traffic']}.jsonl")
                path = os.path.join(self._run_dir, fname)
                with open(path, "w") as f:
                    for entry in ts:
                        f.write(json.dumps(entry) + "\n")
                log(f"  Timeseries ({len(ts)} samples) -> {path}")

    def _export_actions(self) -> None:
        """Export the action used for each test to actions.jsonl."""
        path = os.path.join(self._run_dir, "actions.jsonl")
        with open(path, "w") as f:
            for r in self.results:
                action = r.pop("_initial_action", None)
                entry = {
                    "env": r["env"],
                    "traffic": r["traffic"],
                    "strategy": r["strategy"],
                    "action": action,
                }
                f.write(json.dumps(entry) + "\n")
        log(f"Actions -> {path}")
