"""
Testbed lifecycle: namespaces, macvlan interfaces, NIC save/restore,
iperf3 server, and tc environment impairment.
"""

import os
import re
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from config import (
    CLIENT_IP, CLIENT_MV, CLIENT_NS, IPERF_PORT,
    SERVER_IP, SERVER_MV, SERVER_NS, SETTLE_TIME, SUBNET_MASK,
)
from helpers import log, parse_delay_to_ms, parse_loss_to_pct, run_cmd
from trace_replay import TraceReplayer, load_trace


_CLIENT_IFB = "ifb-c"   # IFB device for ingress shaping in client NS
_SERVER_IFB = "ifb-s"   # IFB device for ingress shaping in server NS


def _parse_kernel_version(uname_r: str) -> Tuple[int, int]:
    """Parse 'uname -r' output into (major, minor) tuple."""
    m = re.match(r"(\d+)\.(\d+)", uname_r.strip())
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


def _parse_iperf3_version(version_output: str) -> Tuple[int, int, int]:
    """Parse 'iperf3 --version' output into (major, minor, patch) tuple."""
    m = re.search(r"iperf\s+(\d+)\.(\d+)(?:\.(\d+))?", version_output)
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))
    return (0, 0, 0)


class Testbed:
    """Owns the physical NIC, namespaces, macvlan interfaces, and iperf3 server."""

    def __init__(self, phy_iface: str, time_scale: float = 1.0):
        self.phy_iface = phy_iface
        self.time_scale = time_scale  # For trace replay: <1 = slower, >1 = faster
        self.nic_defaults: Dict[str, Any] = {}
        self.iperf_proc: Optional[subprocess.Popen] = None
        self._replayers: List[TraceReplayer] = []
        self._ifb_available: bool = False
        self._shaping_pairs: List[Tuple[str, str]] = []  # [(ns, dev), ...]
        self.kernel_version: Tuple[int, int] = (0, 0)
        self.iperf3_version: Tuple[int, int, int] = (0, 0, 0)
        self.ringbuf_available: bool = False

    # -- pre-flight --------------------------------------------------------

    def preflight(self) -> None:
        if os.geteuid() != 0:
            print("ERROR: must run as root (sudo).", file=sys.stderr)
            sys.exit(1)

        missing = [
            t for t in ["iperf3", "ethtool", "tc", "ip", "sysctl"]
            if subprocess.run(["which", t], capture_output=True, check=False).returncode
        ]
        if missing:
            print(f"ERROR: missing tools: {', '.join(missing)}", file=sys.stderr)
            sys.exit(1)

        r = subprocess.run(
            ["ip", "link", "show", self.phy_iface],
            capture_output=True, text=True, check=False,
        )
        if r.returncode:
            # List available interfaces to help the user
            avail = subprocess.run(
                ["ip", "-o", "link", "show"],
                capture_output=True, text=True, check=False,
            )
            names = [
                ln.split(": ")[1].split("@")[0]
                for ln in avail.stdout.strip().split("\n")
                if ": " in ln
            ]
            print(
                f"ERROR: interface '{self.phy_iface}' not found.\n"
                f"       Available interfaces: {', '.join(names)}\n"
                f"       Use --phy-iface to specify one.",
                file=sys.stderr,
            )
            sys.exit(1)

        fl = r.stdout.split("\n")[0] if r.stdout else ""
        if "state UP" not in fl and ",UP" not in fl:
            log(f"WARNING: {self.phy_iface} may not be UP.", "WARN")

        # Check TCP CC modules.  modprobe is skipped because on kernel 6.18
        # it can deadlock (D-state).  Modules should be loaded at boot or
        # manually before running the benchmark.
        try:
            _loaded = {line.split()[0] for line in open("/proc/modules")}
        except Exception:
            _loaded = set()
        _missing = [cc for cc in ["bbr", "htcp", "vegas", "westwood", "dctcp"]
                    if f"tcp_{cc}" not in _loaded]
        if _missing:
            log(f"  TCP CC modules not loaded: {', '.join(_missing)} "
                "(run 'modprobe tcp_<name>' before starting)", "WARN")

        # Kernel version check (5.6+ needed for eBPF sock_ops tuning)
        try:
            r = subprocess.run(
                ["uname", "-r"], capture_output=True, text=True, check=False,
            )
            self.kernel_version = _parse_kernel_version(r.stdout)
            if self.kernel_version < (5, 6):
                log(f"Kernel {r.stdout.strip()} < 5.6: eBPF sock_ops tuning "
                    "will be unavailable (sysctl fallback only)", "WARN")
            if self.kernel_version >= (5, 8):
                self.ringbuf_available = True
            else:
                log(f"Kernel {r.stdout.strip()} < 5.8: BPF ringbuf "
                    "unavailable, online strategies disabled", "WARN")
        except Exception:
            pass

        # iperf3 version check (3.7+ needed for --bidir)
        try:
            r = subprocess.run(
                ["iperf3", "--version"],
                capture_output=True, text=True, check=False,
            )
            self.iperf3_version = _parse_iperf3_version(
                r.stdout + r.stderr
            )
            if self.iperf3_version < (3, 7, 0):
                ver = ".".join(map(str, self.iperf3_version))
                log(f"iperf3 {ver} < 3.7: Bidirectional pattern "
                    "(--bidir) will fail; other patterns OK", "WARN")
        except Exception:
            pass

        log(f"Prerequisites OK. NIC: {self.phy_iface}")

    # -- NIC save / restore ------------------------------------------------

    def save_nic_defaults(self) -> None:
        log(f"Saving NIC defaults for {self.phy_iface}...")
        feats_wanted = [
            "tcp-segmentation-offload", "generic-segmentation-offload",
            "generic-receive-offload", "tx-checksumming", "rx-checksumming",
        ]
        r = run_cmd(["ethtool", "-k", self.phy_iface], capture=True, check=False)
        saved: Dict[str, str] = {}
        if r.returncode == 0:
            for f in feats_wanted:
                m = re.search(rf"^{re.escape(f)}:\s+(on|off)", r.stdout, re.MULTILINE)
                if m:
                    saved[f] = m.group(1)
        self.nic_defaults["features"] = saved

        r = run_cmd(["ethtool", "-g", self.phy_iface], capture=True, check=False)
        ring: Dict[str, Optional[int]] = dict(
            rx_max=None, tx_max=None, rx_cur=None, tx_cur=None,
        )
        if r.returncode == 0:
            parts = r.stdout.split("Current hardware settings:")
            if len(parts) == 2:
                for tag, sec in [("max", parts[0]), ("cur", parts[1])]:
                    for d in ("RX", "TX"):
                        m = re.search(rf"^{d}:\s+(\d+)", sec, re.MULTILINE)
                        if m:
                            ring[f"{d.lower()}_{tag}"] = int(m.group(1))
        self.nic_defaults["ring"] = ring
        log(f"  Offloads: {saved}")
        log(f"  Ring: RX={ring['rx_cur']}/{ring['rx_max']}, "
            f"TX={ring['tx_cur']}/{ring['tx_max']}")

    def restore_nic_defaults(self) -> None:
        log("Restoring NIC defaults...")
        short = {
            "tcp-segmentation-offload": "tso",
            "generic-segmentation-offload": "gso",
            "generic-receive-offload": "gro",
            "tx-checksumming": "tx", "rx-checksumming": "rx",
        }
        for name, state in self.nic_defaults.get("features", {}).items():
            run_cmd(["ethtool", "-K", self.phy_iface, short.get(name, name), state],
                    check=False, capture=True)
        ring = self.nic_defaults.get("ring", {})
        if ring.get("rx_cur") and ring.get("tx_cur"):
            run_cmd(["ethtool", "-G", self.phy_iface,
                     "rx", str(ring["rx_cur"]), "tx", str(ring["tx_cur"])],
                    check=False, capture=True)

    # -- topology ----------------------------------------------------------

    def setup(self) -> None:
        log(f"Setting up macvlan topology on {self.phy_iface}...")
        self.teardown()
        run_cmd(["ip", "netns", "add", CLIENT_NS])
        run_cmd(["ip", "netns", "add", SERVER_NS])

        # Create macvlan interfaces on the physical NIC.  Traffic between
        # them is forwarded by the macvlan bridge driver inside the kernel,
        # inheriting the parent NIC's feature set (GSO/GRO/TSO).
        for dev, ns, ip in [
            (CLIENT_MV, CLIENT_NS, CLIENT_IP),
            (SERVER_MV, SERVER_NS, SERVER_IP),
        ]:
            run_cmd(["ip", "link", "add", dev,
                     "link", self.phy_iface,
                     "type", "macvlan", "mode", "bridge"])
            run_cmd(["ip", "link", "set", dev, "netns", ns])
            run_cmd(["ip", "addr", "add", f"{ip}/{SUBNET_MASK}", "dev", dev], ns=ns)
            run_cmd(["ip", "link", "set", dev, "up"], ns=ns)
            run_cmd(["ip", "link", "set", "lo", "up"], ns=ns)

        # IFB ingress shaping: macvlan bridge mode can bypass the egress tc
        # qdisc when forwarding between two macvlans on the same parent.
        # To guarantee symmetric shaping (critical for iperf3 -R reverse
        # mode), we redirect each interface's ingress to an IFB device and
        # apply all tc (tbf + netem) there instead of on the macvlan egress.
        #
        # If IFB is unavailable (minimal kernel, container), fall back to
        # applying tc directly on macvlan egress.  Reverse_Mode results may
        # be inaccurate, but all other patterns will work.
        _ifb_triplets = [
            (CLIENT_MV, _CLIENT_IFB, CLIENT_NS),
            (SERVER_MV, _SERVER_IFB, SERVER_NS),
        ]
        self._ifb_available = False
        # IFB tc shaping hangs on kernel 6.18; skip IFB to avoid timeouts.
        _kern = os.uname().release
        _skip_ifb = _kern.startswith("6.18.")
        if _skip_ifb:
            log(f"  Skipping IFB on kernel {_kern} (known tc hang)", "WARN")
        r = subprocess.run(["modprobe", "ifb"], capture_output=True, check=False)
        if r.returncode == 0 and not _skip_ifb:
            try:
                for mv, ifb, ns in _ifb_triplets:
                    run_cmd(["ip", "link", "add", ifb, "type", "ifb"], ns=ns)
                    run_cmd(["ip", "link", "set", ifb, "up"], ns=ns)
                    run_cmd(["tc", "qdisc", "add", "dev", mv, "ingress"], ns=ns)
                    run_cmd([
                        "tc", "filter", "add", "dev", mv,
                        "parent", "ffff:", "protocol", "all",
                        "u32", "match", "u32", "0", "0",
                        "action", "mirred", "egress", "redirect", "dev", ifb,
                    ], ns=ns)
                self._ifb_available = True
                log("  IFB ingress redirect configured")
            except (subprocess.CalledProcessError, OSError, subprocess.TimeoutExpired) as e:
                log(f"  IFB setup failed ({e}), using macvlan egress shaping", "WARN")
                log("  Reverse_Mode results may be inaccurate", "WARN")
                for mv, ifb, ns in _ifb_triplets:
                    run_cmd(["ip", "link", "del", ifb],
                            ns=ns, check=False, capture=True)
                    run_cmd(["tc", "qdisc", "del", "dev", mv, "ingress"],
                            ns=ns, check=False, capture=True)
        else:
            log("  IFB module unavailable, using macvlan egress shaping", "WARN")
            log("  Reverse_Mode results may be inaccurate", "WARN")

        if self._ifb_available:
            self._shaping_pairs = [
                (CLIENT_NS, _CLIENT_IFB), (SERVER_NS, _SERVER_IFB),
            ]
        else:
            self._shaping_pairs = [
                (CLIENT_NS, CLIENT_MV), (SERVER_NS, SERVER_MV),
            ]

        r = run_cmd(["ping", "-c", "2", "-W", "2", SERVER_IP],
                     ns=CLIENT_NS, capture=True, check=False)
        if r.returncode == 0:
            log(f"  Topology UP -- {CLIENT_IP} <-> {SERVER_IP}")
        else:
            log("  WARNING: ping failed between namespaces.", "WARN")

    def teardown(self) -> None:
        for ns in [CLIENT_NS, SERVER_NS]:
            run_cmd(["ip", "netns", "del", ns], check=False, capture=True)
        # Deleting namespaces removes the macvlan interfaces inside them,
        # but clean up any host-orphaned interfaces just in case.
        for dev in [CLIENT_MV, SERVER_MV]:
            run_cmd(["ip", "link", "del", dev], check=False, capture=True)

    # -- iperf3 server -----------------------------------------------------

    def start_iperf_server(self) -> None:
        log(f"Starting iperf3 server in {SERVER_NS}:{IPERF_PORT}...")
        self.stop_iperf_server()
        self._kill_ns_iperf(SERVER_NS)
        self.iperf_proc = subprocess.Popen(
            ["ip", "netns", "exec", SERVER_NS,
             "iperf3", "-s", "-p", str(IPERF_PORT)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        # Verify server is actually listening
        for _ in range(10):
            time.sleep(0.3)
            if self.iperf_proc.poll() is not None:
                log("iperf3 server process exited immediately!", "ERROR")
                return
            r = subprocess.run(
                ["ip", "netns", "exec", SERVER_NS,
                 "ss", "-tln", "sport", f"= :{IPERF_PORT}"],
                capture_output=True, text=True, check=False,
            )
            if str(IPERF_PORT) in r.stdout:
                log(f"  iperf3 server listening on :{IPERF_PORT}")
                return
        log("iperf3 server not listening after 3s — tests may fail", "WARN")

    def stop_iperf_server(self) -> None:
        if self.iperf_proc:
            self.iperf_proc.terminate()
            try:
                self.iperf_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.iperf_proc.kill()
                self.iperf_proc.wait()
            self.iperf_proc = None

    def ensure_iperf_server(self) -> None:
        """Check the iperf3 server is alive; restart if dead."""
        if self.iperf_proc is None or self.iperf_proc.poll() is not None:
            log("iperf3 server died — restarting", "WARN")
            self.start_iperf_server()

    def kill_stale_clients(self) -> None:
        """Kill any orphaned iperf3 client processes in the client namespace."""
        self._kill_ns_iperf(CLIENT_NS)

    @staticmethod
    def _kill_ns_iperf(ns: str) -> None:
        """Kill iperf3 processes running in a specific network namespace.

        Network namespaces do NOT isolate PIDs, so 'ip netns exec <ns> pkill'
        would kill processes system-wide.  Instead we use 'ip netns pids' to
        find only PIDs that belong to the target namespace.
        """
        r = subprocess.run(
            ["ip", "netns", "pids", ns],
            capture_output=True, text=True, check=False,
        )
        if r.returncode != 0 or not r.stdout.strip():
            return
        for pid_str in r.stdout.strip().split():
            try:
                pid = int(pid_str)
                with open(f"/proc/{pid}/comm") as f:
                    if f.read().strip() == "iperf3":
                        os.kill(pid, 9)
            except (ValueError, OSError):
                pass

    # -- connectivity pre-check --------------------------------------------

    def preflight_iperf(self) -> bool:
        """Run a short iperf3 test to verify data actually flows.

        Returns True if the test succeeds with non-zero throughput.
        """
        log("Pre-flight: testing iperf3 connectivity (3s)...")
        try:
            r = subprocess.run(
                ["ip", "netns", "exec", CLIENT_NS,
                 "iperf3", "-c", SERVER_IP, "-p", str(IPERF_PORT),
                 "-J", "-t", "3"],
                capture_output=True, text=True, check=False, timeout=30,
            )
        except subprocess.TimeoutExpired:
            log("Pre-flight iperf3 timed out (30s for a 3s test)!", "ERROR")
            self._diagnose_connectivity()
            return False

        if r.returncode != 0 or not r.stdout.strip():
            log(f"Pre-flight iperf3 failed (rc={r.returncode})", "ERROR")
            if r.stderr.strip():
                log(f"  stderr: {r.stderr.strip()[:200]}", "ERROR")
            self._diagnose_connectivity()
            return False

        import json as _json
        try:
            data = _json.loads(r.stdout)
        except Exception:
            log("Pre-flight iperf3 returned invalid JSON", "ERROR")
            self._diagnose_connectivity()
            return False

        if "error" in data:
            log(f"Pre-flight iperf3 error: {data['error'][:100]}", "ERROR")
            self._diagnose_connectivity()
            return False

        bps = data.get("end", {}).get("sum_sent", {}).get("bits_per_second", 0)
        gbps = bps / 1e9
        log(f"Pre-flight OK: {gbps:.3f} Gbps")
        return True

    def _diagnose_connectivity(self) -> None:
        """Print diagnostic info when iperf3 connectivity fails."""
        log("--- Connectivity diagnostics ---", "WARN")
        # 1. Check if server is listening
        r = subprocess.run(
            ["ip", "netns", "exec", SERVER_NS,
             "ss", "-tln", "sport", f"= :{IPERF_PORT}"],
            capture_output=True, text=True, check=False,
        )
        listening = str(IPERF_PORT) in r.stdout
        log(f"  Server listening on :{IPERF_PORT}: {listening}", "WARN")

        # 2. Ping test
        r = subprocess.run(
            ["ip", "netns", "exec", CLIENT_NS,
             "ping", "-c", "2", "-W", "2", SERVER_IP],
            capture_output=True, text=True, check=False,
        )
        log(f"  Ping {SERVER_IP}: {'OK' if r.returncode == 0 else 'FAIL'}",
            "WARN")

        # 3. Route table in client namespace
        r = subprocess.run(
            ["ip", "netns", "exec", CLIENT_NS, "ip", "route"],
            capture_output=True, text=True, check=False,
        )
        log(f"  Client routes: {r.stdout.strip()}", "WARN")

        # 4. Check for existing tc qdiscs on shaping devices
        labels = ["Client", "Server"]
        for i, (ns, dev) in enumerate(self._shaping_pairs or
                [(CLIENT_NS, _CLIENT_IFB), (SERVER_NS, _SERVER_IFB)]):
            r = subprocess.run(
                ["ip", "netns", "exec", ns,
                 "tc", "qdisc", "show", "dev", dev],
                capture_output=True, text=True, check=False,
            )
            log(f"  {labels[i]} tc ({dev}): {r.stdout.strip()}", "WARN")

        # 5. Quick TCP connect test (nc/timeout)
        r = subprocess.run(
            ["ip", "netns", "exec", CLIENT_NS,
             "timeout", "3", "bash", "-c",
             f"echo | nc -w2 {SERVER_IP} {IPERF_PORT}"],
            capture_output=True, text=True, check=False,
        )
        log(f"  TCP connect to :{IPERF_PORT}: "
            f"{'OK' if r.returncode == 0 else 'FAIL'}", "WARN")
        log("--- End diagnostics ---", "WARN")

    # -- tc environment ----------------------------------------------------

    def apply_environment(self, env: Dict[str, Any]) -> None:
        if env.get("type") == "trace":
            self._apply_trace_env(env)
        else:
            self._apply_static_env(env)

    def _apply_static_env(self, env: Dict[str, str]) -> None:
        log(f"  Applying environment: {env['name']}")

        # Shaping is applied on IFB devices (ingress path) rather than on
        # macvlan egress, because macvlan bridge mode can fast-path locally-
        # forwarded frames and bypass egress qdiscs.  The IFB approach
        # guarantees symmetric shaping for both forward and reverse traffic.
        #
        # Delay, jitter, and loss are halved per side so the round-trip
        # totals match the configured values (netem delay is additive).
        # Rate is applied identically on both sides (independent TBF).
        half_delay_ms = parse_delay_to_ms(env["delay"]) / 2
        half_jitter_ms = parse_delay_to_ms(env["jitter"]) / 2
        half_loss_pct = parse_loss_to_pct(env["loss"]) / 2
        corrupt_pct = parse_loss_to_pct(env["corrupt"])

        for ns, dev in self._shaping_pairs:
            run_cmd(["tc", "qdisc", "del", "dev", dev, "root"],
                    ns=ns, check=False, capture=True)
            run_cmd([
                "tc", "qdisc", "add", "dev", dev, "root", "handle", "1:",
                "tbf", "rate", env["rate"], "burst", env["burst"],
                "latency", env["tbf_latency"],
            ], ns=ns)

            netem = ["tc", "qdisc", "add", "dev", dev,
                     "parent", "1:1", "handle", "10:", "netem"]
            if half_delay_ms > 0:
                netem += ["delay", f"{half_delay_ms:.2f}ms"]
                if half_jitter_ms > 0:
                    netem += [f"{half_jitter_ms:.2f}ms"]
            if half_loss_pct > 0:
                netem += ["loss", "random", f"{half_loss_pct:.3f}%"]
            if corrupt_pct > 0:
                netem += ["corrupt", f"{corrupt_pct:.2f}%"]
            run_cmd(netem, ns=ns)

            # Verify tc is attached
            r = run_cmd(["tc", "qdisc", "show", "dev", dev],
                         ns=ns, capture=True, check=False)
            log(f"  tc {ns}/{dev}: {r.stdout.strip()}")
        time.sleep(SETTLE_TIME)

    def _apply_trace_env(self, env: Dict[str, Any]) -> None:
        """Load a trace file and start dynamic tc replay on IFB devices."""
        log(f"  Applying trace environment: {env['name']}")

        trace_file = env["trace_file"]
        points = load_trace(trace_file)
        if not points:
            log(f"  WARNING: empty trace {trace_file}, skipping", "WARN")
            return

        first = points[0]
        burst = env.get("burst", "64kb")
        tbf_lat = env.get("tbf_latency", "200ms")

        # Halve delay/jitter/loss per side (same logic as static envs)
        half_delay = max(first.get("delay_ms", 0), 0) / 2
        half_jitter = max(first.get("jitter_ms", 0), 0) / 2
        half_loss = max(first.get("loss_pct", 0), 0) / 2

        # Set up initial tc qdisc tree on shaping devices
        for ns, dev in self._shaping_pairs:
            run_cmd(["tc", "qdisc", "del", "dev", dev, "root"],
                    ns=ns, check=False, capture=True)
            run_cmd([
                "tc", "qdisc", "add", "dev", dev, "root", "handle", "1:",
                "tbf", "rate", f"{max(first['rate_kbps'], 10):.0f}kbit",
                "burst", burst, "latency", tbf_lat,
            ], ns=ns)

            netem = ["tc", "qdisc", "add", "dev", dev,
                     "parent", "1:1", "handle", "10:", "netem"]
            if half_delay > 0:
                netem += ["delay", f"{half_delay:.1f}ms"]
                if half_jitter > 0:
                    netem += [f"{half_jitter:.1f}ms"]
            if half_loss > 0:
                netem += ["loss", "random", f"{half_loss:.2f}%"]
            if len(netem) == 8:  # no options added
                netem += ["delay", "0ms"]
            run_cmd(netem, ns=ns)

        # Start background replayers with halved delay/jitter/loss
        # so round-trip totals match trace values.
        # time_scale < 1 slows down replay (for slow LLM inference).
        self._replayers = []
        for ns, dev in self._shaping_pairs:
            rp = TraceReplayer(
                trace_points=points,
                ns=ns,
                dev=dev,
                burst=burst,
                tbf_latency=tbf_lat,
                interval=env.get("replay_interval", 1.0),
                halve_impairments=True,
                time_scale=self.time_scale,
            )
            rp.start()
            self._replayers.append(rp)
        if self.time_scale != 1.0:
            log(f"  Trace replay time_scale={self.time_scale:.2f}x")
        time.sleep(SETTLE_TIME)

    def clear_environment(self) -> None:
        for rp in self._replayers:
            rp.stop()
        self._replayers = []
        for ns, dev in self._shaping_pairs:
            run_cmd(["tc", "qdisc", "del", "dev", dev, "root"],
                    ns=ns, check=False, capture=True)
