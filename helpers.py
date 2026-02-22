"""
Utility functions: logging, command execution, unit-string parsers.
"""

import re
import subprocess
import sys
from datetime import datetime
from typing import List, Optional, Tuple


def log(msg: str, level: str = "INFO") -> None:
    """Print a timestamped log message to stderr."""
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{level}] {msg}", file=sys.stderr, flush=True)


def run_cmd(
    cmd: List[str],
    ns: Optional[str] = None,
    capture: bool = False,
    check: bool = True,
    timeout: int = 30,
) -> subprocess.CompletedProcess:
    """
    Execute a shell command, optionally inside a network namespace.

    Args:
        cmd:     Command as a list of strings.
        ns:      If set, wrap with 'ip netns exec <ns>'.
        capture: Capture stdout/stderr.
        check:   Raise CalledProcessError on non-zero exit.
        timeout: Seconds before TimeoutExpired is raised.
    """
    if ns:
        cmd = ["ip", "netns", "exec", ns] + cmd
    try:
        return subprocess.run(
            cmd, capture_output=capture, text=True,
            check=check, timeout=timeout,
        )
    except subprocess.CalledProcessError as e:
        log(f"Command failed: {' '.join(cmd)}", "ERROR")
        if e.stderr:
            log(f"  stderr: {e.stderr.strip()}", "ERROR")
        raise
    except subprocess.TimeoutExpired:
        log(f"Command timed out ({timeout}s): {' '.join(cmd)}", "ERROR")
        raise


def parse_rate_to_bps(rate_str: str) -> float:
    """Convert a tc rate string like '1gbit' to bits per second."""
    m = re.match(r"^([\d.]+)\s*(gbit|mbit|kbit|bit)$", rate_str.lower().strip())
    if not m:
        return 0.0
    multipliers = {"bit": 1, "kbit": 1e3, "mbit": 1e6, "gbit": 1e9}
    return float(m.group(1)) * multipliers[m.group(2)]


def parse_delay_to_ms(delay_str: str) -> float:
    """Convert a tc delay string like '50ms' to milliseconds."""
    m = re.match(r"^([\d.]+)\s*(s|ms|us)$", delay_str.lower().strip())
    if not m:
        return 0.0
    multipliers = {"us": 0.001, "ms": 1.0, "s": 1000.0}
    return float(m.group(1)) * multipliers[m.group(2)]


def parse_loss_to_pct(loss_str: str) -> float:
    """Convert '2%' -> 2.0."""
    return float(loss_str.strip().replace("%", ""))


def detect_phy_iface() -> str:
    """
    Auto-detect the best physical NIC for macvlan attachment.

    Selection order:
      1. First non-virtual, non-loopback interface that is UP and has a driver
         (i.e. backed by real hardware, not veth/bridge/tun).
      2. Fallback: first non-lo UP interface.
      3. Fallback: "eth0" (will fail at preflight with a clear message).
    """
    import os

    # Candidates: /sys/class/net/<name> directories
    try:
        ifaces = os.listdir("/sys/class/net")
    except OSError:
        return "eth0"

    scored: List[Tuple[int, str]] = []
    for name in sorted(ifaces):
        if name == "lo":
            continue
        base = f"/sys/class/net/{name}"

        # Must be UP (operstate == "up" or carrier == "1")
        try:
            with open(f"{base}/operstate") as f:
                state = f.read().strip()
        except OSError:
            state = "unknown"
        if state not in ("up", "unknown"):
            continue

        # Skip virtual interfaces (no /sys/class/net/<name>/device symlink)
        has_device = os.path.exists(f"{base}/device")

        # Skip known virtual prefixes
        if name.startswith(("veth", "br-", "docker", "virbr", "tun", "tap")):
            continue

        # Score: prefer real hardware (has_device), then alphabetical
        score = 0 if has_device else 1
        scored.append((score, name))

    if not scored:
        return "eth0"

    scored.sort()
    return scored[0][1]
