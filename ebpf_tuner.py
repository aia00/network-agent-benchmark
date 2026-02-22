"""
eBPF-based per-connection TCP tuning via a BPF sock_ops program.

Compiles and loads a BPF program (bpf/sock_ops.c) that intercepts outbound
TCP connections and applies fine-grained parameters not available through
sysctl:

    TCP_BPF_IW              initial cwnd (segments)
    TCP_BPF_SNDCWND_CLAMP   max send cwnd cap (segments)
    TCP_BPF_DELACK_MAX       max delayed ACK (microseconds)
    TCP_BPF_RTO_MIN          min RTO (microseconds)
    TCP_NODELAY              disable Nagle's algorithm
    TCP_CONGESTION           per-connection CC algorithm
    SO_SNDBUF                per-connection send buffer size (bytes)
    SO_RCVBUF                per-connection receive buffer size (bytes)
    SO_MAX_PACING_RATE       per-connection max pacing rate (bytes/sec)

Parameters are written to a BPF array map before each test.

Requirements: clang (18+), bpftool, libbpf-dev, linux-headers, kernel 5.6+.
Falls back gracefully when any prerequisite is missing.
"""

import os
import shutil
import struct
import subprocess
from typing import Optional

from helpers import log

_BPF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bpf")
_BPF_SRC = os.path.join(_BPF_DIR, "sock_ops.c")
_BPF_OBJ = os.path.join(_BPF_DIR, "sock_ops.o")

_READER_SRC = os.path.join(_BPF_DIR, "ringbuf_reader.c")
_READER_BIN = os.path.join(_BPF_DIR, "ringbuf_reader")

_PIN_DIR = "/sys/fs/bpf/bench"
_PROG_PIN = f"{_PIN_DIR}/sockops"
_MAP_PIN = f"{_PIN_DIR}/tune_map"
_RINGBUF_PIN = f"{_PIN_DIR}/metrics_rb"
_CGROUP = "/sys/fs/cgroup"


def _find_clang() -> Optional[str]:
    """Find a working clang with BPF target support (prefer versioned)."""
    for name in ["clang-18", "clang-17", "clang-16", "clang-15", "clang"]:
        path = shutil.which(name)
        if path:
            return path
    return None


class BpfTuner:
    """Compile, load, and manage a BPF sock_ops program for TCP tuning."""

    def __init__(self):
        self._loaded = False
        self._reader_compiled = False

    # -- public API --------------------------------------------------------

    def setup(self) -> bool:
        """Compile and load the BPF program.  Returns True on success."""
        if self._loaded:
            return True

        clang = _find_clang()
        if clang is None:
            log("eBPF: no clang found, BPF tuning disabled", "WARN")
            return False
        if shutil.which("bpftool") is None:
            log("eBPF: bpftool not found, BPF tuning disabled", "WARN")
            return False
        if not os.path.isdir(_CGROUP):
            log("eBPF: /sys/fs/cgroup not found, BPF tuning disabled", "WARN")
            return False
        if not os.path.exists(os.path.join(_CGROUP, "cgroup.controllers")):
            log("eBPF: /sys/fs/cgroup is cgroup v1 (need v2 for sock_ops "
                "attach), BPF tuning disabled", "WARN")
            return False
        if not os.path.exists(_BPF_SRC):
            log(f"eBPF: source not found at {_BPF_SRC}", "WARN")
            return False

        try:
            self._compile(clang)
            self._compile_reader()
            self._load()
            self._loaded = True
            log("eBPF sock_ops tuner loaded (per-connection TCP tuning active)")
            return True
        except Exception as e:
            log(f"eBPF setup failed: {e}", "WARN")
            self._force_cleanup()
            return False

    # CC algorithm enum (must match sock_ops.c defines)
    CC_MAP = {
        "cubic": 1, "bbr": 2, "htcp": 3, "vegas": 4,
        "westwood": 5, "dctcp": 6,
    }

    def set_params(
        self,
        initcwnd: int = 0,
        cwnd_clamp: int = 0,
        rto_min_us: int = 0,
        delack_max_us: int = 0,
        tcp_nodelay: int = 0,
        cc_algo: str = "",
        sndbuf: int = 0,
        rcvbuf: int = 0,
        pacing_rate: int = 0,
    ) -> None:
        """Update the BPF map with per-connection tuning parameters."""
        if not self._loaded:
            return
        cc_val = self.CC_MAP.get(cc_algo, 0)
        # Pack struct tune_params {9 x u32} in little-endian
        val = struct.pack("<IIIIIIIII", initcwnd, cwnd_clamp, rto_min_us,
                          delack_max_us, tcp_nodelay, cc_val, sndbuf,
                          rcvbuf, pacing_rate)
        hex_parts = [f"{b:02x}" for b in val]
        subprocess.run(
            ["bpftool", "map", "update", "pinned", _MAP_PIN,
             "key", "hex", "00", "00", "00", "00",
             "value", "hex"] + hex_parts,
            check=False, capture_output=True,
        )

    def cleanup(self) -> None:
        """Detach and remove the BPF program."""
        if not self._loaded:
            return
        self._force_cleanup()
        # Remove compiled artefacts on final cleanup
        for path in [_BPF_OBJ, _READER_BIN]:
            if os.path.exists(path):
                try:
                    os.unlink(path)
                except OSError:
                    pass
        self._loaded = False
        self._reader_compiled = False
        log("eBPF sock_ops tuner unloaded")

    def start_reader(self) -> Optional[subprocess.Popen]:
        """Launch the ringbuf reader subprocess.

        Returns a Popen whose stdout emits one JSON line per RTT event,
        or None if the reader binary is not available.
        """
        if not self._reader_compiled or not os.path.exists(_READER_BIN):
            log("eBPF: ringbuf reader not available", "WARN")
            return None
        if not os.path.exists(_RINGBUF_PIN):
            log("eBPF: ringbuf map not pinned, reader cannot start", "WARN")
            return None
        try:
            proc = subprocess.Popen(
                [_READER_BIN, _RINGBUF_PIN],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=1,               # line-buffered
                universal_newlines=True,  # text mode
            )
            log("eBPF ringbuf reader started")
            return proc
        except Exception as e:
            log(f"eBPF: failed to start ringbuf reader: {e}", "WARN")
            return None

    @property
    def available(self) -> bool:
        return self._loaded

    @property
    def reader_available(self) -> bool:
        return self._reader_compiled

    # -- internal ----------------------------------------------------------

    def _compile(self, clang: str) -> None:
        import platform
        arch = platform.machine()  # e.g. "x86_64"
        # Determine multiarch include path
        r = subprocess.run(
            ["gcc", "-dumpmachine"], capture_output=True, text=True,
        )
        multiarch = r.stdout.strip() if r.returncode == 0 else ""
        include_flag = f"-I/usr/include/{multiarch}" if multiarch else ""

        cmd = [clang, "-O2", "-target", "bpf", "-g"]
        if include_flag:
            cmd.append(include_flag)
        cmd += ["-c", _BPF_SRC, "-o", _BPF_OBJ]

        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(
                f"BPF compilation failed (exit {r.returncode}):\n{r.stderr}"
            )

    def _compile_reader(self) -> None:
        """Compile the ringbuf reader C program (requires libbpf-dev)."""
        if not os.path.exists(_READER_SRC):
            log("eBPF: ringbuf_reader.c not found, online control disabled",
                "WARN")
            return
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            log("eBPF: no C compiler found, ringbuf reader not built", "WARN")
            return
        r = subprocess.run(
            [cc, "-O2", "-o", _READER_BIN, _READER_SRC, "-lbpf"],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            log(f"eBPF: ringbuf reader compilation failed: {r.stderr.strip()}",
                "WARN")
            return
        self._reader_compiled = True
        log("eBPF ringbuf reader compiled")

    def _load(self) -> None:
        # Ensure pin directory exists and is clean
        self._force_cleanup()
        os.makedirs(_PIN_DIR, exist_ok=True)

        # Load program, auto-pin maps into _PIN_DIR
        r = subprocess.run(
            ["bpftool", "prog", "load", _BPF_OBJ, _PROG_PIN,
             "type", "sockops", "pinmaps", _PIN_DIR],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"bpftool prog load: {r.stderr.strip()}")

        # Attach to root cgroup (applies to all new outbound TCP connections)
        r = subprocess.run(
            ["bpftool", "cgroup", "attach", _CGROUP,
             "sock_ops", "pinned", _PROG_PIN],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            raise RuntimeError(f"bpftool cgroup attach: {r.stderr.strip()}")

    def _force_cleanup(self) -> None:
        """Best-effort removal of BPF artefacts."""
        # Detach from cgroup
        subprocess.run(
            ["bpftool", "cgroup", "detach", _CGROUP,
             "sock_ops", "pinned", _PROG_PIN],
            check=False, capture_output=True,
        )
        # Unpin everything in _PIN_DIR
        if os.path.isdir(_PIN_DIR):
            for name in os.listdir(_PIN_DIR):
                try:
                    os.unlink(os.path.join(_PIN_DIR, name))
                except OSError:
                    pass
            try:
                os.rmdir(_PIN_DIR)
            except OSError:
                pass
