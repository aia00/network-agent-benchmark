"""
Configuration: topology constants, environment matrix, traffic patterns, strategy list.
"""

from typing import Any, Dict, List

from helpers import detect_phy_iface

# ============================================================================
# TOPOLOGY
# ============================================================================

DEFAULT_PHY_IFACE = detect_phy_iface()  # Auto-detected; override with --phy-iface

CLIENT_NS   = "ns_bench_client"
SERVER_NS   = "ns_bench_server"
CLIENT_MV   = "bench0"          # macvlan in client namespace
SERVER_MV   = "bench1"          # macvlan in server namespace
CLIENT_IP   = "192.168.10.1"
SERVER_IP   = "192.168.10.2"
SUBNET_MASK = 24
IPERF_PORT  = 5201
SETTLE_TIME = 1.0

# ============================================================================
# ENVIRONMENT MATRIX -- 18 scenarios
# ============================================================================

ENVIRONMENTS: List[Dict[str, str]] = [
    {"name": "Ideal_LAN",
     "rate": "1gbit", "burst": "256kb", "tbf_latency": "50ms",
     "delay": "0ms", "jitter": "0ms", "loss": "0%", "corrupt": "0%"},
    {"name": "Datacenter_East_West",
     "rate": "10gbit", "burst": "2mb", "tbf_latency": "20ms",
     "delay": "0.1ms", "jitter": "0.01ms", "loss": "0%", "corrupt": "0%"},
    {"name": "Campus_Wired",
     "rate": "500mbit", "burst": "128kb", "tbf_latency": "50ms",
     "delay": "2ms", "jitter": "0.5ms", "loss": "0.01%", "corrupt": "0%"},
    {"name": "Office_VPN",
     "rate": "50mbit", "burst": "64kb", "tbf_latency": "100ms",
     "delay": "40ms", "jitter": "5ms", "loss": "0.5%", "corrupt": "0%"},
    {"name": "Campus_Congested",
     "rate": "100mbit", "burst": "64kb", "tbf_latency": "100ms",
     "delay": "20ms", "jitter": "10ms", "loss": "1%", "corrupt": "0%"},
    {"name": "Home_DSL",
     "rate": "10mbit", "burst": "32kb", "tbf_latency": "200ms",
     "delay": "30ms", "jitter": "3ms", "loss": "0.1%", "corrupt": "0%"},
    {"name": "CoffeeShop_WiFi",
     "rate": "20mbit", "burst": "32kb", "tbf_latency": "150ms",
     "delay": "80ms", "jitter": "20ms", "loss": "2%", "corrupt": "0.1%"},
    {"name": "Lossy_Wireless",
     "rate": "50mbit", "burst": "64kb", "tbf_latency": "100ms",
     "delay": "10ms", "jitter": "5ms", "loss": "3%", "corrupt": "0.5%"},
    {"name": "4G_Mobile",
     "rate": "30mbit", "burst": "32kb", "tbf_latency": "150ms",
     "delay": "50ms", "jitter": "15ms", "loss": "1.5%", "corrupt": "0%"},
    {"name": "3G_Mobile",
     "rate": "2mbit", "burst": "32kb", "tbf_latency": "300ms",
     "delay": "150ms", "jitter": "30ms", "loss": "3%", "corrupt": "0%"},
    {"name": "Transcontinental",
     "rate": "1gbit", "burst": "256kb", "tbf_latency": "100ms",
     "delay": "120ms", "jitter": "2ms", "loss": "0.05%", "corrupt": "0%"},
    {"name": "Submarine_Cable",
     "rate": "1gbit", "burst": "256kb", "tbf_latency": "100ms",
     "delay": "200ms", "jitter": "1ms", "loss": "0.01%", "corrupt": "0%"},
    {"name": "Satellite_Link",
     "rate": "50mbit", "burst": "64kb", "tbf_latency": "200ms",
     "delay": "600ms", "jitter": "5ms", "loss": "0.1%", "corrupt": "0%"},
    {"name": "Heavy_Packet_Loss",
     "rate": "1gbit", "burst": "256kb", "tbf_latency": "50ms",
     "delay": "5ms", "jitter": "1ms", "loss": "5%", "corrupt": "0%"},
    {"name": "Extreme_Jitter",
     "rate": "100mbit", "burst": "64kb", "tbf_latency": "100ms",
     "delay": "50ms", "jitter": "40ms", "loss": "0.5%", "corrupt": "0%"},
    {"name": "Bufferbloat_Scenario",
     "rate": "5mbit", "burst": "32kb", "tbf_latency": "2s",
     "delay": "10ms", "jitter": "2ms", "loss": "0%", "corrupt": "0%"},
    {"name": "Degraded_Fiber",
     "rate": "500mbit", "burst": "128kb", "tbf_latency": "50ms",
     "delay": "8ms", "jitter": "1ms", "loss": "0.2%", "corrupt": "0.1%"},
    {"name": "Rural_WISP",
     "rate": "5mbit", "burst": "32kb", "tbf_latency": "300ms",
     "delay": "60ms", "jitter": "25ms", "loss": "2%", "corrupt": "0.2%"},
]

# ============================================================================
# TRAFFIC PATTERNS
# ============================================================================

TRAFFIC_PATTERNS: List[Dict[str, Any]] = [
    {"name": "Bulk_Transfer",      "protocol": "tcp",
     "iperf_args": ["-t", "30"], "duration": 30},
    {"name": "High_Concurrency",   "protocol": "tcp",
     "iperf_args": ["-t", "20", "-P", "32"], "duration": 20},
    {"name": "Short_Burst",        "protocol": "tcp",
     "iperf_args": ["-t", "5"], "duration": 5},
    {"name": "Small_Transfer",     "protocol": "tcp",
     "iperf_args": ["-n", "10M"], "duration": 60},
    {"name": "Reverse_Mode",       "protocol": "tcp",
     "iperf_args": ["-t", "20", "-R"], "duration": 20},
    {"name": "Bidirectional",      "protocol": "tcp",
     "iperf_args": ["-t", "20", "--bidir"], "duration": 20,
     "bidir": True},
    {"name": "UDP_Streaming_100M", "protocol": "udp",
     "iperf_args": ["-u", "-b", "100M", "-t", "20"], "duration": 20},
]

# ============================================================================
# ONLINE ACTION SPACE (5 dynamic dimensions, adjustable mid-connection)
# ============================================================================
# initcwnd is irrelevant post slow-start; cc_algo resets congestion state.
# delack_max and tcp_nodelay are carried from initial params (low impact).

ONLINE_CWND_CLAMP_OPTS = [0, 300, 1000, 2000, 5000, 10000, 50000]  # 7: finer cwnd control
ONLINE_PACING_PCT_OPTS = [0, 40, 60, 80, 90, 100, 120]             # 7: finer pacing control
ONLINE_RTO_MIN_OPTS    = [0, 25_000, 50_000, 100_000, 200_000, 500_000]  # 6: more RTO options
ONLINE_SNDBUF_OPTS     = [0, 1 << 20, 4 << 20, 16 << 20, 64 << 20]      # 5: add 1MB option
ONLINE_RCVBUF_OPTS     = [0, 1 << 20, 4 << 20, 16 << 20, 64 << 20]      # 5: add 1MB option
# Total: 7 x 7 x 6 x 5 x 5 = 7,350 actions

# ============================================================================
# STRATEGIES
# ============================================================================

ALL_STRATEGIES = [
    "Default",
    "BBR_Always",
    "MaxThroughput",
    "Conservative",
    "Delay_Adaptive",
    "Adaptive_Heuristic",
    "Online_Bandit",
    "Online_TD",
    "Online_LLM_Zero_Shot",
    "Online_LLM_ICL",
    "Online_Claude_Code",
    "Online_Sage",
    "Static_Default",
    "Static_Heuristic",
    "Static_Random",
]

DEFAULT_STRATEGIES = ["Default", "Adaptive_Heuristic"]

# ============================================================================
# TRACE-BASED ENVIRONMENTS (discovered from traces/ directory)
# ============================================================================

try:
    from trace_replay import discover_trace_environments as _discover
    TRACE_ENVIRONMENTS: List[Dict[str, Any]] = _discover()
except Exception:
    TRACE_ENVIRONMENTS = []

ALL_ENVIRONMENTS: List[Dict[str, Any]] = ENVIRONMENTS + TRACE_ENVIRONMENTS
