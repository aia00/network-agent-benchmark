# eBPF TCP Tuning Benchmark

A Linux benchmark framework that evaluates TCP tuning strategies across diverse
network environments using eBPF per-connection socket options, macvlan-based
network namespaces, and `tc` traffic shaping. Strategies range from simple
heuristics to reinforcement learning agents and LLM-based tuners.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Network Topology](#network-topology)
3. [Traffic Shaping Pipeline](#traffic-shaping-pipeline)
4. [Environment Matrix](#environment-matrix)
5. [Traffic Patterns](#traffic-patterns)
6. [eBPF Action Space](#ebpf-action-space)
7. [Strategies](#strategies)
8. [Closed-Loop Online Control](#closed-loop-online-control)
9. [Trace Replay System](#trace-replay-system)
10. [Metrics](#metrics)
11. [File Structure](#file-structure)
12. [Usage](#usage)
13. [Prerequisites](#prerequisites)

---

## Architecture Overview

```
                     ┌─────────────────────────────────┐
                     │        BenchmarkRunner           │
                     │  (benchmark.py)                  │
                     │                                  │
                     │  for env in environments:        │
                     │    for traffic in patterns:      │
                     │      for strategy in strategies: │
                     │        apply_environment(env)    │
                     │        apply_strategy(strategy)  │
                     │        run_iperf3() → metrics    │
                     └──────────┬───────────────────────┘
                                │
               ┌────────────────┼────────────────┐
               ▼                ▼                ▼
        ┌─────────────┐  ┌───────────┐  ┌──────────────┐
        │  topology.py │  │strategies │  │  trace_      │
        │  (Testbed)   │  │  .py      │  │  replay.py   │
        │              │  │           │  │              │
        │ macvlan + IFB│  │eBPF tuning│  │ TraceReplayer│
        │ tc shaping   │  │heuristics │  │ (bg thread)  │
        │ iperf3 server│  │RL agents  │  │              │
        └──────┬───────┘  └─────┬─────┘  └──────────────┘
               │                │
               ▼                ▼
        ┌─────────────┐  ┌───────────┐
        │ Linux kernel │  │bpf/       │
        │ tc qdisc     │  │sock_ops.c │
        │ (tbf+netem)  │  │           │
        └──────────────┘  └───────────┘
```

The benchmark iterates over a three-dimensional test matrix:
**Environments** (network conditions) × **Traffic Patterns** (iperf3 workloads) ×
**Strategies** (TCP tuning configurations).

Each cell in the matrix produces a set of performance metrics, with **throughput
(Gbps)** as the primary measure.

---

## Network Topology

### macvlan Bridge Mode

Two network namespaces are connected via **macvlan bridge mode** interfaces
attached to the same physical NIC. This provides:

- Isolated L3 network stacks (separate routing, sysctl, tc qdiscs)
- Kernel-level forwarding between macvlan peers (no user-space bridge)
- Inherited hardware offloads from the parent NIC (TSO, GSO, GRO)

```
  Physical Host
  ┌─────────────────────────────────────────────────────┐
  │                    Physical NIC                      │
  │                   (e.g. ens33)                       │
  │                       │                              │
  │              macvlan bridge driver                   │
  │              ┌────────┴────────┐                     │
  │              │                 │                     │
  │   ┌──────────┴──────┐  ┌──────┴──────────┐          │
  │   │  ns_bench_client│  │  ns_bench_server│          │
  │   │                 │  │                 │          │
  │   │  bench0         │  │  bench1         │          │
  │   │  192.168.10.1   │  │  192.168.10.2   │          │
  │   │       │         │  │       │         │          │
  │   │  ┌────┴────┐    │  │  ┌────┴────┐    │          │
  │   │  │ ingress │    │  │  │ ingress │    │          │
  │   │  │  qdisc  │    │  │  │  qdisc  │    │          │
  │   │  └────┬────┘    │  │  └────┬────┘    │          │
  │   │  mirred redirect│  │  mirred redirect│          │
  │   │       │         │  │       │         │          │
  │   │  ┌────▼────┐    │  │  ┌────▼────┐    │          │
  │   │  │  ifb-c  │    │  │  │  ifb-s  │    │          │
  │   │  │ tbf+    │    │  │  │ tbf+    │    │          │
  │   │  │ netem   │    │  │  │ netem   │    │          │
  │   │  └─────────┘    │  │  └─────────┘    │          │
  │   │                 │  │                 │          │
  │   │  iperf3 client  │  │  iperf3 server  │          │
  │   └─────────────────┘  └─────────────────┘          │
  └─────────────────────────────────────────────────────┘
```

### Why IFB (Intermediate Functional Block)?

macvlan bridge mode can **fast-path** locally-forwarded frames, bypassing
the egress `tc` qdisc on the sending macvlan interface. This means that
when the iperf3 server sends data back in reverse mode (`-R`), the tc
shaping on the server's macvlan egress has no effect.

The solution is **IFB ingress shaping**:

1. An `ingress` qdisc is added to each macvlan interface
2. A `tc filter` with `mirred egress redirect` forwards all ingress traffic
   to an IFB device (`ifb-c` in client NS, `ifb-s` in server NS)
3. All `tc` shaping (tbf rate limiter + netem impairments) is applied on the
   IFB device's egress, which the kernel always processes

This guarantees symmetric shaping for both forward and reverse traffic,
regardless of macvlan's internal forwarding optimizations.

### Topology Constants

| Constant       | Value              |
|----------------|--------------------|
| `CLIENT_NS`    | `ns_bench_client`  |
| `SERVER_NS`    | `ns_bench_server`  |
| `CLIENT_MV`    | `bench0`           |
| `SERVER_MV`    | `bench1`           |
| `CLIENT_IP`    | `192.168.10.1`     |
| `SERVER_IP`    | `192.168.10.2`     |
| `SUBNET_MASK`  | `/24`              |
| `IPERF_PORT`   | `5201`             |

---

## Traffic Shaping Pipeline

Each side (client and server) has a two-stage tc qdisc hierarchy on its IFB device:

```
  IFB egress
    │
    ├── root (handle 1:)  →  TBF (Token Bucket Filter)
    │                          rate:    link speed cap
    │                          burst:   token bucket size
    │                          latency: max queue delay
    │
    └── child (handle 10:) →  netem (Network Emulator)
                                delay:   one-way latency
                                jitter:  delay variation
                                loss:    random packet drop %
                                corrupt: bit-flip corruption %
```

**Delay/jitter/loss are halved per side** so that round-trip totals match the
configured environment values (netem delay is additive when applied on both
endpoints). Rate limiting is applied identically on both sides.

### Key Linux Networking Concepts

| Term | Description |
|------|-------------|
| **tc** | Traffic Control — Linux subsystem for queuing, shaping, and scheduling packets |
| **qdisc** | Queuing discipline — algorithm that decides packet scheduling order and rate |
| **tbf** | Token Bucket Filter — rate limiter that passes packets up to a configured bandwidth |
| **netem** | Network Emulator — adds artificial delay, jitter, packet loss, and corruption |
| **macvlan** | Virtual MAC-layer interface that shares a physical NIC's link layer |
| **IFB** | Intermediate Functional Block — virtual device that converts ingress to egress for tc processing |
| **ingress qdisc** | Special qdisc that captures incoming packets for filtering/redirecting |
| **mirred** | tc action that mirrors or redirects packets to another device |

---

## Environment Matrix

### Static Environments (18)

Fixed tc parameters applied for the duration of each test.

| # | Environment | Rate | Delay | Jitter | Loss | Corrupt | Scenario |
|---|-------------|------|-------|--------|------|---------|----------|
| 1 | Ideal_LAN | 1 Gbps | 0 ms | 0 ms | 0% | 0% | Local network, no impairment |
| 2 | Datacenter_East_West | 10 Gbps | 0.1 ms | 0.01 ms | 0% | 0% | Intra-DC East-West traffic |
| 3 | Campus_Wired | 500 Mbps | 2 ms | 0.5 ms | 0.01% | 0% | Wired campus LAN |
| 4 | Office_VPN | 50 Mbps | 40 ms | 5 ms | 0.5% | 0% | VPN overlay network |
| 5 | Campus_Congested | 100 Mbps | 20 ms | 10 ms | 1% | 0% | Congested campus WiFi |
| 6 | Home_DSL | 10 Mbps | 30 ms | 3 ms | 0.1% | 0% | Consumer DSL connection |
| 7 | CoffeeShop_WiFi | 20 Mbps | 80 ms | 20 ms | 2% | 0.1% | Shared public WiFi |
| 8 | Lossy_Wireless | 50 Mbps | 10 ms | 5 ms | 3% | 0.5% | Impaired wireless link |
| 9 | 4G_Mobile | 30 Mbps | 50 ms | 15 ms | 1.5% | 0% | 4G LTE cellular |
| 10 | 3G_Mobile | 2 Mbps | 150 ms | 30 ms | 3% | 0% | 3G HSPA cellular |
| 11 | Transcontinental | 1 Gbps | 120 ms | 2 ms | 0.05% | 0% | Cross-continent fiber |
| 12 | Submarine_Cable | 1 Gbps | 200 ms | 1 ms | 0.01% | 0% | Subsea cable link |
| 13 | Satellite_Link | 50 Mbps | 600 ms | 5 ms | 0.1% | 0% | GEO satellite (high RTT) |
| 14 | Heavy_Packet_Loss | 1 Gbps | 5 ms | 1 ms | 5% | 0% | High-speed with 5% loss |
| 15 | Extreme_Jitter | 100 Mbps | 50 ms | 40 ms | 0.5% | 0% | Severe jitter variation |
| 16 | Bufferbloat_Scenario | 5 Mbps | 10 ms | 2 ms | 0% | 0% | Excessive queuing (2s tbf_latency) |
| 17 | Degraded_Fiber | 500 Mbps | 8 ms | 1 ms | 0.2% | 0.1% | Aging fiber with errors |
| 18 | Rural_WISP | 5 Mbps | 60 ms | 25 ms | 2% | 0.2% | Rural wireless ISP |

### Trace Replay Environments (~37)

Dynamic environments where tc parameters change every second according to
real-world or synthetic network measurements. Discovered automatically from
the `traces/` directory.

**Sources:**

| Source | Count | Throughput Range | Description |
|--------|-------|------------------|-------------|
| **ERRANT** | 8 | 0.5–50 Mbps | Mobile network profiles (Telenor 3G/4G, GeoSat, StarLink LEO) sampled from KDE models |
| **WetLinks** | 10 | 5–380 Mbps | Starlink satellite measurements from Enschede/Osnabruck |
| **Confiwent** | 12 | 0.1–20 Mbps | Pensieve bandwidth traces (3G HSDPA, FCC broadband, Puffer, Oboe) |
| **5G (uccmisl)** | ~6 | 10–300 Mbps | Irish 5G sub-6GHz dataset (static/driving scenarios) |
| **Synthetic** | 7 | 500 Mbps–10 Gbps | Stochastic models (OU process + Markov blockage) |

Synthetic traces fill the gap between real-world datasets (max ~400 Mbps)
and the static high-bandwidth environments (up to 10 Gbps):

| Synthetic Profile | Avg Rate | Model |
|-------------------|----------|-------|
| 5G_mmWave_Stationary | ~2 Gbps | OU, no blockage |
| 5G_mmWave_Pedestrian | ~1.3 Gbps | OU + Markov blockage (p_block=0.05, p_recover=0.30) |
| 5G_mmWave_Vehicle | ~0.9 Gbps | OU + Markov blockage (p_block=0.08, p_recover=0.25) |
| Datacenter_10G | ~8 Gbps | OU, micro-congestion bursts |
| WAN_Fiber_1G | ~0.8 Gbps | OU, moderate congestion |
| WAN_Fiber_10G | ~5.7 Gbps | OU, shared backbone |
| Campus_WiFi6E | ~1 Gbps | OU, moderate interference |

---

## Traffic Patterns

| Pattern | Protocol | Duration | iperf3 Args | Purpose |
|---------|----------|----------|-------------|---------|
| Bulk_Transfer | TCP | 30s | `-t 30` | Sustained single-flow throughput |
| High_Concurrency | TCP | 20s | `-t 20 -P 32` | 32 parallel flows (aggregate) |
| Short_Burst | TCP | 5s | `-t 5` | Short transfer (slow-start sensitivity) |
| Small_Transfer | TCP | varies | `-n 10M` | Finite 10 MB transfer — tests initcwnd/slow-start impact |
| Reverse_Mode | TCP | 20s | `-t 20 -R` | Server→client direction |
| Bidirectional | TCP | 20s | `-t 20 --bidir` | Simultaneous send+receive — tests buffer/cwnd competition |
| UDP_Streaming_100M | UDP | 20s | `-u -b 100M -t 20` | High-rate UDP streaming |

---

## eBPF Action Space

All TCP tuning is performed **per-connection** via a BPF `sock_ops` program
attached to the root cgroup. The program intercepts `BPF_SOCK_OPS_ACTIVE_ESTABLISHED_CB`
(outbound TCP connection establishment) and calls `bpf_setsockopt()` with
parameters read from a BPF array map.

### Architecture

```
  Python (strategies.py)
       │
       ▼  struct.pack("<IIIIIIIII", ...)
  bpftool map update  →  tune_map (BPF_MAP_TYPE_ARRAY, 1 entry, 36 bytes)
                              │
                              ▼  bpf_map_lookup_elem()
                     sock_ops.c :: bench_sockops()
                              │
                              ▼  bpf_setsockopt() × 9 dimensions
                     per-TCP-connection kernel state
```

### 5 Tuning Dimensions (Online Action Space)

Parameters safe to change mid-connection. Configured in `config.py`.

| # | Dimension | Options | Socket Option | Description |
|---|-----------|---------|---------------|-------------|
| 1 | `cwnd_clamp` | 0, 300, 1000, 2000, 5000, 10000, 50000 (7) | `TCP_BPF_SNDCWND_CLAMP` | Max cwnd cap (supports high BDP) |
| 2 | `pacing_pct` | 0, 40, 60, 80, 90, 100, 120 (7) | `SO_MAX_PACING_RATE` | Max pacing rate as % of link rate |
| 3 | `rto_min` | 0, 25ms, 50ms, 100ms, 200ms, 500ms (6) | `TCP_BPF_RTO_MIN` | Min retransmission timeout |
| 4 | `sndbuf` | 0, 1MB, 4MB, 16MB, 64MB (5) | `SO_SNDBUF` | Send buffer size (0 = auto) |
| 5 | `rcvbuf` | 0, 1MB, 4MB, 16MB, 64MB (5) | `SO_RCVBUF` | Receive buffer size (0 = auto) |

**Total discrete actions:** 7 × 7 × 6 × 5 × 5 = **7,350**

**Excluded from online adjustment:**
- `initcwnd` — irrelevant after slow-start completes
- `cc_algo` — changing CC mid-connection resets congestion state
- `delack_max`, `tcp_nodelay` — low-impact, carried from initial params

### Pacing Rate Resolution

`pacing_pct` is stored as a percentage and converted to an absolute bytes/sec
value at apply time using the environment's link rate:

```python
pacing_rate = int(env_rate_bps * pacing_pct / 800) if pacing_pct > 0 else 0
```

The division by 800 converts from bits/sec to bytes/sec (÷8) and applies the
percentage (÷100).

### BPF Map Structure

```c
struct tune_params {    // 9 × __u32 = 36 bytes, little-endian
    __u32 initcwnd;
    __u32 cwnd_clamp;
    __u32 rto_min_us;
    __u32 delack_max_us;
    __u32 tcp_nodelay;
    __u32 cc_algo;       // 0=skip, 1=cubic, 2=bbr, 3=htcp, 4=vegas, 5=westwood, 6=dctcp
    __u32 sndbuf;
    __u32 rcvbuf;
    __u32 pacing_rate;
};
```

### Fixed Baseline (Non-eBPF)

Before each test, these system-wide settings are applied:

- **sysctl buffer ceilings:** `rmem_max = wmem_max = 128 MB` (so eBPF per-socket
  values are not capped)
- **TCP kernel modules:** `tcp_bbr`, `tcp_htcp`, `tcp_vegas`, `tcp_westwood`,
  `tcp_dctcp` are loaded via `modprobe`
- **NIC offloads:** TSO, GSO, GRO always enabled
- **System CC default:** `cubic` (eBPF overrides per-connection)

---

## Strategies

### Heuristic Strategies (6)

| Strategy | CC | Key Parameters | Description |
|----------|----|----------------|-------------|
| **Default** | cubic | All defaults | Baseline — kernel auto-tuning with cubic CC |
| **BBR_Always** | bbr | initcwnd=20 | BBR for all environments, slightly larger initial window |
| **MaxThroughput** | bbr | sndbuf=16MB, rcvbuf=16MB, initcwnd=64, rto_min=50ms, delack_max=25ms, nodelay=1 | Maximum throughput attempt — large buffers, fast retransmit |
| **Conservative** | cubic | initcwnd=10, cwnd_clamp=200, pacing_pct=100 | Cautious — small cwnd cap, link-rate pacing to avoid bursts |
| **Delay_Adaptive** | varies | Adapts by delay bracket (low/med/high) | Switches CC and buffer sizes based on environment RTT |
| **Adaptive_Heuristic** | varies | Adapts all 9 dimensions | Rule-based adaptation: CC, buffers, cwnd, RTO, pacing based on rate/delay/loss |

**Adaptive_Heuristic decision logic (simplified):**
- CC: BBR if delay ≥ 50ms or loss ≥ 1%, else cubic for clean LANs
- sndbuf/rcvbuf: 16MB for delay ≥ 100ms, 4MB for delay ≥ 20ms, auto otherwise
- initcwnd: 64 for high BDP, 40 for medium, 20 for low
- cwnd_clamp: 200 for lossy/slow links, 500 for medium loss, unlimited otherwise
- rto_min: 50ms for low-delay, 100ms for medium, default for high-delay
- tcp_nodelay: enabled when delay < 50ms and loss < 0.5%
- pacing: 100% for non-BBR CCs on lossy links

### Online Strategies (3 — closed-loop per-RTT control)

| Strategy | Type | Algorithm | State | Exploration |
|----------|------|-----------|-------|-------------|
| **Online_Bandit** | Contextual bandit | Epsilon-greedy Q-table | Discretized 10-dim TCP features | ε=0.3 → 0.05, decay 0.999/step |
| **Online_TD** | TD(0) Q-learning | Linear function approximation | 10 continuous features | ε=0.3 → 0.05, decay 0.999/step |
| **Online_LLM** | LLM-based | Ollama API (batched) | Aggregated metrics summary | N/A (LLM decides) |

Unlike static and RL strategies which set parameters once at connection start,
online strategies **adjust parameters every RTT** using a BPF ringbuf-based
feedback loop. See [Closed-Loop Online Control](#closed-loop-online-control)
for architecture details.

**Online_LLM:** Batched LLM inference via Ollama. Collects N RTT samples
(default 10), summarizes metrics (avg RTT, throughput, loss), and calls the
LLM for a tuning decision. Between LLM calls, the previous action is reused.

For large models (30B+), use `--time-scale` to slow down trace replay:
```bash
# 10x slower trace replay for 30B model
sudo python3 run.py --time-scale 0.1 --strategies Online_LLM
```

Configured via environment variables:
- `OLLAMA_URL`: API endpoint (default: `http://localhost:11434`)
- `OLLAMA_MODEL`: Model name (default: `llama3`)
- `OLLAMA_TIMEOUT`: Request timeout in seconds (default: 60)
- `ONLINE_LLM_BATCH`: RTT samples per LLM call (default: 10)

### Static Baseline Strategies (3)

These strategies select a fixed action at connection start and hold it
throughout the connection. Useful for comparing online agents against
static baselines using the same action space.

| Strategy | Algorithm | Description |
|----------|-----------|-------------|
| **Static_Default** | Fixed default | Uses the conservative default action from the online action space |
| **Static_Heuristic** | One-shot heuristic | Selects action once using Adaptive_Heuristic logic, then holds fixed |
| **Static_Random** | Random selection | Randomly selects an action from the 7,350-action space at init |

---

## Closed-Loop Online Control

Online strategies use a per-RTT feedback loop that observes TCP state from the
kernel and adjusts tuning parameters dynamically during a connection.

### Architecture

```
  KERNEL                                    USER SPACE

  iperf3 (Popen, non-blocking)
    │ TCP connections
    ▼
  BPF sock_ops (sock_ops.c)
    │
    ├── ACTIVE_ESTABLISHED_CB:
    │     read tune_map → apply ALL 9 params
    │     enable BPF_SOCK_OPS_RTT_CB_FLAG
    │
    └── RTT_CB (fires every RTT):
          1. Re-read tune_map → apply DYNAMIC params (7 of 9)
          2. Read tcp_sock fields → push tcp_metrics to ringbuf
                    │
                    ▼  metrics_rb (BPF_MAP_TYPE_RINGBUF, 256 KB)
                    │
            ringbuf_reader (C program, bpf/ringbuf_reader.c)
              ring_buffer__poll() → JSON line to stdout
                    │
                    ▼  pipe (Popen.stdout)
            Python control thread (benchmark.py :: _online_control_loop):
              json.loads(line) → OnlineMetrics
              agent.on_metrics(m) → OnlineParams
              bpftool map update → tune_map
                    │
                    ▼  tune_map updated
            (next RTT_CB picks up new params)
```

### Online Action Space (5 dimensions, 7,350 actions)

Only parameters safe to change mid-connection are included. Configured in `config.py`.

| # | Dimension | Options | Description |
|---|-----------|---------|-------------|
| 1 | `cwnd_clamp` | 0, 300, 1000, 2000, 5000, 10000, 50000 (7) | Max cwnd cap (supports high BDP) |
| 2 | `pacing_pct` | 0, 40, 60, 80, 90, 100, 120 (7) | Max pacing rate as % of link rate (allows burst) |
| 3 | `rto_min` | 0, 25ms, 50ms, 100ms, 200ms, 500ms (6) | Min retransmission timeout (supports high latency) |
| 4 | `sndbuf` | 0, 1MB, 4MB, 16MB, 64MB (5) | Send buffer size |
| 5 | `rcvbuf` | 0, 1MB, 4MB, 16MB, 64MB (5) | Receive buffer size |

**Total:** 7 × 7 × 6 × 5 × 5 = **7,350 discrete actions**

**Excluded from online adjustment:**
- `initcwnd` — irrelevant after slow-start completes
- `cc_algo` — changing CC mid-connection resets congestion state
- `delack_max`, `tcp_nodelay` — low-impact, carried from initial params

### Observation Vector (10 features)

| # | Feature | Description |
|---|---------|-------------|
| 0 | `srtt_norm` | Smoothed RTT, log-normalized |
| 1 | `cwnd_norm` | log(cwnd) / 15 |
| 2 | `slow_start` | 1 if cwnd < ssthresh, else 0 |
| 3 | `pipe_util` | packets_out / max(cwnd, 1) |
| 4 | `loss_rate` | lost_out / max(packets_out, 1) |
| 5 | `cum_loss` | total_retrans / max(data_segs_out, 1) |
| 6 | `delivery_rate` | Normalized delivery rate (fraction of link rate) |
| 7 | `delta_throughput` | Throughput change from previous sample |
| 8 | `sacked_ratio` | sacked_out / max(packets_out, 1) |
| 9 | `lost_ratio` | retrans_out / max(packets_out, 1) |

### Reward Signal

```
reward = throughput_fraction - 0.5 × delta_retransmits
```

Where `throughput_fraction` is the instantaneous delivery rate as a fraction
of the configured link rate, and `delta_retransmits` is the increase in
`total_retrans` since the previous sample.

### BPF Metrics (tcp_metrics struct)

The BPF program pushes a 96-byte struct per RTT event:

| Field | Type | Source |
|-------|------|--------|
| `timestamp_ns` | u64 | `bpf_ktime_get_ns()` |
| `bytes_acked` | u64 | `skops->bytes_acked` |
| `bytes_received` | u64 | `skops->bytes_received` |
| `srtt_us` | u32 | `skops->srtt_us >> 3` |
| `snd_cwnd` | u32 | `skops->snd_cwnd` |
| `snd_ssthresh` | u32 | `skops->snd_ssthresh` |
| `packets_out` | u32 | `skops->packets_out` |
| `retrans_out` | u32 | `skops->retrans_out` |
| `total_retrans` | u32 | `skops->total_retrans` |
| `lost_out` | u32 | `skops->lost_out` |
| `sacked_out` | u32 | `skops->sacked_out` |
| `rate_delivered` | u32 | `skops->rate_delivered` |
| `rate_interval_us` | u32 | `skops->rate_interval_us` |
| `mss_cache` | u32 | `skops->mss_cache` |
| `data_segs_out` | u32 | `skops->data_segs_out` |
| `local_port` | u32 | `skops->local_port` |
| `remote_port` | u32 | `skops->remote_port` |

### Ringbuf Reader

`bpf/ringbuf_reader.c` is a small C program that:
1. Opens the pinned ringbuf map at `/sys/fs/bpf/bench/metrics_rb`
2. Polls with `ring_buffer__poll()` (100ms timeout)
3. Prints each event as a JSON line to stdout
4. Handles SIGINT/SIGTERM for clean shutdown

**Build requirements:** `libbpf-dev`, a C compiler (gcc/cc), and Linux 5.8+.

### Design Decisions

- **initcwnd and cc_algo are NOT changed mid-connection.** initcwnd is
  irrelevant after slow-start; CC algorithm changes reset congestion state.
- **bpftool map update latency (~5ms)** is acceptable for this prototype.
  A future optimization could use ctypes and the `bpf()` syscall directly.
- **Ringbuf overflow is benign.** `bpf_ringbuf_reserve()` returns NULL when
  full; the sample is silently dropped.
- **Static strategies are unaffected.** RTT_CB re-applies the same unchanging
  parameters from tune_map (effectively a no-op). The ringbuf emits events but
  no reader consumes them.

---

## Trace Replay System

### Trace Format

Traces are stored as `.jsonl.gz` files (gzip-compressed JSON Lines):

```json
{"t": 0.0, "rate_kbps": 15234.5, "delay_ms": 42.0, "jitter_ms": 4.0, "loss_pct": 0.4}
{"t": 1.0, "rate_kbps": 14890.2, "delay_ms": 45.0, "jitter_ms": 3.5, "loss_pct": 0.3}
...
```

Each trace has a `.meta.json` sidecar with statistics and source metadata.

### TraceReplayer

A background daemon thread that dynamically updates tc parameters during a
test by calling `tc qdisc change` at each time step:

1. Initial tc qdisc tree (tbf + netem) is set up from the first trace point
2. Two TraceReplayer threads are started (one per namespace, on IFB devices)
3. Each thread walks through trace points by elapsed time
4. At each step, it issues `tc qdisc change` for both TBF (rate) and netem (delay/loss)
5. If the test runs longer than the trace, the trace loops from the beginning

Impairments are halved per side (same as static environments) so round-trip
totals match trace values.

### Trace Converters

| Module | Source | Method |
|--------|--------|--------|
| `converters/errant_conv.py` | ERRANT mobile profiles | KDE sampling from `models.pickle` (requires scipy, pandas) |
| `converters/wetlinks_conv.py` | WetLinks Starlink | CSV parsing of preprocessed measurements |
| `converters/confiwent_conv.py` | Pensieve/Confiwent | Tab-delimited throughput files with fixed delay/loss defaults |
| `converters/fiveg_conv.py` | uccmisl 5G dataset | CSV parsing with auto-detection of bitrate units |
| `converters/synthetic_conv.py` | Generated locally | Ornstein-Uhlenbeck process + two-state Markov blockage model |

### Downloading Traces

```bash
python3 fetch_traces.py --all              # all five sources
python3 fetch_traces.py --errant           # ERRANT mobile profiles only
python3 fetch_traces.py --wetlinks         # WetLinks Starlink only
python3 fetch_traces.py --confiwent        # Confiwent/Pensieve only
python3 fetch_traces.py --fiveg            # uccmisl 5G sub-6GHz traces
python3 fetch_traces.py --synthetic        # Synthetic high-throughput (no download)
python3 fetch_traces.py --all --force      # re-download and reconvert
```

Traces are cached in `.trace_cache/` and converted to `traces/`.

---

## Metrics

### Primary Metrics

| Metric | Field | Source | Description |
|--------|-------|--------|-------------|
| **Throughput** | `throughput_gbps` | `end.sum_sent.bits_per_second` | Raw throughput in Gbps |
| **Goodput** | `goodput_gbps` | `bytes_transferred * 8 / fct` | Effective throughput excluding retransmissions |
| **FCT** | `fct_seconds` | `end.sum_sent.seconds` | Flow Completion Time — total transfer duration |
| **TTFB** | `ttfb_ms` | `intervals[0].sum.end * 1000` | Time To First Byte — first data arrival |
| **Avg RTT** | `avg_rtt_ms` | `end.streams[].sender.mean_rtt` | Average RTT during transfer (iperf3 3.9+) |
| **Bytes** | `bytes_transferred` | `end.sum_sent.bytes` | Total bytes successfully transferred |

### Secondary Metrics

| Metric | Field | Source | Description |
|--------|-------|--------|-------------|
| **Retransmits** | `retransmits` | `end.sum_sent.retransmits` (TCP) | Number of retransmitted segments |
| **CPU** | `cpu_pct` | `end.cpu_utilization_percent.host_total` | Host CPU usage during the test |
| **Jitter** | `jitter_ms` | `end.sum.jitter_ms` (UDP) | Inter-packet delay variation |
| **Packet Loss** | `lost_pct` | `end.sum.lost_percent` (UDP) | Percentage of lost packets |

### Metric Selection by Traffic Pattern

| Pattern | Primary Metrics | Rationale |
|---------|-----------------|-----------|
| Bulk_Transfer | goodput, throughput | Large file transfer efficiency |
| High_Concurrency | goodput, retransmits | Multi-flow fairness and stability |
| Short_Burst | fct_seconds, ttfb_ms | Short transfer completion time matters most |
| Small_Transfer | fct_seconds, ttfb_ms | 10MB transfer — FCT is the key metric |
| UDP_Streaming | throughput, lost_pct, jitter_ms | Streaming QoS metrics |

**Scoring:** The benchmark counts **wins** — each environment × traffic pattern
combination awards one win to the strategy with the highest throughput.

---

## File Structure

```
network/
├── run.py                  # CLI entry point
├── config.py               # Constants, environment matrix, traffic patterns, strategy list
├── topology.py             # Testbed: namespaces, macvlan, IFB, tc, iperf3 server
├── benchmark.py            # BenchmarkRunner: test matrix, iperf3 execution, online control loop, CSV/HTML export
├── strategies.py           # 6 heuristics + 3 online + 3 static agents, eBPF dispatch
├── ebpf_tuner.py           # BPF compilation, loading, map updates, ringbuf reader launch
├── trace_replay.py         # Trace I/O, environment discovery, TraceReplayer thread
├── helpers.py              # Utility functions (logging, run_cmd, parse_rate, etc.)
├── fetch_traces.py         # Download + convert trace datasets
├── test_stability.py       # 404 unit tests (including online agent tests)
│
├── bpf/
│   ├── sock_ops.c          # BPF sock_ops program (per-connection TCP tuning + RTT_CB + ringbuf)
│   └── ringbuf_reader.c    # C program: polls BPF ringbuf, outputs JSON lines to stdout
│
├── converters/
│   ├── __init__.py
│   ├── common.py           # Shared utilities (compute_trace_stats, select_representative)
│   ├── errant_conv.py      # ERRANT mobile KDE profiles → unified traces
│   ├── wetlinks_conv.py    # WetLinks Starlink measurements → unified traces
│   ├── confiwent_conv.py   # Pensieve/Confiwent bandwidth → unified traces
│   ├── fiveg_conv.py       # uccmisl 5G sub-6GHz → unified traces
│   └── synthetic_conv.py   # Synthetic high-throughput generator (OU + Markov)
│
├── traces/                 # Converted trace files (.jsonl.gz + .meta.json)
│   ├── errant/
│   ├── wetlinks/
│   ├── confiwent/
│   ├── fiveg/
│   └── synthetic/
│
└── output/                 # Benchmark run outputs
    └── run_YYYYMMDD_HHMMSS/
        ├── results.csv         # All metrics in CSV format
        ├── report.html         # Interactive HTML report
        ├── online_*.json       # Online agent state (Q-tables, weights)
        └── timeseries_*.jsonl  # Per-RTT timeseries for online strategies
```

---

## Usage

Each axis of the test matrix can be controlled independently:

```bash
--envs        all | static | traces | Name1 Name2 ...
--patterns    all | Name1 Name2 ...
--strategies  all | Name1 Name2 ...
--quick       shorthand for 6 envs x 2 patterns (smoke test)
```

### Examples

```bash
# Full benchmark (all envs × all patterns × 2 default strategies)
sudo python3 run.py

# Quick smoke test (6 envs × 2 patterns)
sudo python3 run.py --quick

# All traffic patterns on a few environments
sudo python3 run.py --envs Ideal_LAN Home_DSL Satellite_Link

# Static environments only, all patterns, all strategies
sudo python3 run.py --envs static --strategies all

# Trace environments only
sudo python3 run.py --envs traces

# Specific patterns on specific envs
sudo python3 run.py --envs Ideal_LAN 4G_Mobile --patterns Bulk_Transfer Small_Transfer Bidirectional

# All strategies on one env and one pattern (strategy comparison)
sudo python3 run.py --envs Satellite_Link --patterns Bulk_Transfer --strategies all

# Static baseline strategies (same action space as online, but fixed)
sudo python3 run.py --strategies Static_Default Static_Heuristic Static_Random

# Online strategies (closed-loop per-RTT control)
sudo python3 run.py --envs Ideal_LAN --patterns Bulk_Transfer --strategies Online_Bandit Online_TD Default

# Compare online vs static strategies
sudo python3 run.py --envs Ideal_LAN CoffeeShop_WiFi --patterns Bulk_Transfer --strategies Online_Bandit Adaptive_Heuristic Default

# Online LLM strategy (requires Ollama running locally)
# Start Ollama: ollama serve
# Pull model: ollama pull llama3
sudo python3 run.py --envs Ideal_LAN --patterns Bulk_Transfer --strategies Online_LLM Default

# Online LLM with 30B model (use time-scale to slow trace replay)
# Pull large model: ollama pull qwen2.5:32b
OLLAMA_MODEL=qwen2.5:32b sudo -E python3 run.py --time-scale 0.1 --strategies Online_LLM

# Online LLM with custom batch size (more frequent decisions)
OLLAMA_MODEL=llama3 ONLINE_LLM_BATCH=5 sudo -E python3 run.py --time-scale 0.05 --strategies Online_LLM

# Specify physical interface
sudo python3 run.py --phy-iface ens33
```

### Running Tests

```bash
python3 test_stability.py        # Run all tests
python3 test_stability.py -v     # Verbose output
```

---

## Prerequisites

| Requirement | Version | Purpose |
|-------------|---------|---------|
| Linux kernel | 5.8+ | BPF sock_ops, cgroup2, macvlan, IFB, BPF ringbuf (online strategies) |
| libbpf-dev | any | Ringbuf reader compilation (online strategies only) |
| Python | 3.8+ | Benchmark framework |
| iperf3 | any | Traffic generation and measurement |
| iproute2 (tc, ip) | any | Traffic control and namespace management |
| ethtool | any | NIC offload configuration |
| clang | 15+ | BPF program compilation |
| bpftool | any | BPF program loading and map management |
| git | any | Downloading trace datasets |
| scipy + pandas | any | ERRANT converter only (optional) |

The benchmark requires **root privileges** (`sudo`) for namespace creation,
tc qdisc manipulation, and BPF program loading.
