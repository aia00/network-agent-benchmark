/* SPDX-License-Identifier: GPL-2.0 */
/*
 * BPF sock_ops program for per-connection TCP tuning (online variant).
 *
 * On connection establishment (ACTIVE_ESTABLISHED_CB):
 *   - Apply all 9 tuning parameters from the tune_map.
 *   - Enable per-RTT callback (RTT_CB).
 *
 * On every RTT estimation update (RTT_CB):
 *   - Re-read tune_map and apply the 7 *dynamic* parameters (all except
 *     initcwnd and cc_algo, which are harmful to change mid-connection).
 *   - Push a tcp_metrics snapshot to a BPF ringbuf for user-space
 *     consumption by the online control loop.
 *
 * The user-space agent reads metrics from the ringbuf, decides new
 * parameters, and writes them to tune_map.  The next RTT_CB picks up
 * the updated values — closing the control loop.
 *
 * Per-connection knobs applied via bpf_setsockopt():
 *   TCP_BPF_IW              1001   initial cwnd (segments)
 *   TCP_BPF_SNDCWND_CLAMP   1002   max send cwnd cap (segments)
 *   TCP_BPF_DELACK_MAX       1003   max delayed ACK (microseconds)
 *   TCP_BPF_RTO_MIN          1004   min RTO (microseconds)
 *   TCP_NODELAY              1      disable Nagle's algorithm
 *   TCP_CONGESTION           13     per-connection CC algorithm
 *   SO_SNDBUF (SOL_SOCKET)   7      per-connection send buffer size (bytes)
 *   SO_RCVBUF (SOL_SOCKET)   8      per-connection receive buffer size (bytes)
 *   SO_MAX_PACING_RATE       47     per-connection max pacing rate (bytes/sec)
 *
 * Build:   clang -O2 -target bpf -g -c sock_ops.c -o sock_ops.o
 * Load:    bpftool prog load sock_ops.o /sys/fs/bpf/bench/sockops \
 *              type sockops pinmaps /sys/fs/bpf/bench
 * Attach:  bpftool cgroup attach /sys/fs/cgroup sock_ops \
 *              pinned /sys/fs/bpf/bench/sockops
 *
 * Requires: Linux 5.8+ (for BPF_MAP_TYPE_RINGBUF).
 */

#include <linux/bpf.h>
#include <linux/in.h>    /* IPPROTO_TCP */
#include <linux/tcp.h>
#include <bpf/bpf_helpers.h>

/* BPF-exclusive TCP socket options (kernel-internal, not in UAPI) */
#ifndef TCP_BPF_IW
#define TCP_BPF_IW              1001
#endif
#ifndef TCP_BPF_SNDCWND_CLAMP
#define TCP_BPF_SNDCWND_CLAMP  1002
#endif
#ifndef TCP_BPF_DELACK_MAX
#define TCP_BPF_DELACK_MAX      1003
#endif
#ifndef TCP_BPF_RTO_MIN
#define TCP_BPF_RTO_MIN         1004
#endif

/* Standard socket options settable via bpf_setsockopt */
#ifndef TCP_NODELAY
#define TCP_NODELAY             1
#endif
#ifndef TCP_CONGESTION
#define TCP_CONGESTION          13
#endif
#ifndef SOL_SOCKET
#define SOL_SOCKET              1
#endif
#ifndef SO_SNDBUF
#define SO_SNDBUF               7
#endif
#ifndef SO_RCVBUF
#define SO_RCVBUF               8
#endif
#ifndef SO_MAX_PACING_RATE
#define SO_MAX_PACING_RATE      47
#endif

/* CC algorithm enum (maps to string in BPF code) */
#define CC_SKIP      0
#define CC_CUBIC     1
#define CC_BBR       2
#define CC_HTCP      3
#define CC_VEGAS     4
#define CC_WESTWOOD  5
#define CC_DCTCP     6

/* ------------------------------------------------------------------ */
/*  Maps                                                               */
/* ------------------------------------------------------------------ */

struct tune_params {
    __u32 initcwnd;      /* initial cwnd in segments      (0 = skip)      */
    __u32 cwnd_clamp;    /* max cwnd cap in segments      (0 = unlimited) */
    __u32 rto_min_us;    /* min RTO in microseconds       (0 = default)   */
    __u32 delack_max_us; /* max delayed ACK in µs         (0 = default)   */
    __u32 tcp_nodelay;   /* 1 = disable Nagle's algorithm (0 = default)   */
    __u32 cc_algo;       /* CC_CUBIC/BBR/HTCP/VEGAS/...   (0 = skip)      */
    __u32 sndbuf;        /* send buffer bytes             (0 = auto-tune) */
    __u32 rcvbuf;        /* receive buffer bytes          (0 = auto-tune) */
    __u32 pacing_rate;   /* max pacing rate bytes/sec     (0 = unlimited) */
};

struct {
    __uint(type, BPF_MAP_TYPE_ARRAY);
    __uint(max_entries, 1);
    __type(key, __u32);
    __type(value, struct tune_params);
} tune_map SEC(".maps");

/*
 * tcp_metrics: per-RTT snapshot pushed to user-space via ringbuf.
 * Fields are chosen for their usefulness to an online RL agent.
 */
struct tcp_metrics {
    __u64 timestamp_ns;      /* bpf_ktime_get_ns()                      */
    __u64 bytes_acked;       /* cumulative bytes ACKed                   */
    __u64 bytes_received;    /* cumulative bytes received                */
    __u32 srtt_us;           /* smoothed RTT (µs, already >> 3)         */
    __u32 snd_cwnd;          /* current send cwnd (segments)            */
    __u32 snd_ssthresh;      /* slow-start threshold                    */
    __u32 packets_out;       /* packets in flight                       */
    __u32 retrans_out;       /* retransmitted packets in flight         */
    __u32 total_retrans;     /* cumulative retransmits for connection   */
    __u32 lost_out;          /* packets declared lost                   */
    __u32 sacked_out;        /* SACKed packets                          */
    __u32 rate_delivered;    /* rate sample: packets delivered           */
    __u32 rate_interval_us;  /* rate sample: measurement interval        */
    __u32 mss_cache;         /* current MSS                              */
    __u32 data_segs_out;     /* cumulative data segments sent            */
    __u32 local_port;        /* to disambiguate connections              */
    __u32 remote_port;       /* to disambiguate connections              */
};

struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 256 * 1024);  /* 256 KB */
} metrics_rb SEC(".maps");

/* ------------------------------------------------------------------ */
/*  Helpers                                                            */
/* ------------------------------------------------------------------ */

/*
 * apply_all_params: apply all 9 tuning dimensions.
 * Called once at connection establishment (ACTIVE_ESTABLISHED_CB).
 */
static __always_inline void apply_all_params(
    struct bpf_sock_ops *skops, struct tune_params *p)
{
    if (p->initcwnd > 0)
        bpf_setsockopt(skops, IPPROTO_TCP, TCP_BPF_IW,
                       &p->initcwnd, sizeof(p->initcwnd));

    if (p->cwnd_clamp > 0)
        bpf_setsockopt(skops, IPPROTO_TCP, TCP_BPF_SNDCWND_CLAMP,
                       &p->cwnd_clamp, sizeof(p->cwnd_clamp));

    if (p->rto_min_us > 0)
        bpf_setsockopt(skops, IPPROTO_TCP, TCP_BPF_RTO_MIN,
                       &p->rto_min_us, sizeof(p->rto_min_us));

    if (p->delack_max_us > 0)
        bpf_setsockopt(skops, IPPROTO_TCP, TCP_BPF_DELACK_MAX,
                       &p->delack_max_us, sizeof(p->delack_max_us));

    if (p->tcp_nodelay > 0)
        bpf_setsockopt(skops, IPPROTO_TCP, TCP_NODELAY,
                       &p->tcp_nodelay, sizeof(p->tcp_nodelay));

    /* Per-connection congestion control algorithm */
    if (p->cc_algo > 0) {
        char cc[16] = {};
        if (p->cc_algo == CC_CUBIC)
            __builtin_memcpy(cc, "cubic", 6);
        else if (p->cc_algo == CC_BBR)
            __builtin_memcpy(cc, "bbr", 4);
        else if (p->cc_algo == CC_HTCP)
            __builtin_memcpy(cc, "htcp", 5);
        else if (p->cc_algo == CC_VEGAS)
            __builtin_memcpy(cc, "vegas", 6);
        else if (p->cc_algo == CC_WESTWOOD)
            __builtin_memcpy(cc, "westwood", 9);
        else if (p->cc_algo == CC_DCTCP)
            __builtin_memcpy(cc, "dctcp", 6);
        bpf_setsockopt(skops, IPPROTO_TCP, TCP_CONGESTION,
                       cc, sizeof(cc));
    }

    if (p->sndbuf > 0)
        bpf_setsockopt(skops, SOL_SOCKET, SO_SNDBUF,
                       &p->sndbuf, sizeof(p->sndbuf));
    if (p->rcvbuf > 0)
        bpf_setsockopt(skops, SOL_SOCKET, SO_RCVBUF,
                       &p->rcvbuf, sizeof(p->rcvbuf));
    if (p->pacing_rate > 0)
        bpf_setsockopt(skops, SOL_SOCKET, SO_MAX_PACING_RATE,
                       &p->pacing_rate, sizeof(p->pacing_rate));
}

/*
 * apply_dynamic_params: apply only the 7 dimensions safe to change
 * mid-connection.  Skips initcwnd (irrelevant post slow-start) and
 * cc_algo (resets congestion state).
 * Called on every RTT_CB.
 */
static __always_inline void apply_dynamic_params(
    struct bpf_sock_ops *skops, struct tune_params *p)
{
    if (p->cwnd_clamp > 0)
        bpf_setsockopt(skops, IPPROTO_TCP, TCP_BPF_SNDCWND_CLAMP,
                       &p->cwnd_clamp, sizeof(p->cwnd_clamp));
    if (p->rto_min_us > 0)
        bpf_setsockopt(skops, IPPROTO_TCP, TCP_BPF_RTO_MIN,
                       &p->rto_min_us, sizeof(p->rto_min_us));
    if (p->delack_max_us > 0)
        bpf_setsockopt(skops, IPPROTO_TCP, TCP_BPF_DELACK_MAX,
                       &p->delack_max_us, sizeof(p->delack_max_us));
    if (p->tcp_nodelay > 0)
        bpf_setsockopt(skops, IPPROTO_TCP, TCP_NODELAY,
                       &p->tcp_nodelay, sizeof(p->tcp_nodelay));
    if (p->sndbuf > 0)
        bpf_setsockopt(skops, SOL_SOCKET, SO_SNDBUF,
                       &p->sndbuf, sizeof(p->sndbuf));
    if (p->rcvbuf > 0)
        bpf_setsockopt(skops, SOL_SOCKET, SO_RCVBUF,
                       &p->rcvbuf, sizeof(p->rcvbuf));
    if (p->pacing_rate > 0)
        bpf_setsockopt(skops, SOL_SOCKET, SO_MAX_PACING_RATE,
                       &p->pacing_rate, sizeof(p->pacing_rate));
}

/*
 * push_metrics: snapshot TCP state and push to the ringbuf.
 * If the ringbuf is full, bpf_ringbuf_reserve returns NULL and
 * the sample is silently dropped — acceptable.
 */
static __always_inline void push_metrics(struct bpf_sock_ops *skops)
{
    struct tcp_metrics *m;

    m = bpf_ringbuf_reserve(&metrics_rb, sizeof(*m), 0);
    if (!m)
        return;

    m->timestamp_ns    = bpf_ktime_get_ns();
    m->bytes_acked     = skops->bytes_acked;
    m->bytes_received  = skops->bytes_received;
    m->srtt_us         = skops->srtt_us >> 3;
    m->snd_cwnd        = skops->snd_cwnd;
    m->snd_ssthresh    = skops->snd_ssthresh;
    m->packets_out     = skops->packets_out;
    m->retrans_out     = skops->retrans_out;
    m->total_retrans   = skops->total_retrans;
    m->lost_out        = skops->lost_out;
    m->sacked_out      = skops->sacked_out;
    m->rate_delivered   = skops->rate_delivered;
    m->rate_interval_us = skops->rate_interval_us;
    m->mss_cache       = skops->mss_cache;
    m->data_segs_out   = skops->data_segs_out;
    m->local_port      = skops->local_port;
    m->remote_port     = skops->remote_port;

    bpf_ringbuf_submit(m, 0);
}

/* ------------------------------------------------------------------ */
/*  Main handler                                                       */
/* ------------------------------------------------------------------ */

SEC("sockops")
int bench_sockops(struct bpf_sock_ops *skops)
{
    __u32 key = 0;
    struct tune_params *p;

    switch (skops->op) {

    case BPF_SOCK_OPS_ACTIVE_ESTABLISHED_CB:
        /* Outbound TCP connection established (iperf3 client).
         * Apply all 9 tuning dimensions, then enable per-RTT callback. */
        p = bpf_map_lookup_elem(&tune_map, &key);
        if (!p)
            return 1;
        apply_all_params(skops, p);

        /* Enable RTT_CB: fires on every RTT estimation update */
        bpf_sock_ops_cb_flags_set(skops,
            skops->bpf_sock_ops_cb_flags | BPF_SOCK_OPS_RTT_CB_FLAG);
        return 1;

    case BPF_SOCK_OPS_RTT_CB:
        /* Per-RTT callback: closed-loop actuator + observer.
         * 1. Re-apply dynamic params (agent may have updated tune_map).
         * 2. Push metrics snapshot to ringbuf for user-space agent. */
        p = bpf_map_lookup_elem(&tune_map, &key);
        if (p)
            apply_dynamic_params(skops, p);
        push_metrics(skops);
        return 1;

    default:
        return 1;
    }
}

char _license[] SEC("license") = "GPL";
