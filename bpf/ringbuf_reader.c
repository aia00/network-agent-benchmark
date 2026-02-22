/* SPDX-License-Identifier: GPL-2.0 */
/*
 * ringbuf_reader — reads tcp_metrics events from a pinned BPF ringbuf
 * and prints one JSON line per event to stdout.
 *
 * Build:  cc -O2 -o ringbuf_reader ringbuf_reader.c -lbpf
 * Usage:  ./ringbuf_reader /sys/fs/bpf/bench/metrics_rb
 *
 * Designed to be launched as a subprocess by ebpf_tuner.py.
 * The Python side reads lines from stdout and parses them with json.loads().
 */

#include <stdio.h>
#include <stdlib.h>
#include <signal.h>
#include <unistd.h>
#include <errno.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>

/* Must match struct tcp_metrics in sock_ops.c exactly. */
struct tcp_metrics {
    __u64 timestamp_ns;
    __u64 bytes_acked;
    __u64 bytes_received;
    __u32 srtt_us;
    __u32 snd_cwnd;
    __u32 snd_ssthresh;
    __u32 packets_out;
    __u32 retrans_out;
    __u32 total_retrans;
    __u32 lost_out;
    __u32 sacked_out;
    __u32 rate_delivered;
    __u32 rate_interval_us;
    __u32 mss_cache;
    __u32 data_segs_out;
    __u32 local_port;
    __u32 remote_port;
};

static volatile int running = 1;

static void sig_handler(int sig)
{
    (void)sig;
    running = 0;
}

static int handle_event(void *ctx, void *data, size_t data_sz)
{
    (void)ctx;
    if (data_sz < sizeof(struct tcp_metrics))
        return 0;

    const struct tcp_metrics *m = data;

    printf("{\"timestamp_ns\":%llu,"
           "\"bytes_acked\":%llu,"
           "\"bytes_received\":%llu,"
           "\"srtt_us\":%u,"
           "\"snd_cwnd\":%u,"
           "\"snd_ssthresh\":%u,"
           "\"packets_out\":%u,"
           "\"retrans_out\":%u,"
           "\"total_retrans\":%u,"
           "\"lost_out\":%u,"
           "\"sacked_out\":%u,"
           "\"rate_delivered\":%u,"
           "\"rate_interval_us\":%u,"
           "\"mss_cache\":%u,"
           "\"data_segs_out\":%u,"
           "\"local_port\":%u,"
           "\"remote_port\":%u}\n",
           (unsigned long long)m->timestamp_ns,
           (unsigned long long)m->bytes_acked,
           (unsigned long long)m->bytes_received,
           m->srtt_us, m->snd_cwnd, m->snd_ssthresh,
           m->packets_out, m->retrans_out, m->total_retrans,
           m->lost_out, m->sacked_out,
           m->rate_delivered, m->rate_interval_us,
           m->mss_cache, m->data_segs_out,
           m->local_port, m->remote_port);
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv)
{
    const char *pin_path;
    int map_fd;
    struct ring_buffer *rb = NULL;

    if (argc < 2) {
        fprintf(stderr, "Usage: %s <pinned-ringbuf-path>\n", argv[0]);
        return 1;
    }
    pin_path = argv[1];

    signal(SIGINT, sig_handler);
    signal(SIGTERM, sig_handler);

    map_fd = bpf_obj_get(pin_path);
    if (map_fd < 0) {
        perror("bpf_obj_get");
        return 1;
    }

    rb = ring_buffer__new(map_fd, handle_event, NULL, NULL);
    if (!rb) {
        fprintf(stderr, "Failed to create ring buffer\n");
        close(map_fd);
        return 1;
    }

    /* Poll with 100 ms timeout so we can check `running` flag. */
    while (running) {
        int err = ring_buffer__poll(rb, 100);
        if (err < 0 && err != -EINTR) {
            fprintf(stderr, "ring_buffer__poll error: %d\n", err);
            break;
        }
    }

    ring_buffer__free(rb);
    close(map_fd);
    return 0;
}
