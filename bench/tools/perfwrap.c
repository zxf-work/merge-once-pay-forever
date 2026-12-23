// perfwrap: run a child command under user-space hardware counters and print one JSON line.
//   perfwrap [-o out.json] [--] cmd args...
// Counters (same set as bench/cpp/perfctr.h): cycles, instructions, L1D read misses, LLC read misses (generic
// cache-misses where the core PMU has no LL event, e.g. AMD Zen), dTLB load misses. They are opened on the child
// (pid = child, enable_on_exec, inherit = 1 so every thread/process it creates is counted) before it execs, so the
// numbers cover the whole child (loading, merge, export). No `perf` binary is needed; perf_event_paranoid <= 2 is.
// Events that fail to open are omitted; if none open, the child still runs and the JSON says "ok": false.
// Each event is its own fd (inherit with PERF_FORMAT_GROUP reads is refused by older kernels); values are scaled by
// time_enabled / time_running. Exit status = the child's. JSON goes to stderr (or -o file) so the child's stdout is
// untouched. Build: gcc -O2 -o perfwrap bench/tools/perfwrap.c
#define _GNU_SOURCE
#include <errno.h>
#include <linux/perf_event.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static long peo(struct perf_event_attr* a, pid_t pid, int cpu, int group, unsigned long flags) {
    return syscall(__NR_perf_event_open, a, pid, cpu, group, flags);
}
#define CC(id, op, res) ((uint64_t)(id) | ((uint64_t)(op) << 8) | ((uint64_t)(res) << 16))
struct ev { const char* name; uint32_t type; uint64_t config; const char* alt_name; uint32_t alt_type; uint64_t alt_config; };
static struct ev EVS[] = {
    {"cycles", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, 0, 0, 0},
    {"instructions", PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS, 0, 0, 0},
    {"l1d_read_miss", PERF_TYPE_HW_CACHE, CC(PERF_COUNT_HW_CACHE_L1D, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS), 0, 0, 0},
    {"llc_read_miss", PERF_TYPE_HW_CACHE, CC(PERF_COUNT_HW_CACHE_LL, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS),
     "cache_misses_generic", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_MISSES},
    {"dtlb_load_miss", PERF_TYPE_HW_CACHE, CC(PERF_COUNT_HW_CACHE_DTLB, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS), 0, 0, 0},
};
#define NEV (int)(sizeof(EVS) / sizeof(EVS[0]))

static double now_s(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

int main(int argc, char** argv) {
    const char* out = NULL;
    int i = 1;
    for (; i < argc; ++i) {
        if (!strcmp(argv[i], "-o") && i + 1 < argc) { out = argv[++i]; continue; }
        if (!strcmp(argv[i], "--")) { ++i; break; }
        break;
    }
    if (i >= argc) { fprintf(stderr, "usage: perfwrap [-o out.json] [--] cmd args...\n"); return 2; }
    char** cmd = argv + i;
    // the child waits on a pipe until the counters are attached, then execs (enable_on_exec starts them)
    int go[2];
    if (pipe(go) != 0) { perror("pipe"); return 2; }
    double t0 = now_s();
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); return 2; }
    if (pid == 0) {
        char c;
        close(go[1]);
        if (read(go[0], &c, 1) < 0) _exit(127);
        close(go[0]);
        execvp(cmd[0], cmd);
        fprintf(stderr, "perfwrap: exec %s: %s\n", cmd[0], strerror(errno));
        _exit(127);
    }
    close(go[0]);
    int fds[NEV];
    const char* names[NEV];
    char err[256] = "";
    int nopen = 0;
    for (int k = 0; k < NEV; ++k) {
        struct perf_event_attr a;
        memset(&a, 0, sizeof(a));
        a.size = sizeof(a);
        a.type = EVS[k].type;
        a.config = EVS[k].config;
        a.disabled = 1;
        a.enable_on_exec = 1;
        a.inherit = 1;
        a.exclude_kernel = 1;
        a.exclude_hv = 1;
        a.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
        long fd = peo(&a, pid, -1, -1, 0);
        names[k] = EVS[k].name;
        if (fd < 0 && EVS[k].alt_name) {
            a.type = EVS[k].alt_type;
            a.config = EVS[k].alt_config;
            fd = peo(&a, pid, -1, -1, 0);
            names[k] = EVS[k].alt_name;
        }
        if (fd < 0 && !err[0]) snprintf(err, sizeof(err), "%s: %s", EVS[k].name, strerror(errno));
        fds[k] = (int)fd;
        if (fd >= 0) nopen++;
    }
    if (write(go[1], "x", 1) < 0) perror("perfwrap: release child");
    close(go[1]);
    int st = 0;
    struct rusage ru;
    while (wait4(pid, &st, 0, &ru) < 0) {
        if (errno != EINTR) { perror("wait4"); break; }
    }
    double wall = now_s() - t0;
    FILE* f = out ? fopen(out, "w") : stderr;
    if (!f) f = stderr;
    fprintf(f, "{\"perfwrap\": 1, \"ok\": %s, \"wall_s\": %.4f, \"cpu_s\": %.4f, \"peak_rss_mb\": %.1f, \"exit\": %d",
            nopen ? "true" : "false", wall, ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6 + ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6,
            ru.ru_maxrss / 1024.0, WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st));
    if (err[0]) fprintf(f, ", \"error\": \"%s\"", err);
    for (int k = 0; k < NEV; ++k) {
        if (fds[k] < 0) continue;
        uint64_t v[3] = {0, 0, 0};
        if (read(fds[k], v, sizeof(v)) == (ssize_t)sizeof(v)) {
            double scaled = v[2] ? (double)v[0] * (double)v[1] / (double)v[2] : 0.0;
            fprintf(f, ", \"%s\": %.0f, \"%s_running_frac\": %.4f", names[k], scaled, names[k], v[1] ? (double)v[2] / (double)v[1] : 0.0);
        }
        close(fds[k]);
    }
    fprintf(f, "}\n");
    if (f != stderr) fclose(f);
    return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}
