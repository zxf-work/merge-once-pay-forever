// Hardware counters from inside the process via perf_event_open. Linux only; elsewhere, or when
// the kernel refuses (perf_event_paranoid >= 3, seccomp, no PMU in a VM), every call is a graceful no-op and
// available() is false. Events (user space only, exclude_kernel=1, so perf_event_paranoid <= 2 suffices):
//   cycles, instructions                         PERF_TYPE_HARDWARE
//   l1d_read_miss                                PERF_TYPE_HW_CACHE L1D / READ / MISS
//   llc_read_miss                                PERF_TYPE_HW_CACHE LL / READ / MISS; if the core PMU has no LL
//                                                event (AMD Zen: L3 is an uncore PMU), the generic
//                                                PERF_COUNT_HW_CACHE_MISSES is opened instead and the name says so
//                                                ("cache_misses_generic"; on Zen = L2 misses from L1 requests)
//   dtlb_load_miss                               PERF_TYPE_HW_CACHE DTLB / READ / MISS
// One group per OS thread (leader = cycles, PERF_FORMAT_GROUP | TOTAL_TIME_ENABLED | TOTAL_TIME_RUNNING, read in one
// read()); inherit=1 so threads spawned later are counted too (falls back to inherit=0 when the kernel rejects
// inherit with a group read). PerfSession::begin(threads) opens a group in each of `threads` OpenMP threads (the
// pool's OS threads persist across parallel regions, so a merge's parallel loops are covered) plus the calling
// thread; end() reads, scales by enabled/running (multiplexing), sums over threads and closes.
#pragma once
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#include "omp_shim.h"
#if defined(__linux__)
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace mb {

struct PerfResult {
    bool ok = false;
    std::vector<std::string> names;
    std::vector<double> values;   // scaled by time_enabled / time_running
    double time_enabled_ns = 0, time_running_ns = 0;
    int groups = 0;               // OS threads counted
    std::string error;
};

#if defined(__linux__)
namespace perf_detail {
inline long sys_perf_event_open(struct perf_event_attr* a, pid_t pid, int cpu, int group, unsigned long flags) {
    return syscall(__NR_perf_event_open, a, pid, cpu, group, flags);
}
struct EvDef {
    const char* name;
    uint32_t type;
    uint64_t config;
};
inline uint64_t cache_cfg(uint64_t id, uint64_t op, uint64_t res) { return id | (op << 8) | (res << 16); }
inline std::vector<EvDef> event_defs() {
    return {{"cycles", PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES},
            {"instructions", PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS},
            {"l1d_read_miss", PERF_TYPE_HW_CACHE,
             cache_cfg(PERF_COUNT_HW_CACHE_L1D, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS)},
            {"llc_read_miss", PERF_TYPE_HW_CACHE,
             cache_cfg(PERF_COUNT_HW_CACHE_LL, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS)},
            {"dtlb_load_miss", PERF_TYPE_HW_CACHE,
             cache_cfg(PERF_COUNT_HW_CACHE_DTLB, PERF_COUNT_HW_CACHE_OP_READ, PERF_COUNT_HW_CACHE_RESULT_MISS)}};
}
// One group on the calling thread. names/fds in group order. Returns false if not even the leader opened.
struct Group {
    std::vector<int> fds;
    std::vector<std::string> names;
    std::string err;
    bool open(bool inherit) {
        auto defs = event_defs();
        int leader = -1;
        for (auto& e : defs) {
            struct perf_event_attr a;
            std::memset(&a, 0, sizeof(a));
            a.size = sizeof(a);
            a.type = e.type;
            a.config = e.config;
            a.disabled = leader < 0 ? 1 : 0;
            a.exclude_kernel = 1;
            a.exclude_hv = 1;
            a.inherit = inherit ? 1 : 0;
            a.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
            long fd = sys_perf_event_open(&a, 0, -1, leader, 0);
            std::string nm = e.name;
            if (fd < 0 && std::string(e.name) == "llc_read_miss") {   // AMD Zen: no LL in the core PMU
                std::memset(&a, 0, sizeof(a));
                a.size = sizeof(a);
                a.type = PERF_TYPE_HARDWARE;
                a.config = PERF_COUNT_HW_CACHE_MISSES;
                a.disabled = leader < 0 ? 1 : 0;
                a.exclude_kernel = 1;
                a.exclude_hv = 1;
                a.inherit = inherit ? 1 : 0;
                a.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
                fd = sys_perf_event_open(&a, 0, -1, leader, 0);
                nm = "cache_misses_generic";
            }
            if (fd < 0) {
                if (leader < 0) {
                    err = std::string("perf_event_open(") + e.name + ") failed: " + std::strerror(errno);
                    return false;
                }
                continue;   // optional event missing on this PMU
            }
            if (leader < 0) leader = (int)fd;
            fds.push_back((int)fd);
            names.push_back(nm);
        }
        return true;
    }
    void start() {
        if (fds.empty()) return;
        ioctl(fds[0], PERF_EVENT_IOC_RESET, PERF_IOC_FLAG_GROUP);
        ioctl(fds[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
    }
    // values[i], enabled, running
    bool read_vals(std::vector<uint64_t>& v, uint64_t& en, uint64_t& run) {
        if (fds.empty()) return false;
        ioctl(fds[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP);
        std::vector<uint64_t> buf(3 + fds.size());
        ssize_t r = ::read(fds[0], buf.data(), buf.size() * sizeof(uint64_t));
        if (r < (ssize_t)(3 * sizeof(uint64_t))) return false;
        uint64_t nr = buf[0];
        en = buf[1];
        run = buf[2];
        v.assign(buf.begin() + 3, buf.begin() + 3 + std::min<uint64_t>(nr, fds.size()));
        return true;
    }
    void close_all() {
        for (int fd : fds) ::close(fd);
        fds.clear();
    }
};
}  // namespace perf_detail

class PerfSession {
public:
    // Probe once: can a group be opened on this machine?
    static bool available(std::string* why = nullptr) {
        perf_detail::Group g;
        bool ok = g.open(true) || g.open(false);
        if (!ok && why) *why = g.err;
        g.close_all();
        return ok;
    }
    // Open + start a group in each of `threads` OpenMP threads (threads <= 1: the calling thread only).
    bool begin(int threads) {
        end_discard();
        if (threads < 1) threads = 1;
        std::mutex mu;
        auto open_here = [&]() {
            perf_detail::Group g;
            bool ok = g.open(true);
            if (!ok) { g = perf_detail::Group(); ok = g.open(false); }
            std::lock_guard<std::mutex> lk(mu);
            if (ok) {
                g.start();
                groups_.push_back(std::move(g));
            } else if (err_.empty()) {
                err_ = g.err;
            }
        };
        if (threads == 1) {
            open_here();
        } else {
#pragma omp parallel num_threads(threads)
            { open_here(); }
        }
        return !groups_.empty();
    }
    PerfResult end() {
        PerfResult res;
        res.error = err_;
        if (groups_.empty()) { err_.clear(); return res; }
        for (auto& g : groups_) {
            std::vector<uint64_t> v;
            uint64_t en = 0, run = 0;
            if (!g.read_vals(v, en, run)) continue;
            if (res.names.empty()) {
                res.names = g.names;
                res.values.assign(g.names.size(), 0.0);
            }
            double scale = run > 0 ? (double)en / (double)run : 0.0;
            for (size_t i = 0; i < v.size() && i < res.values.size(); ++i) res.values[i] += (double)v[i] * scale;
            res.time_enabled_ns += (double)en;
            res.time_running_ns += (double)run;
            res.groups++;
        }
        res.ok = res.groups > 0;
        end_discard();
        return res;
    }
    ~PerfSession() { end_discard(); }

private:
    std::vector<perf_detail::Group> groups_;
    std::string err_;
    void end_discard() {
        for (auto& g : groups_) g.close_all();
        groups_.clear();
        err_.clear();
    }
};
#else
class PerfSession {
public:
    static bool available(std::string* why = nullptr) {
        if (why) *why = "perf_event_open is Linux-only";
        return false;
    }
    bool begin(int) { return false; }
    PerfResult end() {
        PerfResult r;
        r.error = "perf_event_open is Linux-only";
        return r;
    }
};
#endif

}  // namespace mb
