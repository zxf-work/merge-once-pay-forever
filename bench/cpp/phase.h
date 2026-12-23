// Phase timers and per-phase distance counts for the merge operators.
//
// Compile-time switch: -DMB_PHASES=1 (CMake option MB_PHASES=ON) compiles the timers in; without it every
// MB_PHASE(...) is an empty statement and the lock helpers are plain std::lock_guard, so a timers-off build is the
// untimed code path instruction for instruction (identical output; the parity hash does not depend on it either way).
// Even when compiled in, the timers do nothing until phases_enable(true) (one relaxed atomic load per scope).
//
// Accounting is EXCLUSIVE per thread: each thread keeps a stack of open phases; time and distance computations
// (read from the Space's per-thread counter) between two transitions are charged to the innermost open phase, so
// the phases of one thread sum to its instrumented time and every dcs is charged exactly once. Per phase and thread:
// ns, dcs, calls (scope entries). phases_snapshot() sums over threads and also reports the number of threads that
// charged the phase (1 = ran serially) and the max per-thread ns (critical path proxy for parallel phases).
// Lock waits: lock_timed() first try_lock()s; on contention it opens PH_LOCK_WAIT, counts a spin, blocks, closes.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>
#include "omp_shim.h"
#include "space.h"

namespace mb {

enum Phase : int {
    PH_NONE = 0,
    // insertion (FlatGraph::insert; used by build, insert_merge and therefore by the fresh rebuild)
    PH_INS_SEARCH,          // beam search over the current graph (candidate generation + candidate distances)
    PH_INS_PRUNE,           // alpha-RNG prune of the new point (incl. candidate-candidate distances)
    PH_INS_SET,             // writing the new list
    PH_INS_REVERSE,         // reverse-edge delivery: duplicate check + append
    PH_INS_REVERSE_PRUNE,   // "reverse_reprune": re-prune of an overflowing receiver in add_reverse_edges (insert, stitch)
    PH_LOCK_WAIT,           // blocked on a striped node lock (any operator)
    // closure (closure_merge_batched)
    PH_CL_SEED_SEARCH,      // seed searches into the other side's graph
    PH_CL_SEED_PRUNE,       // batched prune of the seeds (distance recompute over own + candidates, prune, set)
    PH_CL_SEED_REVERSE,     // reverse delivery of the seed batch (append or re-prune)
    PH_CL_REVADJ,           // reverse adjacency rebuild + todo scan + has_cross marking, per propagation round
    PH_CL_PROP_COLLECT,     // propagation: candidate collection (BFS over cross edges of neighbours)
    PH_CL_PROP_PRUNE,       // propagation: batched prune
    PH_CL_PROP_REVERSE,     // propagation: reverse delivery
    PH_CL_FALLBACK,         // fallback searches + their batch for vertices left without cross edges
    PH_CL_REFINE,           // refine passes
    // stitch (stitch_by_search)
    PH_ST_SEARCH,
    PH_ST_PRUNE,
    PH_ST_REVERSE,
    // misc
    PH_UNION,               // union_graphs row copy
    PH_INTERVENTION,        // refill_lists (diagnosis interventions)
    PH_COUNT
};

inline const char* phase_name(int p) {
    static const char* names[PH_COUNT] = {
        "none", "ins_search", "ins_prune", "ins_set", "ins_reverse", "reverse_reprune", "lock_wait",
        "cl_seed_search", "cl_seed_prune", "cl_seed_reverse", "cl_revadj", "cl_prop_collect", "cl_prop_prune",
        "cl_prop_reverse", "cl_fallback", "cl_refine", "st_search", "st_prune", "st_reverse", "union", "intervention"};
    return (p >= 0 && p < PH_COUNT) ? names[p] : "?";
}

#ifdef MB_PHASES
constexpr bool kPhasesCompiled = true;
#else
constexpr bool kPhasesCompiled = false;
#endif

struct PhaseRow {
    uint64_t ns = 0, dcs = 0, calls = 0, spins = 0;
};

struct PhaseSummary {
    std::string name;
    uint64_t ns = 0, dcs = 0, calls = 0, spins = 0, max_thread_ns = 0;
    uint64_t t0_ns = 0;   // thread 0's share: the phase's wall time when its parallel regions are opened by the caller
    int threads = 0;
};

namespace phase_detail {
inline std::atomic<bool>& enabled_flag() {
    static std::atomic<bool> f{false};
    return f;
}
struct alignas(64) ThreadState {
    PhaseRow rows[PH_COUNT];
    int stack[64];
    int depth = 0;
    std::chrono::steady_clock::time_point mark;
    uint64_t dcs_mark = 0;
    const Space* sp = nullptr;
};
inline std::vector<ThreadState>& states() {
    static std::vector<ThreadState> s(MB_MAX_THREADS);
    return s;
}
inline uint64_t dcs_of(const ThreadState& st, int t) { return st.sp ? st.sp->dcs_thread(t) : 0; }
// charge [mark, now) and the dcs since dcs_mark to the innermost open phase
inline void charge(ThreadState& st, int t, std::chrono::steady_clock::time_point now) {
    uint64_t d = dcs_of(st, t);
    if (st.depth > 0) {
        PhaseRow& r = st.rows[st.stack[st.depth - 1]];
        r.ns += (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(now - st.mark).count();
        r.dcs += d - st.dcs_mark;
    }
    st.mark = now;
    st.dcs_mark = d;
}
}  // namespace phase_detail

inline void phases_enable(bool on) { phase_detail::enabled_flag().store(on && kPhasesCompiled); }
inline bool phases_enabled() { return phase_detail::enabled_flag().load(std::memory_order_relaxed); }
inline void phases_reset() {
    for (auto& s : phase_detail::states()) {
        for (auto& r : s.rows) r = PhaseRow();
        s.depth = 0;
        s.sp = nullptr;
    }
}
inline std::vector<PhaseSummary> phases_snapshot() {
    std::vector<PhaseSummary> out;
    auto& S = phase_detail::states();
    for (int p = 1; p < PH_COUNT; ++p) {
        PhaseSummary ps;
        ps.name = phase_name(p);
        ps.t0_ns = S[0].rows[p].ns;
        for (auto& s : S) {
            const PhaseRow& r = s.rows[p];
            if (r.calls == 0 && r.ns == 0) continue;
            ps.ns += r.ns;
            ps.dcs += r.dcs;
            ps.calls += r.calls;
            ps.spins += r.spins;
            ps.max_thread_ns = std::max(ps.max_thread_ns, r.ns);
            ps.threads += 1;
        }
        if (ps.calls) out.push_back(ps);
    }
    return out;
}

// RAII scope: MB_PHASE(space, PH_X); everything until the end of the enclosing block is charged to PH_X (minus nested
// scopes). Not copyable. Cheap when disabled: one relaxed load.
class PhaseScope {
public:
    PhaseScope(const Space& sp, int p) {
        if (!phases_enabled()) return;
        t_ = omp_get_thread_num();
        auto& st = phase_detail::states()[t_];
        if (st.depth >= 64) return;
        auto now = std::chrono::steady_clock::now();
        if (st.depth == 0) {   // outermost: (re)start the marks
            st.sp = &sp;
            st.mark = now;
            st.dcs_mark = phase_detail::dcs_of(st, t_);
        } else {
            phase_detail::charge(st, t_, now);
        }
        st.stack[st.depth++] = p;
        st.rows[p].calls++;
        on_ = true;
    }
    ~PhaseScope() {
        if (!on_) return;
        auto& st = phase_detail::states()[t_];
        phase_detail::charge(st, t_, std::chrono::steady_clock::now());
        --st.depth;
    }
    PhaseScope(const PhaseScope&) = delete;
    PhaseScope& operator=(const PhaseScope&) = delete;

private:
    int t_ = 0;
    bool on_ = false;
};

#ifdef MB_PHASES
#define MB_PHASE_CAT2(a, b) a##b
#define MB_PHASE_CAT(a, b) MB_PHASE_CAT2(a, b)
#define MB_PHASE(sp, p) ::mb::PhaseScope MB_PHASE_CAT(mb_phase_scope_, __LINE__)((sp), (p))
#else
#define MB_PHASE(sp, p) ((void)0)
#endif

// Lock helpers. Timers off: plain lock(). Timers on: try_lock first; on contention open PH_LOCK_WAIT and block.
inline void lock_timed(std::mutex& m, const Space& sp) {
#ifdef MB_PHASES
    if (phases_enabled()) {
        if (m.try_lock()) return;
        PhaseScope s(sp, PH_LOCK_WAIT);
        phase_detail::states()[omp_get_thread_num()].rows[PH_LOCK_WAIT].spins++;
        m.lock();
        return;
    }
#endif
    m.lock();
}
struct TimedLockGuard {
    std::mutex& m;
    TimedLockGuard(std::mutex& mm, const Space& sp) : m(mm) { lock_timed(m, sp); }
    ~TimedLockGuard() { m.unlock(); }
    TimedLockGuard(const TimedLockGuard&) = delete;
    TimedLockGuard& operator=(const TimedLockGuard&) = delete;
};

}  // namespace mb
