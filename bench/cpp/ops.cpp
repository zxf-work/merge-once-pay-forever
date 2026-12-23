#include "ops.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include "omp_shim.h"
#include "rng.h"
#include <stdexcept>

namespace mb {

static ReverseAdj reverse_adjacency_serial(const FlatGraph& g) {
    const int64_t n = g.n();
    const int R = g.R();
    ReverseAdj rev;
    rev.indptr.assign(n + 1, 0);
    const auto& present = g.present();
    const auto& deg = g.deg();
    const auto& adj = g.adj();
    for (int64_t u = 0; u < n; ++u) {
        if (!present[u]) continue;
        const int32_t* row = adj.data() + u * R;
        for (int i = 0; i < deg[u]; ++i) rev.indptr[row[i] + 1]++;
    }
    for (int64_t i = 0; i < n; ++i) rev.indptr[i + 1] += rev.indptr[i];
    rev.indices.resize(rev.indptr[n]);
    std::vector<int64_t> fill(rev.indptr.begin(), rev.indptr.end() - 1);
    for (int64_t u = 0; u < n; ++u) {
        if (!present[u]) continue;
        const int32_t* row = adj.data() + u * R;
        for (int i = 0; i < deg[u]; ++i) rev.indices[fill[row[i]]++] = (int32_t)u;
    }
    return rev;
}

std::unique_ptr<FlatGraph> union_graphs(const FlatGraph& gA, const FlatGraph& gB) {
    if (gA.space().get() != gB.space().get()) throw std::runtime_error("union: different Space");
    if (gA.R() != gB.R()) throw std::runtime_error("union: different R");
    auto g = std::make_unique<FlatGraph>(gA.space(), gA.R(), gA.alpha(), gA.keep_pruned());
    g->set_insert_class(PV_SEARCH);   // a merge product: later insertions / reverse edges are merge-time edges
    const int64_t n = gA.n();
    MB_PHASE(*gA.space(), PH_UNION);
    for (const FlatGraph* src : {&gA, &gB}) {
        for (int64_t u = 0; u < n; ++u)
            if (src->is_present(u)) g->copy_row_from(*src, u);   // list, stamp and provenance unchanged
    }
    std::vector<int32_t> e(gA.entries());
    e.insert(e.end(), gB.entries().begin(), gB.entries().end());
    g->set_entries(std::move(e));
    return g;
}

std::unique_ptr<FlatGraph> insert_merge(const FlatGraph& gA, const std::vector<int32_t>& B_ids, int ef_c, uint64_t seed,
                                        int threads, int batch) {
    auto g = gA.copy();
    std::vector<int32_t> order(B_ids);
    PortableRng rng(seed);
    rng.shuffle(order);
    const int c = g->insert_class();
    g->set_insert_class(PV_SEARCH);
    g->insert_many(order, ef_c, threads, batch);
    g->set_insert_class(c);
    return g;
}

void insert_merge_inplace(FlatGraph& gA, const std::vector<int32_t>& B_ids, int ef_c, uint64_t seed, int threads, int batch) {
    std::vector<int32_t> order(B_ids);
    PortableRng rng(seed);
    rng.shuffle(order);
    const int c = gA.insert_class();
    gA.set_insert_class(PV_SEARCH);
    gA.insert_many(order, ef_c, threads, batch);
    gA.set_insert_class(c);
}

// dedupe (ids, d) keeping the first occurrence of each id; output sorted by id (np.unique semantics)
static void unique_first(std::vector<int32_t>& ids, std::vector<float>& d) {
    std::vector<size_t> order(ids.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ids[a] < ids[b]; });
    std::vector<int32_t> oi;
    std::vector<float> od;
    oi.reserve(ids.size());
    od.reserve(ids.size());
    for (size_t k = 0; k < order.size(); ++k) {
        size_t i = order[k];
        if (!oi.empty() && oi.back() == ids[i]) continue;
        oi.push_back(ids[i]);
        od.push_back(d[i]);
    }
    ids.swap(oi);
    d.swap(od);
}

void stitch_by_search(FlatGraph& g, const std::vector<int32_t>& nodes, const FlatGraph& other, int ef_s, bool reverse) {
    Space& sp = *g.space();
    std::vector<int32_t> cand;
    std::vector<float> cd;
    for (int32_t u : nodes) {
        SearchResult r;
        {
            MB_PHASE(sp, PH_ST_SEARCH);
            r = other.search(sp.row(u), ef_s, 0, nullptr, 0, false);
        }
        std::vector<IdDist> sel;
        {
            MB_PHASE(sp, PH_ST_PRUNE);
            const int32_t* own = g.nbrs(u);
            int dg = g.degree(u);
            cand.assign(own, own + dg);
            cd.resize(dg);
            if (dg > 0) {
                sp.count(dg);
                const void* xu = sp.row(u);
                for (int i = 0; i < dg; ++i) cd[i] = sp.dist_raw(xu, sp.row(own[i]));
            }
            cand.insert(cand.end(), r.ids.begin(), r.ids.end());
            cd.insert(cd.end(), r.dists.begin(), r.dists.end());
            unique_first(cand, cd);
            sel = g.prune(u, cand.data(), cd.data(), (int64_t)cand.size());
            std::vector<int32_t> ids(sel.size());
            for (size_t i = 0; i < sel.size(); ++i) ids[i] = sel[i].id;
            g.set_neighbors(u, ids.data(), (int)ids.size(), PV_SEARCH, true);
        }
        if (reverse) {
            MB_PHASE(sp, PH_ST_REVERSE);
            g.add_reverse_edges(u, sel);
        }
    }
}

static CandList collect_by_search_serial(const FlatGraph& g, const std::vector<int32_t>& nodes, const FlatGraph& other, int ef_s) {
    CandList out;
    const Space& sp = *g.space();
    for (int32_t u : nodes) {
        SearchResult r = other.search(sp.row(u), ef_s, 0, nullptr, 0, false);
        out.add(u, std::move(r.ids));
    }
    return out;
}

static CandList collect_by_closure_serial(const FlatGraph& g, const std::vector<int32_t>& nodes, const int8_t* side_of,
                                          const ReverseAdj& rev, const std::vector<uint8_t>& has_cross, int hops) {
    CandList out;
    const int64_t n = g.n();
    std::vector<uint32_t> mark(n, 0);
    uint32_t ep = 0;
    std::vector<int32_t> frontier, nxt, cand;
    for (int32_t u : nodes) {
        if (++ep == 0) { std::fill(mark.begin(), mark.end(), 0u); ep = 1; }
        const int8_t su = side_of[u];
        frontier.clear();
        const int32_t* own = g.nbrs(u);
        for (int i = 0; i < g.degree(u); ++i)
            if (has_cross[own[i]]) frontier.push_back(own[i]);
        for (int64_t j = rev.indptr[u]; j < rev.indptr[u + 1]; ++j) {
            int32_t v = rev.indices[j];
            if (has_cross[v]) frontier.push_back(v);
        }
        cand.clear();
        for (int h = 0; h < hops; ++h) {
            nxt.clear();
            for (int32_t v : frontier) {
                const int32_t* nb = g.nbrs(v);
                for (int i = 0; i < g.degree(v); ++i) {
                    int32_t w = nb[i];
                    if (w != u && side_of[w] != su && mark[w] != ep) {
                        mark[w] = ep;
                        cand.push_back(w);
                        nxt.push_back(w);
                    }
                }
            }
            frontier.swap(nxt);
        }
        if (!cand.empty()) out.add(u, cand);
    }
    return out;
}

static int64_t apply_batch_serial(FlatGraph& g, const CandList& cands, int ph_prune, int ph_reverse, int cls) {
    Space& sp = *g.space();
#ifndef MB_PHASES
    (void)ph_prune;
    (void)ph_reverse;
#endif
    const int R = g.R();
    std::vector<std::pair<int32_t, int32_t>> pending;   // (receiver v, source u)
    std::vector<int32_t> allc, old;
    std::vector<float> cd;
    int64_t changed = 0;
    {
    MB_PHASE(sp, ph_prune);
    for (size_t k = 0; k < cands.size(); ++k) {
        int32_t u = cands.nodes[k];
        const int32_t* own = g.nbrs(u);
        int dg = g.degree(u);
        old.assign(own, own + dg);
        allc.assign(own, own + dg);
        allc.insert(allc.end(), cands.cands[k].begin(), cands.cands[k].end());
        std::sort(allc.begin(), allc.end());
        allc.erase(std::unique(allc.begin(), allc.end()), allc.end());
        cd.resize(allc.size());
        sp.count(allc.size());   // distances recomputed once (simple accounting)
        const void* xu = sp.row(u);
        for (size_t i = 0; i < allc.size(); ++i) cd[i] = sp.dist_raw(xu, sp.row(allc[i]));
        std::vector<IdDist> sel = g.prune(u, allc.data(), cd.data(), (int64_t)allc.size());
        std::vector<int32_t> ids(sel.size());
        for (size_t i = 0; i < sel.size(); ++i) ids[i] = sel[i].id;
        g.set_neighbors(u, ids.data(), (int)ids.size(), cls, true);
        ++changed;
        for (int32_t v : ids)
            if (std::find(old.begin(), old.end(), v) == old.end()) pending.emplace_back(v, u);
    }
    }
    MB_PHASE(sp, ph_reverse);
    std::stable_sort(pending.begin(), pending.end(),
                     [](const std::pair<int32_t, int32_t>& a, const std::pair<int32_t, int32_t>& b) { return a.first < b.first; });
    std::vector<int32_t> srcs;
    size_t i = 0;
    while (i < pending.size()) {
        int32_t v = pending[i].first;
        size_t j = i;
        while (j < pending.size() && pending[j].first == v) ++j;
        if (g.is_present(v)) {
            const int32_t* lst = g.nbrs(v);
            int dg = g.degree(v);
            srcs.clear();
            for (size_t t = i; t < j; ++t) {
                int32_t s = pending[t].second;
                if (std::find(lst, lst + dg, s) == lst + dg) srcs.push_back(s);
            }
            if (!srcs.empty()) {
                allc.assign(lst, lst + dg);
                allc.insert(allc.end(), srcs.begin(), srcs.end());
                if ((int)allc.size() <= R) {
                    g.set_neighbors(v, allc.data(), (int)allc.size(), PV_REVERSE, false);
                } else {
                    cd.resize(allc.size());
                    sp.count(allc.size());
                    const void* xv = sp.row(v);
                    for (size_t t = 0; t < allc.size(); ++t) cd[t] = sp.dist_raw(xv, sp.row(allc[t]));
                    std::vector<IdDist> sel = g.prune(v, allc.data(), cd.data(), (int64_t)allc.size());
                    std::vector<int32_t> ids(sel.size());
                    for (size_t t = 0; t < sel.size(); ++t) ids[t] = sel[t].id;
                    g.set_neighbors(v, ids.data(), (int)ids.size(), PV_REVERSE, true);
                }
                ++changed;
            }
        }
        i = j;
    }
    return changed;
}

// ---------------------------------------------------------------- parallel variants (threads > 1)
// Every parallel variant reproduces its serial counterpart exactly (same outputs in the same order); each worker
// thread opens the caller's phase id inside the parallel region, so phase rows stay per phase (thread 0's row also
// holds the caller's serial part of the phase and therefore the phase's wall time).
namespace {
inline int clamp_threads(int t) { return t < 1 ? 1 : (t > MB_MAX_THREADS ? MB_MAX_THREADS : t); }

// a[i] += a[i-1] over [0, len) (inclusive running sum), parallel in contiguous thread chunks
void prefix_sum_inplace(int64_t* a, int64_t len, int threads, const Space& sp, int ph) {
    (void)sp;
    if (threads <= 1 || len < (1 << 16)) {
        for (int64_t i = 1; i < len; ++i) a[i] += a[i - 1];
        return;
    }
    std::vector<int64_t> part((size_t)threads + 1, 0);
#pragma omp parallel num_threads(threads)
    {
        MB_PHASE(sp, ph);
        const int t = omp_get_thread_num(), T = omp_get_num_threads();
        const int64_t lo = len * t / T, hi = len * (t + 1) / T;
        int64_t s = 0;
        for (int64_t i = lo; i < hi; ++i) { s += a[i]; a[i] = s; }
        part[(size_t)t + 1] = s;
#pragma omp barrier
#pragma omp single
        for (int k = 1; k <= T; ++k) part[(size_t)k] += part[(size_t)k - 1];
        const int64_t off = part[(size_t)t];
        if (off)
            for (int64_t i = lo; i < hi; ++i) a[i] += off;
    }
}

ReverseAdj reverse_adjacency_par(const FlatGraph& g, int threads, int ph) {
    const int64_t n = g.n();
    const int R = g.R();
    const Space& sp = *g.space();
    (void)sp;
    ReverseAdj rev;
    rev.indptr.assign(n + 1, 0);
    int64_t* ip = rev.indptr.data();
    const uint8_t* present = g.present().data();
    const int32_t* deg = g.deg().data();
    const int32_t* adj = g.adj().data();
#pragma omp parallel num_threads(threads)
    {
        MB_PHASE(sp, ph);
#pragma omp for schedule(dynamic, 4096)
        for (int64_t u = 0; u < n; ++u) {
            if (!present[u]) continue;
            const int32_t* row = adj + u * R;
            for (int i = 0; i < deg[u]; ++i) {
#pragma omp atomic
                ip[row[i] + 1]++;
            }
        }
    }
    prefix_sum_inplace(ip, n + 1, threads, sp, ph);
    rev.indices.resize((size_t)ip[n]);
    int32_t* ix = rev.indices.data();
    std::vector<int64_t> fill(ip, ip + n);
    int64_t* fp = fill.data();
#pragma omp parallel num_threads(threads)
    {
        MB_PHASE(sp, ph);
#pragma omp for schedule(dynamic, 4096)
        for (int64_t u = 0; u < n; ++u) {
            if (!present[u]) continue;
            const int32_t* row = adj + u * R;
            for (int i = 0; i < deg[u]; ++i) {
                int64_t p;
#pragma omp atomic capture
                p = fp[row[i]]++;
                ix[p] = (int32_t)u;
            }
        }
        // rows ascending, as the serial fill produces them
#pragma omp for schedule(dynamic, 4096)
        for (int64_t v = 0; v < n; ++v)
            if (ip[v + 1] - ip[v] > 1) std::sort(ix + ip[v], ix + ip[v + 1]);
    }
    return rev;
}

CandList collect_by_search_par(const FlatGraph& g, const std::vector<int32_t>& nodes, const FlatGraph& other, int ef_s,
                               int threads, int ph) {
    const Space& sp = *g.space();
    const int64_t m = (int64_t)nodes.size();
    CandList out;
    out.nodes = nodes;
    out.cands.resize((size_t)m);
#pragma omp parallel num_threads(threads)
    {
        MB_PHASE(sp, ph);
#pragma omp for schedule(dynamic, 16)
        for (int64_t i = 0; i < m; ++i) {
            SearchResult r = other.search(sp.row(nodes[(size_t)i]), ef_s, 0, nullptr, 0, false);
            out.cands[(size_t)i] = std::move(r.ids);
        }
    }
    return out;
}

CandList collect_by_closure_par(const FlatGraph& g, const std::vector<int32_t>& nodes, const int8_t* side_of,
                                const ReverseAdj& rev, const std::vector<uint8_t>& has_cross, int hops, int threads,
                                int ph) {
    const Space& sp = *g.space();
    (void)sp;
    const int64_t n = g.n();
    const int64_t m = (int64_t)nodes.size();
    constexpr int64_t B = 1024;
    const int64_t nb = (m + B - 1) / B;
    std::vector<CandList> parts((size_t)nb);
#pragma omp parallel num_threads(threads)
    {
        MB_PHASE(sp, ph);
        std::vector<uint64_t> bits((size_t)((n + 63) / 64), 0ull);   // per-thread mark set, cleared via `touched`
        std::vector<int32_t> touched, frontier, nxt, cand;
#pragma omp for schedule(dynamic, 1)
        for (int64_t b = 0; b < nb; ++b) {
            const int64_t k1 = std::min(m, (b + 1) * B);
            for (int64_t k = b * B; k < k1; ++k) {
                const int32_t u = nodes[(size_t)k];
                const int8_t su = side_of[u];
                frontier.clear();
                const int32_t* own = g.nbrs(u);
                for (int i = 0; i < g.degree(u); ++i)
                    if (has_cross[own[i]]) frontier.push_back(own[i]);
                for (int64_t j = rev.indptr[u]; j < rev.indptr[u + 1]; ++j) {
                    int32_t v = rev.indices[j];
                    if (has_cross[v]) frontier.push_back(v);
                }
                cand.clear();
                for (int h = 0; h < hops; ++h) {
                    nxt.clear();
                    for (int32_t v : frontier) {
                        const int32_t* nb2 = g.nbrs(v);
                        for (int i = 0; i < g.degree(v); ++i) {
                            int32_t w = nb2[i];
                            if (w == u || side_of[w] == su) continue;
                            uint64_t& wd = bits[(size_t)w >> 6];
                            const uint64_t bm = 1ull << (w & 63);
                            if (wd & bm) continue;
                            wd |= bm;
                            touched.push_back(w);
                            cand.push_back(w);
                            nxt.push_back(w);
                        }
                    }
                    frontier.swap(nxt);
                }
                for (int32_t w : touched) bits[(size_t)w >> 6] = 0ull;
                touched.clear();
                if (!cand.empty()) parts[(size_t)b].add(u, cand);
            }
        }
    }
    CandList out;
    size_t tot = 0;
    for (const CandList& p : parts) tot += p.size();
    out.nodes.reserve(tot);
    out.cands.reserve(tot);
    for (CandList& p : parts) {
        out.nodes.insert(out.nodes.end(), p.nodes.begin(), p.nodes.end());
        for (auto& c : p.cands) out.cands.push_back(std::move(c));
        CandList().nodes.swap(p.nodes);
        std::vector<std::vector<int32_t>>().swap(p.cands);
    }
    return out;
}

// all ids are distinct (parallel atomic mark over n bytes)
bool nodes_distinct(const std::vector<int32_t>& nodes, int64_t n, int threads) {
    std::vector<uint8_t> seen((size_t)n, 0);
    uint8_t* sp = seen.data();
    const int64_t m = (int64_t)nodes.size();
    int dup = 0;
#pragma omp parallel for num_threads(threads) schedule(static) reduction(| : dup)
    for (int64_t k = 0; k < m; ++k)
        if (__atomic_exchange_n(sp + nodes[(size_t)k], (uint8_t)1, __ATOMIC_RELAXED)) dup |= 1;
    return dup == 0;
}

void mark_cross_by_nbrs_par(const FlatGraph& g, const int8_t* side_of, std::vector<uint8_t>& has_cross, int threads, int ph) {
    const Space& sp = *g.space();
    (void)sp;
    const int64_t n = g.n();
    uint8_t* hc = has_cross.data();
#pragma omp parallel num_threads(threads)
    {
        MB_PHASE(sp, ph);
#pragma omp for schedule(dynamic, 8192)
        for (int64_t u = 0; u < n; ++u) {
            if (!g.is_present(u) || hc[u]) continue;
            const int32_t* nb = g.nbrs(u);
            for (int i = 0; i < g.degree(u); ++i)
                if (side_of[nb[i]] != side_of[u]) { hc[u] = 1; break; }
        }
    }
}

void mark_nodes_par(const std::vector<int32_t>& nodes, std::vector<uint8_t>& has_cross, int threads) {
    const int64_t m = (int64_t)nodes.size();
    uint8_t* hc = has_cross.data();
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t k = 0; k < m; ++k) hc[nodes[(size_t)k]] = 1;
}

// present ids without cross edges, ascending (per-thread contiguous chunks concatenated in order)
void todo_par(const FlatGraph& g, const std::vector<uint8_t>& has_cross, int threads, int ph, std::vector<int32_t>& todo) {
    const Space& sp = *g.space();
    (void)sp;
    const int64_t n = g.n();
    std::vector<std::vector<int32_t>> loc((size_t)threads);
#pragma omp parallel num_threads(threads)
    {
        MB_PHASE(sp, ph);
        const int t = omp_get_thread_num(), T = omp_get_num_threads();
        const int64_t lo = n * t / T, hi = n * (t + 1) / T;
        auto& l = loc[(size_t)t];
        for (int64_t u = lo; u < hi; ++u)
            if (g.is_present(u) && !has_cross[u]) l.push_back((int32_t)u);
    }
    todo.clear();
    for (auto& l : loc) todo.insert(todo.end(), l.begin(), l.end());
}

int64_t apply_batch_par(FlatGraph& g, const CandList& cands, int ph_prune, int ph_reverse, int cls, int threads) {
    Space& sp = *g.space();
    const int R = g.R();
    const int64_t n = g.n();
    const int64_t m = (int64_t)cands.size();
    constexpr int64_t B = 256;
    const int64_t nb = (m + B - 1) / B;
    std::vector<std::vector<std::pair<int32_t, int32_t>>> pend((size_t)nb);   // per block: (receiver v, batch index k)
    int64_t changed = 0;
    {
        MB_PHASE(sp, ph_prune);
        if (!nodes_distinct(cands.nodes, n, threads)) return apply_batch_serial(g, cands, ph_prune, ph_reverse, cls);
#pragma omp parallel num_threads(threads)
        {
            MB_PHASE(sp, ph_prune);
            std::vector<int32_t> allc, old, ids;
            std::vector<float> cd;
#pragma omp for schedule(dynamic, 1)
            for (int64_t b = 0; b < nb; ++b) {
                auto& pb = pend[(size_t)b];
                const int64_t k1 = std::min(m, (b + 1) * B);
                for (int64_t k = b * B; k < k1; ++k) {
                    const int32_t u = cands.nodes[(size_t)k];
                    const int32_t* own = g.nbrs(u);
                    const int dg = g.degree(u);
                    old.assign(own, own + dg);
                    allc.assign(own, own + dg);
                    allc.insert(allc.end(), cands.cands[(size_t)k].begin(), cands.cands[(size_t)k].end());
                    std::sort(allc.begin(), allc.end());
                    allc.erase(std::unique(allc.begin(), allc.end()), allc.end());
                    cd.resize(allc.size());
                    sp.count(allc.size());
                    const void* xu = sp.row(u);
                    for (size_t i = 0; i < allc.size(); ++i) cd[i] = sp.dist_raw(xu, sp.row(allc[i]));
                    std::vector<IdDist> sel = g.prune(u, allc.data(), cd.data(), (int64_t)allc.size());
                    ids.resize(sel.size());
                    for (size_t i = 0; i < sel.size(); ++i) ids[i] = sel[i].id;
                    g.set_neighbors(u, ids.data(), (int)ids.size(), cls, true);
                    for (int32_t v : ids)
                        if (std::find(old.begin(), old.end(), v) == old.end()) pb.emplace_back(v, (int32_t)k);
                }
            }
        }
        changed += m;
    }
    MB_PHASE(sp, ph_reverse);
    // group by receiver: counting sort; within a receiver the sources are put in batch order (k ascending), which is
    // the order of the serial stable sort of the pending pairs
    std::vector<int64_t> off((size_t)n + 1, 0);
    int64_t* op = off.data();
#pragma omp parallel num_threads(threads)
    {
        MB_PHASE(sp, ph_reverse);
#pragma omp for schedule(dynamic, 16)
        for (int64_t b = 0; b < nb; ++b)
            for (const auto& e : pend[(size_t)b]) {
#pragma omp atomic
                op[e.first + 1]++;
            }
    }
    prefix_sum_inplace(op, n + 1, threads, sp, ph_reverse);
    std::vector<int32_t> srck((size_t)op[n]);
    int32_t* sk = srck.data();
    {
        std::vector<int64_t> pos(op, op + n);
        int64_t* pp = pos.data();
#pragma omp parallel num_threads(threads)
        {
            MB_PHASE(sp, ph_reverse);
#pragma omp for schedule(dynamic, 16)
            for (int64_t b = 0; b < nb; ++b) {
                for (const auto& e : pend[(size_t)b]) {
                    int64_t p;
#pragma omp atomic capture
                    p = pp[e.first]++;
                    sk[p] = e.second;
                }
                std::vector<std::pair<int32_t, int32_t>>().swap(pend[(size_t)b]);
            }
        }
    }
    int64_t rchanged = 0;
#pragma omp parallel num_threads(threads)
    {
        MB_PHASE(sp, ph_reverse);
        std::vector<int32_t> srcs, allc, ids;
        std::vector<float> cd;
#pragma omp for schedule(dynamic, 1024) reduction(+ : rchanged)
        for (int64_t v = 0; v < n; ++v) {
            const int64_t lo = op[v], hi = op[v + 1];
            if (lo == hi) continue;
            if (hi - lo > 1) std::sort(sk + lo, sk + hi);
            if (!g.is_present(v)) continue;
            const int32_t* lst = g.nbrs(v);
            const int dg = g.degree(v);
            srcs.clear();
            for (int64_t t = lo; t < hi; ++t) {
                const int32_t s = cands.nodes[(size_t)sk[t]];
                if (std::find(lst, lst + dg, s) == lst + dg) srcs.push_back(s);
            }
            if (srcs.empty()) continue;
            allc.assign(lst, lst + dg);
            allc.insert(allc.end(), srcs.begin(), srcs.end());
            if ((int)allc.size() <= R) {
                g.set_neighbors(v, allc.data(), (int)allc.size(), PV_REVERSE, false);
            } else {
                cd.resize(allc.size());
                sp.count(allc.size());
                const void* xv = sp.row(v);
                for (size_t t = 0; t < allc.size(); ++t) cd[t] = sp.dist_raw(xv, sp.row(allc[t]));
                std::vector<IdDist> sel = g.prune(v, allc.data(), cd.data(), (int64_t)allc.size());
                ids.resize(sel.size());
                for (size_t t = 0; t < sel.size(); ++t) ids[t] = sel[t].id;
                g.set_neighbors(v, ids.data(), (int)ids.size(), PV_REVERSE, true);
            }
            ++rchanged;
        }
    }
    return changed + rchanged;
}
}  // namespace

ReverseAdj reverse_adjacency(const FlatGraph& g, int threads, int ph) {
    threads = clamp_threads(threads);
    return threads > 1 ? reverse_adjacency_par(g, threads, ph) : reverse_adjacency_serial(g);
}

CandList collect_by_search(const FlatGraph& g, const std::vector<int32_t>& nodes, const FlatGraph& other, int ef_s,
                           int threads, int ph) {
    threads = clamp_threads(threads);
    return threads > 1 ? collect_by_search_par(g, nodes, other, ef_s, threads, ph)
                       : collect_by_search_serial(g, nodes, other, ef_s);
}

CandList collect_by_closure(const FlatGraph& g, const std::vector<int32_t>& nodes, const int8_t* side_of,
                            const ReverseAdj& rev, const std::vector<uint8_t>& has_cross, int hops, int threads, int ph) {
    threads = clamp_threads(threads);
    return threads > 1 ? collect_by_closure_par(g, nodes, side_of, rev, has_cross, hops, threads, ph)
                       : collect_by_closure_serial(g, nodes, side_of, rev, has_cross, hops);
}

int64_t apply_batch(FlatGraph& g, const CandList& cands, int ph_prune, int ph_reverse, int cls, int threads) {
    threads = clamp_threads(threads);
    return threads > 1 ? apply_batch_par(g, cands, ph_prune, ph_reverse, cls, threads)
                       : apply_batch_serial(g, cands, ph_prune, ph_reverse, cls);
}

static void mark_cross_by_nbrs(const FlatGraph& g, const int8_t* side_of, std::vector<uint8_t>& has_cross) {
    const int64_t n = g.n();
    for (int64_t u = 0; u < n; ++u) {
        if (!g.is_present(u) || has_cross[u]) continue;
        const int32_t* nb = g.nbrs(u);
        for (int i = 0; i < g.degree(u); ++i)
            if (side_of[nb[i]] != side_of[u]) { has_cross[u] = 1; break; }
    }
}

static int64_t count_true(const std::vector<uint8_t>& v) {
    int64_t s = 0;
    for (uint8_t x : v) s += x;
    return s;
}

// closure_search: replace each closure-hop candidate list by the top-`beam` result of a beam search
// of the other side's pre-union graph, entered from that list (the other-side neighbours of u's already-linked
// neighbours). Every entry's distance is counted by the search.
static void search_from_closure_entries(const FlatGraph& g, CandList& cands, const int8_t* side_of, const FlatGraph& gA,
                                        const FlatGraph& gB, int beam, int threads) {
    const Space& sp = *g.space();
    const int64_t m = (int64_t)cands.size();
#pragma omp parallel for schedule(dynamic, 16) num_threads(threads)
    for (int64_t i = 0; i < m; ++i) {
        const int32_t u = cands.nodes[(size_t)i];
        const FlatGraph& other = side_of[u] == 0 ? gB : gA;
        std::vector<int32_t>& c = cands.cands[(size_t)i];
        SearchResult r = other.search(sp.row(u), beam, 0, c.data(), (int)c.size(), false);
        c = std::move(r.ids);
    }
}

ClosureStats closure_merge_batched(FlatGraph& g, const int8_t* side_of, const std::vector<int32_t>& seeds,
                                   const FlatGraph& gA, const FlatGraph& gB, int ef_s, int refine_passes,
                                   bool verbose, int threads, int prop_beam, int cover) {
    Space& sp = *g.space();
    threads = clamp_threads(threads);
    const int T = threads;   // 1 = the serial code path (bit-identical to the pre-threads harness)
    const int64_t n = g.n();
    const int64_t n_nodes = g.n_nodes();
    ClosureStats st;
    std::vector<uint8_t> has_cross(n, 0);
    // cover: 1 = an incoming (side 1) vertex counts as covered only after its own step; 2 = every
    // vertex. Covered-by-reverse-delivery-only vertices are then reset to uncovered (and are no propagation frontier).
    std::vector<uint8_t> stepped(cover > 0 ? n : 0, 0);
    auto enforce_cover = [&](const std::vector<int32_t>& done) {
        if (cover <= 0) return;
        for (int32_t u : done) stepped[u] = 1;
#pragma omp parallel for schedule(static) num_threads(T)
        for (int64_t u = 0; u < n; ++u)
            if (!stepped[u] && (cover >= 2 || side_of[u] == 1)) has_cross[u] = 0;
    };
    std::vector<int32_t> sa, sb;
    for (int32_t s : seeds) (side_of[s] == 0 ? sa : sb).push_back(s);
    const uint64_t c0 = sp.dcs();
    CandList cands;
    {
        MB_PHASE(sp, PH_CL_SEED_SEARCH);
        cands = collect_by_search(g, sa, gB, ef_s, T, PH_CL_SEED_SEARCH);
        CandList cb = collect_by_search(g, sb, gA, ef_s, T, PH_CL_SEED_SEARCH);
        for (size_t k = 0; k < cb.size(); ++k) cands.add(cb.nodes[k], std::move(cb.cands[k]));
    }
    apply_batch(g, cands, PH_CL_SEED_PRUNE, PH_CL_SEED_REVERSE, PV_SEARCH, T);
    {
        MB_PHASE(sp, PH_CL_REVADJ);
        if (T > 1) {
            mark_nodes_par(cands.nodes, has_cross, T);
            mark_cross_by_nbrs_par(g, side_of, has_cross, T, PH_CL_REVADJ);
        } else {
            for (int32_t u : cands.nodes) has_cross[u] = 1;
            mark_cross_by_nbrs(g, side_of, has_cross);
        }
        enforce_cover(cands.nodes);
    }
    st.n_seeds = (int64_t)cands.size();
    st.n_cross_after_seeds = count_true(has_cross);
    if (verbose)
        std::printf("  seeds: %zu searched, %lld nodes have cross edges, dcs=%llu\n", cands.size(),
                    (long long)st.n_cross_after_seeds, (unsigned long long)(sp.dcs() - c0));
    int rnd = 0;
    std::vector<int32_t> todo;
    while (true) {
        ++rnd;
        const uint64_t rc0 = sp.dcs();
        const auto rt0 = std::chrono::steady_clock::now();
        ReverseAdj rev;
        {
            MB_PHASE(sp, PH_CL_REVADJ);
            rev = reverse_adjacency(g, T, PH_CL_REVADJ);
            if (T > 1) {
                todo_par(g, has_cross, T, PH_CL_REVADJ, todo);
            } else {
                todo.clear();
                for (int64_t u = 0; u < n; ++u)
                    if (g.is_present(u) && !has_cross[u]) todo.push_back((int32_t)u);
            }
        }
        if (todo.empty()) break;
        {
            MB_PHASE(sp, PH_CL_PROP_COLLECT);
            cands = collect_by_closure(g, todo, side_of, rev, has_cross, 1, T, PH_CL_PROP_COLLECT);
        }
        if (cands.empty()) break;
        if (prop_beam > 0) {
            MB_PHASE(sp, PH_CL_PROP_COLLECT);
            search_from_closure_entries(g, cands, side_of, gA, gB, prop_beam, T);
        }
        { ReverseAdj().indptr.swap(rev.indptr); std::vector<int32_t>().swap(rev.indices); }   // free before the batch
        apply_batch(g, cands, PH_CL_PROP_PRUNE, PH_CL_PROP_REVERSE, PV_PROP, T);
        {
            MB_PHASE(sp, PH_CL_REVADJ);
            if (T > 1) {
                mark_nodes_par(cands.nodes, has_cross, T);
                mark_cross_by_nbrs_par(g, side_of, has_cross, T, PH_CL_REVADJ);
            } else {
                for (int32_t u : cands.nodes) has_cross[u] = 1;
                mark_cross_by_nbrs(g, side_of, has_cross);
            }
            enforce_cover(cands.nodes);
        }
        st.n_rounds = rnd;
        st.round_log.push_back({(int64_t)rnd, (int64_t)cands.size(), (int64_t)(sp.dcs() - rc0),
                                (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - rt0).count()});
        if (verbose)
            std::printf("  round %d: stitched %zu, total with cross %lld/%lld, dcs=%llu\n", rnd, cands.size(),
                        (long long)count_true(has_cross), (long long)n_nodes, (unsigned long long)(sp.dcs() - c0));
    }
    std::vector<int32_t> la, lb;
    for (int64_t u = 0; u < n; ++u)
        if (g.is_present(u) && !has_cross[u]) (side_of[u] == 0 ? la : lb).push_back((int32_t)u);
    st.n_fallback = (int64_t)(la.size() + lb.size());
    if (st.n_fallback > 0) {
        MB_PHASE(sp, PH_CL_FALLBACK);
        cands = collect_by_search(g, la, gB, ef_s, T, PH_CL_FALLBACK);
        CandList cb = collect_by_search(g, lb, gA, ef_s, T, PH_CL_FALLBACK);
        for (size_t k = 0; k < cb.size(); ++k) cands.add(cb.nodes[k], std::move(cb.cands[k]));
        apply_batch(g, cands, PH_CL_FALLBACK, PH_CL_FALLBACK, PV_SEARCH, T);
        if (verbose) std::printf("  fallback searches: %lld\n", (long long)st.n_fallback);
    }
    for (int ps = 0; ps < refine_passes; ++ps) {
        MB_PHASE(sp, PH_CL_REFINE);
        ReverseAdj rev = reverse_adjacency(g, T, PH_CL_REFINE);
        std::vector<uint8_t> all_true(n, 1);
        std::vector<int32_t> all = g.nodes();
        cands = collect_by_closure(g, all, side_of, rev, all_true, 1, T, PH_CL_REFINE);
        apply_batch(g, cands, PH_CL_REFINE, PH_CL_REFINE, PV_PROP, T);
        if (verbose) std::printf("  refine pass %d: dcs=%llu\n", ps + 1, (unsigned long long)(sp.dcs() - c0));
    }
    st.dcs = sp.dcs() - c0;
    return st;
}

uint64_t refill_lists(FlatGraph& g, const std::vector<int32_t>& nodes, const uint8_t* keep, int64_t nnz,
                      const int32_t* cand, const float* cd, int K, const int32_t* target_deg, bool prune, int cls,
                      int threads) {
    Space& sp = *g.space();
    const int64_t n = g.n();
    const int R = g.R();
    const float alpha = g.alpha();
    MB_PHASE(sp, PH_INTERVENTION);
    // slot offsets of the current CSR order (present rows only)
    std::vector<int64_t> off(n + 1, 0);
    for (int64_t u = 0; u < n; ++u) off[u + 1] = off[u] + (g.is_present(u) ? g.degree(u) : 0);
    if (off[n] != nnz) throw std::invalid_argument("refill_lists: keep mask does not match the current CSR (nnz)");
    const uint64_t c0 = sp.dcs();
    const int64_t m = (int64_t)nodes.size();
    if (threads < 1) threads = 1;
#pragma omp parallel for num_threads(threads) schedule(dynamic, 256)
    for (int64_t i = 0; i < m; ++i) {
        const int32_t u = nodes[i];
        if (!g.is_present(u)) continue;
        const int32_t* row = g.nbrs(u);
        const int dg = g.degree(u);
        std::vector<int32_t> sel;
        sel.reserve(R);
        for (int j = 0; j < dg; ++j)
            if (keep[off[u] + j]) sel.push_back(row[j]);
        const int target = target_deg ? std::min(R, (int)target_deg[i]) : R;
        const int32_t* ci = cand + i * (int64_t)K;
        std::vector<int> order(K);
        for (int j = 0; j < K; ++j) order[j] = j;
        if (prune && cd) {
            const float* di = cd + i * (int64_t)K;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return di[a] < di[b]; });
        }
        const void* xu = sp.row(u);
        for (int oj = 0; oj < K && (int)sel.size() < target; ++oj) {
            const int32_t c = ci[order[oj]];
            if (c < 0 || c == u || c >= n || !g.is_present(c)) continue;
            if (std::find(sel.begin(), sel.end(), c) != sel.end()) continue;
            if (prune) {
                const void* xc = sp.row(c);
                const float dc = cd ? cd[i * (int64_t)K + order[oj]] : sp.dist_raw(xu, xc);
                if (!cd) sp.count(1);
                bool dominated = false;
                sp.count(sel.size());
                for (int32_t s2 : sel) {
                    if (dc >= alpha * sp.dist_raw(xc, sp.row(s2))) { dominated = true; break; }
                }
                if (dominated) continue;
            }
            sel.push_back(c);
        }
        g.set_neighbors(u, sel.data(), (int)sel.size(), cls, false);
    }
    return sp.dcs() - c0;
}

// ---------------------------------------------------------------- delete consolidation
ConsolidateStats consolidate(FlatGraph& g, const uint8_t* dead, const std::string& policy, int threads) {
    if (policy != "fresh" && policy != "drop") throw std::runtime_error("consolidate: policy must be fresh|drop");
    const bool fresh = policy == "fresh";
    Space& sp = *g.space();
    const int64_t n = g.n();
    const uint64_t d0 = sp.dcs();
    ConsolidateStats st;
    std::vector<int32_t> dead_ids, affected;
    for (int64_t u = 0; u < n; ++u) {
        if (!g.is_present(u)) continue;
        if (dead[u]) {
            dead_ids.push_back((int32_t)u);
            continue;
        }
        const int32_t* nb = g.nbrs(u);
        for (int i = 0; i < g.degree(u); ++i)
            if (dead[nb[i]]) {
                affected.push_back((int32_t)u);
                break;
            }
    }
    st.n_dead = (int64_t)dead_ids.size();
    st.n_affected = (int64_t)affected.size();
    const int64_t m = (int64_t)affected.size();
    std::vector<std::vector<int32_t>> newl((size_t)m);
#pragma omp parallel num_threads(threads)
    {
        std::vector<int32_t> allc;
        std::vector<float> cd;
#pragma omp for schedule(dynamic, 64)
        for (int64_t k = 0; k < m; ++k) {
            const int32_t p = affected[(size_t)k];
            const int32_t* nb = g.nbrs(p);
            const int dg = g.degree(p);
            allc.clear();
            for (int i = 0; i < dg; ++i) {
                const int32_t v = nb[i];
                if (!dead[v]) {
                    allc.push_back(v);
                } else if (fresh) {
                    const int32_t* nv = g.nbrs(v);
                    for (int j = 0; j < g.degree(v); ++j)
                        if (!dead[nv[j]] && nv[j] != p) allc.push_back(nv[j]);
                }
            }
            if (!fresh) {
                newl[(size_t)k] = allc;
                continue;
            }
            std::sort(allc.begin(), allc.end());
            allc.erase(std::unique(allc.begin(), allc.end()), allc.end());
            cd.resize(allc.size());
            sp.count(allc.size());
            const void* xp = sp.row(p);
            for (size_t i = 0; i < allc.size(); ++i) cd[i] = sp.dist_raw(xp, sp.row(allc[i]));
            std::vector<IdDist> sel = g.prune(p, allc.data(), cd.data(), (int64_t)allc.size());
            auto& o = newl[(size_t)k];
            o.resize(sel.size());
            for (size_t i = 0; i < sel.size(); ++i) o[i] = sel[i].id;
        }
    }
    // all reads of dead lists are done: write the new lists, then remove the dead vertices
    for (int64_t k = 0; k < m; ++k) {
        const int32_t p = affected[(size_t)k];
        const auto& o = newl[(size_t)k];
        g.set_neighbors(p, o.data(), (int)o.size(), PV_PROP, true);
        if (o.empty()) st.n_isolated++;
    }
    g.remove_nodes(dead_ids);
    g.set_tombstones({});
    // entries: drop dead ones; if none is left, the exact medoid of the surviving vertices (uncounted, as build())
    {
        std::vector<int32_t> keep;
        for (int32_t e : g.entries())
            if (!dead[e] && g.is_present(e)) keep.push_back(e);
        if (keep.empty() && g.n_nodes() > 0) {
            const int64_t d = (int64_t)sp.d();
            std::vector<double> mean((size_t)d, 0.0);
            std::vector<float> buf((size_t)d);
            int64_t cnt = 0;
            for (int64_t u = 0; u < n; ++u) {
                if (!g.is_present(u)) continue;
                sp.row_f32(u, buf.data());
                for (int64_t j = 0; j < d; ++j) mean[(size_t)j] += buf[(size_t)j];
                ++cnt;
            }
            std::vector<float> mf((size_t)d);
            for (int64_t j = 0; j < d; ++j) mf[(size_t)j] = (float)(mean[(size_t)j] / (double)cnt);
            float best = INFINITY;
            int32_t bid = -1;
            for (int64_t u = 0; u < n; ++u) {
                if (!g.is_present(u)) continue;
                const float dd = sp.dist_f32_raw(mf.data(), u);
                if (dd < best) {
                    best = dd;
                    bid = (int32_t)u;
                }
            }
            keep.push_back(bid);
            st.entry_reset = true;
        }
        g.set_entries(keep);
    }
    st.dcs = sp.dcs() - d0;
    return st;
}

}  // namespace mb
