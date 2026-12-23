#include "flatgraph.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <queue>
#include "rng.h"
#include <stdexcept>

namespace mb {

static int32_t g_change_epoch = 0;
void set_change_epoch(int32_t e) { g_change_epoch = e; }
int32_t get_change_epoch() { return g_change_epoch; }

static bool g_prov_on = false;
void set_provenance(bool on) { g_prov_on = on; }
bool get_provenance() { return g_prov_on; }
static inline uint8_t born_now() { return (uint8_t)std::min<int32_t>(std::max<int32_t>(g_change_epoch, 0), 255); }

namespace {
// RAII for an optionally taken striped lock (timed when phase timers are on)
struct OptLock {
    std::mutex* m = nullptr;
    OptLock(bool take, std::mutex& mm, const Space& sp) {
        if (take) { lock_timed(mm, sp); m = &mm; }
    }
    ~OptLock() { if (m) m->unlock(); }
    OptLock(const OptLock&) = delete;
    OptLock& operator=(const OptLock&) = delete;
};
}  // namespace

// ---------------------------------------------------------------- per-thread visit set
// One visit set per thread, shared by every graph in the process (grown to the largest n seen).
// bitset mode: n/8 bytes + the list of touched ids so that clearing costs O(visited); tags mode:
// uint32 epoch tags (4n bytes, cleared only when the epoch wraps).
namespace {
int g_visit_tags = 0;   // 0 = bitset, 1 = tags
struct VisitSet {
    std::vector<uint64_t> bits;
    std::vector<int32_t> touched;
    std::vector<uint32_t> tag;
    uint32_t epoch = 0;
    bool tags = false;
    void begin(int64_t n) {
        tags = g_visit_tags != 0;
        if (tags) {
            if ((int64_t)tag.size() < n) { tag.assign((size_t)n, 0u); epoch = 0; }
            if (++epoch == 0) { std::fill(tag.begin(), tag.end(), 0u); epoch = 1; }
        } else {
            size_t w = (size_t)((n + 63) / 64);
            if (bits.size() < w) bits.resize(w, 0ull);
        }
    }
    // returns true if v was already visited; marks it otherwise
    inline bool test_and_set(int32_t v) {
        if (tags) {
            if (tag[(size_t)v] == epoch) return true;
            tag[(size_t)v] = epoch;
            return false;
        }
        uint64_t m = 1ull << (v & 63);
        uint64_t& w = bits[(size_t)v >> 6];
        if (w & m) return true;
        w |= m;
        touched.push_back(v);
        return false;
    }
    void end() {
        if (tags) return;
        for (int32_t v : touched) bits[(size_t)v >> 6] = 0ull;
        touched.clear();
    }
};
VisitSet& visit_set() {
    static thread_local VisitSet vs;
    return vs;
}
}  // namespace

void set_visit_mode(const std::string& mode) {
    if (mode == "bitset") g_visit_tags = 0;
    else if (mode == "tags") g_visit_tags = 1;
    else throw std::invalid_argument("visit mode must be 'bitset' or 'tags'");
}
std::string get_visit_mode() { return g_visit_tags ? "tags" : "bitset"; }
size_t FlatGraph::scratch_bytes_per_thread(int64_t n) {
    return g_visit_tags ? (size_t)n * 4 : (size_t)((n + 63) / 64) * 8;
}

FlatGraph::FlatGraph(std::shared_ptr<Space> sp, int R, float alpha, bool keep_pruned)
    : sp_(std::move(sp)), R_(R), alpha_(alpha), keep_pruned_(keep_pruned), n_((int64_t)sp_->n()) {
    if (R <= 0) throw std::invalid_argument("R must be positive");
    adj_.assign((size_t)n_ * R_, -1);
    deg_.assign(n_, 0);
    present_.assign(n_, 0);
    stamp_.assign(n_, -1);
    if (g_prov_on) {
        prov_.assign((size_t)n_ * R_, (uint8_t)PV_BUILD);
        born_.assign((size_t)n_ * R_, (uint8_t)0);
    }
}

void FlatGraph::enable_provenance() {
    if (!prov_.empty()) return;
    prov_.assign((size_t)n_ * R_, (uint8_t)PV_UNKNOWN);
    born_.assign((size_t)n_ * R_, (uint8_t)0);
}

void FlatGraph::set_row_provenance(int64_t u, const uint8_t* pv, const uint8_t* bn) {
    if (prov_.empty()) return;
    const int dg = deg_[u];
    for (int i = 0; i < dg; ++i) {
        prov_[(size_t)u * R_ + i] = pv[i];
        born_[(size_t)u * R_ + i] = bn[i];
    }
}

void FlatGraph::copy_row_from(const FlatGraph& src, int64_t u) {
    const int dg = src.degree(u);
    int32_t* row = adj_.data() + u * R_;
    std::copy(src.nbrs(u), src.nbrs(u) + dg, row);
    for (int i = dg; i < R_; ++i) row[i] = -1;
    deg_[u] = dg;
    stamp_[u] = src.stamp_[u];
    if (!prov_.empty()) {
        if (!src.prov_.empty()) {
            std::copy(src.prov_.begin() + (size_t)u * R_, src.prov_.begin() + (size_t)u * R_ + R_, prov_.begin() + (size_t)u * R_);
            std::copy(src.born_.begin() + (size_t)u * R_, src.born_.begin() + (size_t)u * R_ + R_, born_.begin() + (size_t)u * R_);
        } else {
            std::fill(prov_.begin() + (size_t)u * R_, prov_.begin() + (size_t)u * R_ + R_, (uint8_t)PV_UNKNOWN);
            std::fill(born_.begin() + (size_t)u * R_, born_.begin() + (size_t)u * R_ + R_, (uint8_t)0);
        }
    }
    if (!present_[u]) {
        present_[u] = 1;
        ++n_present_;
    }
}

int64_t FlatGraph::n_edges() const {
    int64_t s = 0;
    for (int64_t i = 0; i < n_; ++i)
        if (present_[i]) s += deg_[i];
    return s;
}

std::vector<int32_t> FlatGraph::nodes() const {
    std::vector<int32_t> out;
    out.reserve(n_present_.load());
    for (int64_t i = 0; i < n_; ++i)
        if (present_[i]) out.push_back((int32_t)i);
    return out;
}

std::vector<int32_t> FlatGraph::in_degrees() const {
    std::vector<int32_t> in(n_, 0);
    for (int64_t u = 0; u < n_; ++u) {
        if (!present_[u]) continue;
        const int32_t* row = nbrs(u);
        for (int i = 0; i < deg_[u]; ++i) in[row[i]]++;
    }
    return in;
}

void FlatGraph::write_row(int64_t u, const int32_t* ids, int cnt, int cls, bool pruned) {
    if (cnt > R_) throw std::runtime_error("set_neighbors: more than R neighbours");
    int32_t* row = adj_.data() + u * R_;
    bool changed = !present_[u] || deg_[u] != cnt;
    for (int i = 0; i < cnt && !changed; ++i) changed |= row[i] != ids[i];
    if (!prov_.empty()) {   // provenance of the new list from the old one (before the row is overwritten)
        static thread_local std::vector<uint8_t> npv, nbn;
        npv.resize(cnt);
        nbn.resize(cnt);
        const int od = present_[u] ? deg_[u] : 0;
        const uint8_t* opv = prov_.data() + (size_t)u * R_;
        const uint8_t* obn = born_.data() + (size_t)u * R_;
        const uint8_t newc = (uint8_t)(cls < 0 ? ins_cls_ : cls);
        const bool flag = pruned && changed && g_change_epoch > 0;
        for (int i = 0; i < cnt; ++i) {
            int j = 0;
            while (j < od && row[j] != ids[i]) ++j;
            if (j < od) {
                npv[i] = (uint8_t)(opv[j] | (flag ? PV_SURVIVOR : 0));
                nbn[i] = obn[j];
            } else {
                npv[i] = newc;
                nbn[i] = born_now();
            }
        }
        std::copy(npv.begin(), npv.end(), prov_.begin() + (size_t)u * R_);
        std::copy(nbn.begin(), nbn.end(), born_.begin() + (size_t)u * R_);
    }
    for (int i = 0; i < cnt; ++i) row[i] = ids[i];
    for (int i = cnt; i < R_; ++i) row[i] = -1;
    deg_[u] = cnt;
    if (changed) stamp_[u] = g_change_epoch;   // stamp only an actual change of the list
    if (!present_[u]) {
        present_[u] = 1;
        ++n_present_;
    }
}

void FlatGraph::set_neighbors_unlocked(int64_t u, const int32_t* ids, int cnt, int cls, bool pruned) {
    write_row(u, ids, cnt, cls, pruned);
}

void FlatGraph::set_neighbors(int64_t u, const int32_t* ids, int cnt, int cls, bool pruned) {
    OptLock lk(concurrent_, lock_of(u), *sp_);
    set_neighbors_unlocked(u, ids, cnt, cls, pruned);
}

void FlatGraph::copy_from(const FlatGraph& o) {
    if (o.sp_.get() != sp_.get()) throw std::runtime_error("copy_from: different Space");
    if (o.R_ != R_) throw std::runtime_error("copy_from: different R");
    adj_ = o.adj_;
    deg_ = o.deg_;
    present_ = o.present_;
    stamp_ = o.stamp_;
    entries_ = o.entries_;
    dead_ = o.dead_;
    if (!o.prov_.empty()) {
        prov_ = o.prov_;
        born_ = o.born_;
    } else if (!prov_.empty()) {
        std::fill(prov_.begin(), prov_.end(), (uint8_t)PV_UNKNOWN);
        std::fill(born_.begin(), born_.end(), (uint8_t)0);
    }
    ins_cls_ = o.ins_cls_;
    n_present_.store(o.n_present_.load());
    alpha_ = o.alpha_;
    keep_pruned_ = o.keep_pruned_;
}

void FlatGraph::remove_nodes(const std::vector<int32_t>& ids) {
    for (int32_t u : ids) {
        if (!present_[u]) continue;
        present_[u] = 0;
        deg_[u] = 0;
        n_present_--;
    }
}

std::unique_ptr<FlatGraph> FlatGraph::copy() const {
    auto g = std::make_unique<FlatGraph>(sp_, R_, alpha_, keep_pruned_);
    g->copy_from(*this);
    return g;
}

// ---------------------------------------------------------------- search
namespace {
struct MinCmp {   // for a min-heap on (d, id)
    bool operator()(const IdDist& a, const IdDist& b) const { return a.d > b.d; }
};
struct MaxCmp {   // for a max-heap on (d, id)
    bool operator()(const IdDist& a, const IdDist& b) const { return a.d < b.d; }
};
}  // namespace

SearchResult FlatGraph::search(const void* q, int ef, int k, const int32_t* entries,
                               int n_entries, bool want_visited) const {
    SearchResult res;
    if (entries == nullptr) {
        entries = entries_.data();
        n_entries = (int)entries_.size();
    }
    if (n_entries == 0) return res;
    if (ef < 1) ef = 1;
    Space& sp = *sp_;
    VisitSet& vs = visit_set();
    vs.begin(n_);
    const bool has_dead = !dead_.empty();

    std::priority_queue<IdDist, std::vector<IdDist>, MinCmp> cand;
    std::priority_queue<IdDist, std::vector<IdDist>, MaxCmp> top;

    // initial entries: all evaluated (duplicates among entries are evaluated once here,
    // but the prototype counts each entry; counting matches since entries are distinct)
    for (int i = 0; i < n_entries; ++i) {
        int32_t e = entries[i];
        float d = sp.dist_q(q, e);
        vs.test_and_set(e);
        if (want_visited) {
            res.vis_ids.push_back(e);
            res.vis_d.push_back(d);
        }
        cand.push({e, d});
        if (!has_dead || !dead_[e]) top.push({e, d});
    }
    while ((int)top.size() > ef) top.pop();

    std::vector<int32_t> newv, nbbuf;
    newv.reserve(R_);
    nbbuf.resize(R_);
    while (!cand.empty()) {
        IdDist cur = cand.top();
        cand.pop();
        if ((int)top.size() >= ef && cur.d > top.top().d) break;
        const int32_t* nb;
        int dg;
        if (concurrent_) {   // snapshot the list under its lock
            OptLock lk(true, lock_of(cur.id), sp);
            if (!present_[cur.id]) continue;
            dg = deg_[cur.id];
            std::copy(nbrs(cur.id), nbrs(cur.id) + dg, nbbuf.data());
            nb = nbbuf.data();
        } else {
            if (!present_[cur.id]) continue;
            nb = nbrs(cur.id);
            dg = deg_[cur.id];
        }
        newv.clear();
        for (int i = 0; i < dg; ++i) {
            int32_t v = nb[i];
            if (!vs.test_and_set(v)) newv.push_back(v);
        }
        if (newv.empty()) continue;
        for (int32_t v : newv) {
            float dv = sp.dist_q(q, v);
            if (want_visited) {
                res.vis_ids.push_back(v);
                res.vis_d.push_back(dv);
            }
            if ((int)top.size() < ef || dv < top.top().d) {
                cand.push({v, dv});
                if (!has_dead || !dead_[v]) {
                    top.push({v, dv});
                    if ((int)top.size() > ef) top.pop();
                }
            }
        }
    }
    vs.end();
    // extract sorted ascending
    std::vector<IdDist> out;
    out.reserve(top.size());
    while (!top.empty()) {
        out.push_back(top.top());
        top.pop();
    }
    std::reverse(out.begin(), out.end());   // popped in descending order
    size_t m = out.size();
    if (k > 0 && (size_t)k < m) m = (size_t)k;
    res.ids.resize(m);
    res.dists.resize(m);
    for (size_t i = 0; i < m; ++i) {
        res.ids[i] = out[i].id;
        res.dists[i] = out[i].d;
    }
    return res;
}

// ---------------------------------------------------------------- instrumented search
SearchTrace FlatGraph::search_traced(const void* q, int ef, int k, const int32_t* entries, int n_entries,
                                     float radius) const {
    using clk = std::chrono::steady_clock;
    auto ns = [](clk::time_point a, clk::time_point b) {
        return (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
    };
    SearchTrace tr;
    if (entries == nullptr) {
        entries = entries_.data();
        n_entries = (int)entries_.size();
    }
    if (n_entries == 0) return tr;
    if (ef < 1) ef = 1;
    Space& sp = *sp_;
    VisitSet& vs = visit_set();
    const clk::time_point t_start = clk::now();
    vs.begin(n_);
    std::priority_queue<IdDist, std::vector<IdDist>, MinCmp> cand;
    std::priority_queue<IdDist, std::vector<IdDist>, MaxCmp> top;
    float best = INFINITY;
    auto nav_check = [&](clk::time_point now) {
        if (tr.nav_hops < 0 && radius >= 0.f && best <= radius) {
            tr.nav_hops = tr.hops;
            tr.nav_dcs = tr.dcs;
            tr.nav_ns = ns(t_start, now);
        }
    };
    for (int i = 0; i < n_entries; ++i) {
        int32_t e = entries[i];
        float d = sp.dist_q(q, e);
        tr.dcs++;
        vs.test_and_set(e);
        tr.vis_ids.push_back(e);
        tr.vis_parent.push_back(-1);
        best = std::min(best, d);
        cand.push({e, d});
        top.push({e, d});
    }
    while ((int)top.size() > ef) top.pop();
    nav_check(clk::now());
    std::vector<int32_t> newv;
    std::vector<float> newd;
    newv.reserve(R_);
    newd.reserve(R_);
    while (!cand.empty()) {
        clk::time_point t0 = clk::now();
        IdDist cur = cand.top();
        cand.pop();
        bool stop = (int)top.size() >= ef && cur.d > top.top().d;
        clk::time_point t1 = clk::now();
        tr.queue_ns += ns(t0, t1);
        if (stop) break;
        if (!present_[cur.id]) continue;
        const int32_t* nb = nbrs(cur.id);
        const int dg = deg_[cur.id];
        newv.clear();
        for (int i = 0; i < dg; ++i) {
            int32_t v = nb[i];
            if (!vs.test_and_set(v)) newv.push_back(v);
        }
        clk::time_point t2 = clk::now();
        tr.visit_ns += ns(t1, t2);
        tr.hops++;
        tr.expanded.push_back(cur.id);
        tr.hop_dcs.push_back((int32_t)newv.size());
        if (newv.empty()) continue;
        newd.resize(newv.size());
        for (size_t i = 0; i < newv.size(); ++i) newd[i] = sp.dist_q(q, newv[i]);
        clk::time_point t3 = clk::now();
        tr.kernel_ns += ns(t2, t3);
        tr.dcs += (int64_t)newv.size();
        for (size_t i = 0; i < newv.size(); ++i) {
            int32_t v = newv[i];
            float dv = newd[i];
            tr.vis_ids.push_back(v);
            tr.vis_parent.push_back(cur.id);
            best = std::min(best, dv);
            if ((int)top.size() < ef || dv < top.top().d) {
                cand.push({v, dv});
                top.push({v, dv});
                if ((int)top.size() > ef) top.pop();
            }
        }
        clk::time_point t4 = clk::now();
        tr.queue_ns += ns(t3, t4);
        nav_check(t4);
    }
    vs.end();
    std::vector<IdDist> out;
    out.reserve(top.size());
    while (!top.empty()) {
        out.push_back(top.top());
        top.pop();
    }
    std::reverse(out.begin(), out.end());
    size_t m = out.size();
    if (k > 0 && (size_t)k < m) m = (size_t)k;
    tr.ids.resize(m);
    tr.dists.resize(m);
    for (size_t i = 0; i < m; ++i) {
        tr.ids[i] = out[i].id;
        tr.dists[i] = out[i].d;
    }
    tr.total_ns = ns(t_start, clk::now());
    return tr;
}

// ---------------------------------------------------------------- prune
std::vector<IdDist> FlatGraph::prune(int64_t u, const int32_t* cids, const float* cds, int64_t cnt) const {
    std::vector<int64_t> order(cnt);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return cds[a] < cds[b]; });
    std::vector<IdDist> sel;
    sel.reserve(R_);
    std::vector<IdDist> pruned;
    Space& sp = *sp_;
    const float alpha = alpha_;
    for (int64_t oi = 0; oi < cnt; ++oi) {
        int32_t c = cids[order[oi]];
        float dc = cds[order[oi]];
        if ((int64_t)c == u) continue;
        if (!sel.empty()) {
            // one batched d(c, sel) per candidate, all |sel| distances counted
            bool dominated = false;
            const void* xc = sp.row(c);
            sp.count(sel.size());
            for (const IdDist& s : sel) {
                float ds = sp.dist_raw(xc, sp.row(s.id));
                if (dc >= alpha * ds) dominated = true;
            }
            if (dominated) {
                if (keep_pruned_) pruned.push_back({c, dc});
                continue;
            }
        }
        sel.push_back({c, dc});
        if ((int)sel.size() >= R_) break;
    }
    if (keep_pruned_ && (int)sel.size() < R_) {
        for (size_t i = 0; i < pruned.size() && (int)sel.size() < R_; ++i) sel.push_back(pruned[i]);
    }
    return sel;
}

// ---------------------------------------------------------------- reverse edges
void FlatGraph::add_reverse_edges(int64_t u, const std::vector<IdDist>& nb) {
    Space& sp = *sp_;
    std::vector<int32_t> cand;
    std::vector<float> cd;
    for (const IdDist& e : nb) {
        int32_t v = e.id;
        // v's list is read, possibly re-pruned and written under v's lock (prune reads no
        // adjacency, only vectors)
        OptLock lk(concurrent_, lock_of(v), sp);
        if (!present_[v]) continue;
        int32_t* row = adj_.data() + (int64_t)v * R_;
        int dg = deg_[v];
        bool have = false;
        for (int i = 0; i < dg; ++i)
            if (row[i] == (int32_t)u) { have = true; break; }
        if (have) continue;
        if (dg < R_) {
            row[dg] = (int32_t)u;
            deg_[v] = dg + 1;
            stamp_[v] = g_change_epoch;
            if (!prov_.empty()) {   // reverse edges created while building a segment are part of the build
                prov_[(size_t)v * R_ + dg] = (uint8_t)(ins_cls_ == PV_BUILD ? PV_BUILD : PV_REVERSE);
                born_[(size_t)v * R_ + dg] = born_now();
            }
        } else {
            MB_PHASE(sp, PH_INS_REVERSE_PRUNE);
            cand.assign(row, row + dg);
            cand.push_back((int32_t)u);
            cd.resize(cand.size());
            sp.count(cand.size());
            const void* xv = sp.row(v);
            for (size_t i = 0; i < cand.size(); ++i) cd[i] = sp.dist_raw(xv, sp.row(cand[i]));
            std::vector<IdDist> np = prune(v, cand.data(), cd.data(), (int64_t)cand.size());
            std::vector<int32_t>& ids = cand;   // reuse: the pruned ids (cand is not needed any more)
            ids.resize(np.size());
            for (size_t i = 0; i < np.size(); ++i) ids[i] = np[i].id;
            write_row(v, ids.data(), (int)ids.size(), ins_cls_ == PV_BUILD ? PV_BUILD : PV_REVERSE, true);
        }
    }
}

// ---------------------------------------------------------------- insert / build
void FlatGraph::insert(int64_t u, int ef_c) {
    if (n_present_.load() == 0) {
        set_neighbors(u, nullptr, 0);
        entries_.assign(1, (int32_t)u);
        return;
    }
    const void* q = sp_->row(u);
    SearchResult r;
    {
        MB_PHASE(*sp_, PH_INS_SEARCH);
        r = search(q, ef_c, 0, nullptr, 0, false);   // candidates = top-ef (use_visited=False)
    }
    std::vector<IdDist> sel;
    std::vector<int32_t> ids;
    {
        MB_PHASE(*sp_, PH_INS_PRUNE);
        sel = prune(u, r.ids.data(), r.dists.data(), (int64_t)r.ids.size());
        ids.resize(sel.size());
        for (size_t i = 0; i < sel.size(); ++i) ids[i] = sel[i].id;
    }
    {
        MB_PHASE(*sp_, PH_INS_SET);
        set_neighbors(u, ids.data(), (int)ids.size());
    }
    MB_PHASE(*sp_, PH_INS_REVERSE);
    add_reverse_edges(u, sel);
}

void FlatGraph::insert_many(const std::vector<int32_t>& order, int ef_c, int threads, int batch) {
    const int64_t m = (int64_t)order.size();
    int64_t start = 0;
    if (n_present_.load() == 0 && m > 0) {   // the first point alone: it becomes the entry
        insert(order[0], ef_c);
        start = 1;
    }
    if (threads < 1) threads = 1;
    if (batch < 1) batch = 1;
    if (threads == 1) {
        for (int64_t i = start; i < m; ++i) insert(order[i], ef_c);
        return;
    }
    if (!locks_) locks_.reset(new std::mutex[MB_LOCK_STRIPES]);
    concurrent_ = true;
    for (int64_t b0 = start; b0 < m; b0 += batch) {
        const int64_t b1 = std::min(m, b0 + batch);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 1)
        for (int64_t i = b0; i < b1; ++i) insert(order[i], ef_c);
    }
    concurrent_ = false;
}

void FlatGraph::build(const std::vector<int32_t>& ids_in, int ef_c, uint64_t seed, const std::string& entry, int threads,
                      int batch) {
    if (n_present_.load() != 0) throw std::runtime_error("build: graph is not empty");
    std::vector<int32_t> order(ids_in);
    PortableRng rng(seed);
    rng.shuffle(order);
    if ((entry == "medoid" || entry == "medoid_sample") && !order.empty()) {
        // 'medoid': exact approximate-medoid = the point nearest to the mean of ALL ids.
        // 'medoid_sample': the prototype's variant, nearest to the mean of a 5000-point sample
        // (sample-dependent: at 10K it picks the exact medoid only half of the time).
        // Neither is counted as distance computations (as in the prototype).
        std::vector<int32_t> samp;
        if (entry == "medoid" || ids_in.size() <= 5000) samp = ids_in;
        else samp = rng.sample(ids_in, 5000);
        const size_t d = sp_->d();
        std::vector<double> mean(d, 0.0);
        std::vector<float> xf(d);
        for (int32_t s : samp) {
            sp_->row_f32(s, xf.data());   // dequantised row (identity for float32)
            for (size_t j = 0; j < d; ++j) mean[j] += xf[j];
        }
        std::vector<float> meanf(d);
        for (size_t j = 0; j < d; ++j) meanf[j] = (float)(mean[j] / (double)samp.size());
        int32_t m = samp[0];
        float best = INFINITY;
        for (int32_t s : samp) {
            float dd = sp_->dist_f32_raw(meanf.data(), s);
            if (dd < best) { best = dd; m = s; }
        }
        std::vector<int32_t> o2;
        o2.reserve(order.size());
        o2.push_back(m);
        for (int32_t v : order)
            if (v != m) o2.push_back(v);
        order.swap(o2);
    } else if (entry != "first") {
        throw std::invalid_argument("build: entry must be 'medoid', 'medoid_sample' or 'first'");
    }
    insert_many(order, ef_c, threads, batch);
    if (!order.empty()) entries_.assign(1, order[0]);
}

}  // namespace mb
