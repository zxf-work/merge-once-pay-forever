#include "hnsw_wrap.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <queue>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include "omp_shim.h"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wsign-compare"
#include "hnswlib/hnswlib.h"
#pragma GCC diagnostic pop

namespace mb {

static thread_local uint64_t t_hnsw_dcs = 0;
uint64_t hnsw_thread_dcs() { return t_hnsw_dcs; }

namespace {
struct DistParam {
    hnswlib::DISTFUNC<float> inner;
    const void* inner_param;
    size_t dim;
};
float counted_dist(const void* a, const void* b, const void* p) {
    const DistParam* dp = (const DistParam*)p;
    ++t_hnsw_dcs;
    return dp->inner(a, b, dp->inner_param);
}
float mb_dist(const void* a, const void* b, const void* p) {
    return l2sq((const float*)a, (const float*)b, *(const size_t*)p);
}
// any dtype through the Space's own kernel (uint8 int32 kernel, int8 affine kernel)
float space_dist(const void* a, const void* b, const void* p) { return ((const Space*)p)->dist_raw(a, b); }

// External storage: hnswlib's per-element "vector" is its own 8-byte label; the distance
// function resolves labels into rows of the shared Space (no vector copy inside hnswlib). A
// query is passed as the sentinel label EXT_QUERY with the query vector in a thread-local slot.
constexpr uint64_t EXT_QUERY = ~0ull;
thread_local const void* t_ext_query = nullptr;
float ext_dist(const void* a, const void* b, const void* p) {
    const Space* sp = (const Space*)p;
    const uint64_t la = *(const uint64_t*)a, lb = *(const uint64_t*)b;
    const void* va = la == EXT_QUERY ? t_ext_query : sp->row((size_t)la);
    const void* vb = lb == EXT_QUERY ? t_ext_query : sp->row((size_t)lb);
    return sp->dist_raw(va, vb);
}
}  // namespace

// SpaceInterface whose distance function counts into the thread-local counter and forwards to
// hnswlib's own L2 kernel (float32, kernel="hnswlib"), the harness float kernel (kernel="mb"),
// the Space's uint8 / int8 kernel, or ext_dist in external-storage mode.
struct HnswIndex::CountedSpace : public hnswlib::SpaceInterface<float> {
    std::unique_ptr<hnswlib::SpaceInterface<float>> inner;
    size_t dim, data_size;
    DistParam param;
    bool external;
    CountedSpace(const Space& sp, const std::string& kernel, bool ext) : dim(sp.d()), external(ext) {
        if (kernel != "hnswlib" && kernel != "mb") throw std::invalid_argument("kernel must be 'hnswlib' or 'mb'");
        if (ext) {
            data_size = sizeof(uint64_t);
            param.inner = ext_dist;
            param.inner_param = &sp;
        } else {
            data_size = sp.row_bytes();
            if (!sp.is_f32()) {
                param.inner = space_dist;
                param.inner_param = &sp;
            } else if (kernel == "hnswlib") {
                inner = std::make_unique<hnswlib::L2Space>(dim);
                param.inner = inner->get_dist_func();
                param.inner_param = inner->get_dist_func_param();
            } else {
                param.inner = mb_dist;
                param.inner_param = &dim;
            }
        }
        param.dim = dim;
    }
    bool nocount = false;   // MB_HNSW_NOCOUNT=1 (calibration only): hand hnswlib the raw kernel, dcs = 0
    size_t get_data_size() override { return data_size; }
    hnswlib::DISTFUNC<float> get_dist_func() override { return nocount ? param.inner : counted_dist; }
    void* get_dist_func_param() override { return nocount ? const_cast<void*>(param.inner_param) : (void*)&param; }
};

HnswIndex::HnswIndex(std::shared_ptr<Space> sp, int M, int ef_construction, int64_t max_elements, uint64_t seed,
                     const std::string& kernel, bool external_storage)
    : sp_(std::move(sp)), M_(M), efc_(ef_construction), kernel_(kernel), external_(external_storage) {
    if (max_elements <= 0) max_elements = (int64_t)sp_->n();
    cspace_ = std::make_unique<CountedSpace>(*sp_, kernel, external_storage);
    if (const char* e = std::getenv("MB_HNSW_NOCOUNT")) cspace_->nocount = (e[0] == '1');
    hnsw_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(cspace_.get(), (size_t)max_elements, (size_t)M,
                                                               (size_t)ef_construction, (size_t)seed);
}

HnswIndex::~HnswIndex() = default;

std::unique_ptr<HnswIndex> HnswIndex::load(std::shared_ptr<Space> sp, const std::string& path, const std::string& kernel,
                                           bool external_storage) {
    auto idx = std::unique_ptr<HnswIndex>(new HnswIndex(sp, 16, 100, 1, 100, kernel, external_storage));
    idx->hnsw_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(idx->cspace_.get(), path, false, 0, false);
    idx->M_ = (int)idx->hnsw_->M_;
    idx->efc_ = (int)idx->hnsw_->ef_construction_;
    return idx;
}

void HnswIndex::save(const std::string& path) const { hnsw_->saveIndex(path); }

uint64_t HnswIndex::add_items(const std::vector<int32_t>& ids, int threads, bool replace_deleted) {
    const size_t need = hnsw_->cur_element_count + ids.size();
    if (need > hnsw_->max_elements_) hnsw_->resizeIndex(need);
    if (threads < 1) threads = 1;
    std::atomic<uint64_t> total{0};
    const int64_t m = (int64_t)ids.size();
    const Space& sp = *sp_;
    hnswlib::HierarchicalNSW<float>* h = hnsw_.get();
#pragma omp parallel num_threads(threads)
    {
        uint64_t c0 = t_hnsw_dcs;
#pragma omp for schedule(dynamic, 64)
        for (int64_t i = 0; i < m; ++i) {
            const uint64_t lab = (uint64_t)ids[i];   // external storage: the element's "vector" is its label
            h->addPoint(external_ ? (const void*)&lab : sp.row((size_t)ids[i]), (hnswlib::labeltype)ids[i], replace_deleted);
        }
        total += t_hnsw_dcs - c0;
    }
    return total.load();
}

void HnswIndex::search_one(const void* q, int ef, int k, int64_t entry, std::vector<int64_t>& ids,
                           std::vector<float>& d) const {
    using namespace hnswlib;
    ids.clear();
    d.clear();
    HierarchicalNSW<float>* h = hnsw_.get();
    if (h->cur_element_count == 0) return;
    if (ef < k) ef = k;
    const uint64_t sentinel = EXT_QUERY;
    if (external_) {   // the query travels as the sentinel label, the vector in the thread-local slot
        t_ext_query = q;
        q = &sentinel;
    }
    tableint cur;
    if (entry < 0) {
        // hnswlib::searchKnn's greedy descent (counts hops / list sizes exactly as hnswlib does)
        cur = h->enterpoint_node_;
        float curdist = h->fstdistfunc_(q, h->getDataByInternalId(cur), h->dist_func_param_);
        for (int level = h->maxlevel_; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                unsigned int* data = (unsigned int*)h->get_linklist(cur, level);
                int size = h->getListCount(data);
                h->metric_hops++;
                h->metric_distance_computations += size;
                tableint* datal = (tableint*)(data + 1);
                for (int i = 0; i < size; i++) {
                    tableint cand = datal[i];
                    float dd = h->fstdistfunc_(q, h->getDataByInternalId(cand), h->dist_func_param_);
                    if (dd < curdist) {
                        curdist = dd;
                        cur = cand;
                        changed = true;
                    }
                }
            }
        }
    } else {
        auto it = h->label_lookup_.find((labeltype)entry);
        if (it == h->label_lookup_.end()) throw std::runtime_error("HnswIndex: entry label not in index");
        cur = it->second;
    }
    // with deletions: hnswlib's filtered search (dead elements expanded, never returned; same as searchKnn)
    auto top = h->num_deleted_ ? h->template searchBaseLayerST<false, true>(cur, q, (size_t)ef)
                               : h->template searchBaseLayerST<true, true>(cur, q, (size_t)ef);
    while (top.size() > (size_t)k) top.pop();
    const size_t m = top.size();
    ids.resize(m);
    d.resize(m);
    for (size_t i = m; i-- > 0;) {
        ids[i] = (int64_t)h->getExternalLabel(top.top().second);
        d[i] = top.top().first;
        top.pop();
    }
}

namespace {
void init_out(HnswSearchOut& o, int64_t nq, int k) {
    o.ids.assign((size_t)nq * k, -1);
    o.dists.assign((size_t)nq * k, INFINITY);
    o.dcs.assign(nq, 0);
    o.ns.assign(nq, 0);
    o.hops.assign(nq, -1);
    o.list_dcs.assign(nq, -1);
}
void put_out(HnswSearchOut& o, int64_t i, int k, const std::vector<int64_t>& ids, const std::vector<float>& d) {
    for (size_t j = 0; j < ids.size() && (int)j < k; ++j) {
        o.ids[(size_t)i * k + j] = ids[j];
        o.dists[(size_t)i * k + j] = d[j];
    }
}
}  // namespace

HnswSearchOut HnswIndex::search_batch(const float* Q, int64_t nq, int ef, int k, const int32_t* entries, int n_entries,
                                      int threads) const {
    HnswSearchOut o;
    init_out(o, nq, k);
    const int64_t entry = (entries != nullptr && n_entries > 0) ? (int64_t)entries[0] : -1;
    if (threads < 1) threads = 1;
    const size_t d = sp_->d();
    const bool per_query_metrics = threads == 1;
    const Space& sp = *sp_;
#pragma omp parallel num_threads(threads)
    {
        std::vector<int64_t> ids;
        std::vector<float> dd;
        NativeQuery nq_;
#pragma omp for schedule(dynamic, 16)
        for (int64_t i = 0; i < nq; ++i) {
            const void* q = nq_.get(sp, Q + (size_t)i * d);
            uint64_t c0 = t_hnsw_dcs;
            uint64_t h0 = 0, l0 = 0;
            if (per_query_metrics) {
                h0 = (uint64_t)hnsw_->metric_hops.load();
                l0 = (uint64_t)hnsw_->metric_distance_computations.load();
            }
            auto t0 = std::chrono::steady_clock::now();
            search_one(q, ef, k, entry, ids, dd);
            auto t1 = std::chrono::steady_clock::now();
            o.dcs[i] = (int64_t)(t_hnsw_dcs - c0);
            o.ns[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            if (per_query_metrics) {
                o.hops[i] = (int64_t)((uint64_t)hnsw_->metric_hops.load() - h0);
                o.list_dcs[i] = (int64_t)((uint64_t)hnsw_->metric_distance_computations.load() - l0);
            }
            put_out(o, i, k, ids, dd);
        }
    }
    return o;
}

HnswSearchOut search_separate(const float* Q, int64_t nq, int ef, int k, const std::vector<const HnswIndex*>& idx,
                              int threads) {
    HnswSearchOut o;
    init_out(o, nq, k);
    if (idx.empty()) return o;
    const Space& sp = *idx[0]->space();
    const size_t d = sp.d();
    for (const HnswIndex* x : idx)
        if (x->space()->d() != d || x->space()->dtype() != sp.dtype())
            throw std::invalid_argument("search_separate: dimension/dtype mismatch");
    if (threads < 1) threads = 1;
#pragma omp parallel num_threads(threads)
    {
        std::vector<int64_t> ids, all_ids;
        std::vector<float> dd, all_d;
        std::vector<size_t> order;
        NativeQuery nq_;
#pragma omp for schedule(dynamic, 16)
        for (int64_t i = 0; i < nq; ++i) {
            const void* q = nq_.get(sp, Q + (size_t)i * d);
            uint64_t c0 = t_hnsw_dcs;
            auto t0 = std::chrono::steady_clock::now();
            all_ids.clear();
            all_d.clear();
            for (const HnswIndex* x : idx) {
                x->search_one(q, ef, k, -1, ids, dd);
                all_ids.insert(all_ids.end(), ids.begin(), ids.end());
                all_d.insert(all_d.end(), dd.begin(), dd.end());
            }
            order.resize(all_ids.size());
            for (size_t j = 0; j < order.size(); ++j) order[j] = j;
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return all_d[a] < all_d[b]; });
            ids.clear();
            dd.clear();
            for (size_t j = 0; j < order.size() && (int)j < k; ++j) {
                ids.push_back(all_ids[order[j]]);
                dd.push_back(all_d[order[j]]);
            }
            auto t1 = std::chrono::steady_clock::now();
            o.dcs[i] = (int64_t)(t_hnsw_dcs - c0);
            o.ns[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            put_out(o, i, k, ids, dd);
        }
    }
    return o;
}

// ---- E4: shared-threshold multi-segment search ---------------------------------------------------------------------
//
// What Lucene does. Written from memory of apache/lucene 9.10+ (HnswGraphSearcher, TopKnnCollector,
// MultiLeafKnnCollector, BlockingFloatHeap); the sources were NOT downloaded or re-read for this change, so verify
// before quoting any detail in the paper:
//  * KnnFloatVectorQuery searches every leaf (segment) with a per-leaf TopKnnCollector of size k. Lucene's k is also
//    the beam: HnswGraphSearcher keeps the best k results and has no separate ef (Elasticsearch's num_candidates is
//    passed as this k).
//  * Since 9.10 the per-leaf collectors are wrapped in a MultiLeafKnnCollector that shares a global heap of the best k
//    similarities (BlockingFloatHeap). Its minCompetitiveSimilarity() is -inf until the leaf has collected k results
//    itself, then  max(local k-th best, min(nonCompetitiveQueue.peek(), cachedGlobalMinSim)),  where
//    nonCompetitiveQueue keeps the leaf's best max(1, round((1 - greediness) * k)) similarities (greediness default
//    0.9). The leaf pushes its collected similarities into the global heap when it first reaches k results and then
//    every 256 visited nodes (interval 0xff), and refreshes cachedGlobalMinSim at those points.
//  * HnswGraphSearcher.searchLevel stops when the best open candidate is below minCompetitiveSimilarity and only
//    enqueues/collects neighbours above it. Upper levels are searched with their own size-1 collector (no shared bound).
//  * With an executor the leaves run concurrently; without one, in leaf order.
//
// What is implemented here (distances: smaller is better):
//  * Segments are searched sequentially (search_separate_shared's order) with one global max-heap G of capacity K
//    (K = ef by default = Lucene's collector size; K = max(shared_k, k) if shared_k > 0) holding the best live results
//    collected so far over all segments; the answer is the top-k of G.
//  * Upper levels: hnswlib's greedy descent, unbounded (as search_one and as Lucene). Layer 0: the loop of hnswlib's
//    searchBaseLayerST (its non-bare-bone form: deleted nodes are expanded but never collected), whose local bound
//        b_loc = (|beam| == ef) ? beam max : +inf
//    is replaced by
//      greediness < 0 (plain shared bound, the E4 operator default):  b = min(b_loc, G full ? G max : +inf)
//      0 <= greediness <= 1 (Lucene's formula):  b = +inf until this segment's beam has been full once, then
//                                               b = min(b_loc, max(nc, G full ? G max : +inf)),
//                                               nc = this segment's max(1, round((1-greediness) ef))-th best distance.
//    The search stops when the best open candidate is > b; a neighbour is enqueued (and, if live, collected into the
//    beam and offered to G) only when its distance is < b. Every distance evaluation is counted.
//  * Deviations from Lucene: (1) the plain mode applies the global bound from a segment's first node on, before the
//    segment has k results of its own, and has no local floor (Lucene with greediness = 1.0 still keeps the leaf's own
//    best result as a floor, nonCompetitiveQueue of size 1, and waits for k local results); greediness >= 0 reproduces
//    both. (2) G is updated after every collected node, not every 256 visits: tighter (cheaper) than Lucene inside a
//    segment, identical across sequentially searched segments. (3) Sequential segments only (concurrent leaves see a
//    looser bound). (4) hnswlib graphs and hnswlib's beam rule (expand while candidate <= bound), not Lucene's
//    (candidate >= bound in similarity): ties only. (5) A deleted layer-0 entry is expanded without a distance, as
//    hnswlib does (Lucene scores it).
//  * Check: with K so large that G never fills, results and dcs equal search_separate (ties at the k-th distance may be
//    ordered differently: G breaks ties by label, search_separate by segment order).
struct SharedTopK {
    size_t cap = 0;
    std::vector<std::pair<float, int64_t>> h;   // max-heap by (distance, label)
    void reset(size_t c) {
        cap = c;
        h.clear();
    }
    float bound() const { return h.size() >= cap ? h.front().first : INFINITY; }
    void offer(float d, int64_t label) {
        if (h.size() < cap) {
            h.emplace_back(d, label);
            std::push_heap(h.begin(), h.end());
        } else if (d < h.front().first) {
            std::pop_heap(h.begin(), h.end());
            h.back() = {d, label};
            std::push_heap(h.begin(), h.end());
        }
    }
};

// ---- E4b: Lucene 9.10-10.2 synchronisation of the shared bound (sync_mode 1, "--shared_sync lucene") --------------
// Source read on 2026-11-20 (apache/lucene tag releases/lucene/10.2.0; 9.10.0 and 9.12 were checked for the
// same lines): lucene/core/src/java/org/apache/lucene/search/knn/MultiLeafKnnCollector.java
//   L34-35   DEFAULT_GREEDINESS = 0.9f, DEFAULT_INTERVAL = 0xff
//   L89-91   nonCompetitiveQueue = FloatHeap(max(1, round((1 - greediness) * k))); updatesQueue = FloatHeap(k)
//   L95-123  collect(): subCollector.collect; firstKResultsCollected = !kResultsCollected && numCollected() == k;
//            updatesQueue.offer(sim); nonCompetitiveQueue.offer(sim); if kResultsCollected and (firstKResultsCollected
//            or (visitedCount() & interval) == 0): push all of updatesQueue into the global heap and
//            cachedGlobalMinSim = globalSimilarityQueue.offer(...) (the global heap's minimum, util/hnsw/
//            BlockingFloatHeap.java L78-96: heap[1], also when the heap is not full)
//   L126-133 minCompetitiveSimilarity(): -inf until kResultsCollected, then
//            max(subCollector.minCompetitiveSimilarity(), min(nonCompetitiveQueue.peek(), cachedGlobalMinSim))
// search/knn/TopKnnCollectorManager.java (10.2.0) L39-61: one BlockingFloatHeap(k) per query when there is more than
// one leaf; every leaf gets MultiLeafKnnCollector(k, heap, TopKnnCollector(k)): collector size, beam and global heap
// are all the query k. util/hnsw/HnswGraphSearcher.java (10.2.0) L192-229: the upper-level descent calls
// incVisitedCount on the same collector (entry + every newly scored neighbour); L239-310 searchLevel: incVisitedCount
// per scored node, then collect if accepted; the bound is re-read when collect() returns true.
// Implemented here: a bound heap separate from the result heap, written only at syncs; per segment a pending top-K
// (updatesQueue), a cached snapshot (+inf until the segment's first sync), and a visit counter that counts every
// distance of the segment (hnswlib descent + layer 0). Sync on the first-k collect and on a collect at visits % 256 == 0;
// the pending values of a segment are never flushed at its end (as in Lucene). The bound is
//   +inf until the segment's beam has been full once, then min(local ef-th, max(nc, cached)).
// Remaining differences: hnswlib's descent scores every neighbour (no visited set), so the visit counter can run a little
// ahead of Lucene's; tie handling (Lucene's nextUp / shouldExploreMinSim) is hnswlib's; segments run sequentially.
struct SharedSync {
    SharedTopK bound_heap;    // the global BlockingFloatHeap(K): written only at syncs (labels unused)
    std::vector<float> pending;   // max-heap: the best K distances of this segment since its last sync (updatesQueue)
    size_t cap = 0;
    float cached = INFINITY;      // this segment's cachedGlobalMinSim (+inf distance = -inf similarity)
    uint64_t visits = 0;          // this segment's visitedCount (descent + layer 0)
    uint64_t n_sync = 0;
    void reset_query(size_t c) {
        cap = c;
        bound_heap.reset(c);
    }
    void reset_segment() {
        pending.clear();
        cached = INFINITY;
        visits = 0;
    }
    void offer_pending(float d) {
        if (pending.size() < cap) {
            pending.push_back(d);
            std::push_heap(pending.begin(), pending.end());
        } else if (d < pending.front()) {
            std::pop_heap(pending.begin(), pending.end());
            pending.back() = d;
            std::push_heap(pending.begin(), pending.end());
        }
    }
    void sync() {
        for (float d : pending) bound_heap.offer(d, -1);
        pending.clear();
        cached = bound_heap.h.empty() ? INFINITY : bound_heap.h.front().first;
        ++n_sync;
    }
};

namespace {
template <bool kFilter>
void layer0_shared(hnswlib::HierarchicalNSW<float>* h, hnswlib::tableint ep_id, const void* q, size_t ef, SharedTopK& g,
                   double greediness, SharedSync* ss) {
    using namespace hnswlib;
    using P = std::pair<float, tableint>;
    using PQ = std::priority_queue<P, std::vector<P>, HierarchicalNSW<float>::CompareByFirst>;
    VisitedList* vl = h->visited_list_pool_->getFreeVisitedList();
    vl_type* visited = vl->mass;
    const vl_type tag = vl->curV;
    PQ top, cand;   // top: max-heap of the beam; cand: open candidates keyed by -distance
    const bool lucene = greediness >= 0;
    const size_t n_nc = lucene ? std::max<size_t>(1, (size_t)std::lround((1.0 - greediness) * (double)ef)) : 0;
    std::priority_queue<float> nc;   // the n_nc best local distances (top = n_nc-th best)
    bool k_collected = false;
    auto collect = [&](float d, tableint id) {
        top.emplace(d, id);
        g.offer(d, (int64_t)h->getExternalLabel(id));
        if (lucene) {
            if (nc.size() < n_nc) nc.push(d);
            else if (d < nc.top()) {
                nc.pop();
                nc.push(d);
            }
        }
        while (top.size() > ef) top.pop();
        if (ss) {   // E4b Lucene synchronisation (MultiLeafKnnCollector.collect, 10.2.0 L95-123)
            const bool first = !k_collected && top.size() == ef;
            if (first) k_collected = true;
            ss->offer_pending(d);
            if (k_collected && (first || (ss->visits & 0xff) == 0)) ss->sync();
            return;
        }
        if (top.size() == ef) k_collected = true;
    };
    auto bound = [&]() -> float {
        const float bl = top.size() == ef ? top.top().first : INFINITY;
        if (ss) return k_collected ? std::min(bl, std::max(nc.top(), ss->cached)) : INFINITY;
        if (!lucene) return std::min(bl, g.bound());
        if (!k_collected) return INFINITY;
        return std::min(bl, std::max(nc.top(), g.bound()));
    };
    bool skip_stop = false;
    if (!kFilter || !h->isMarkedDeleted(ep_id)) {
        const float d = h->fstdistfunc_(q, h->getDataByInternalId(ep_id), h->dist_func_param_);
        if (ss) ++ss->visits;
        collect(d, ep_id);
        cand.emplace(-d, ep_id);
    } else {   // hnswlib: a deleted entry is expanded without computing its distance
        cand.emplace(-std::numeric_limits<float>::max(), ep_id);
        skip_stop = true;
    }
    visited[ep_id] = tag;
    while (!cand.empty()) {
        const P cp = cand.top();
        if (!skip_stop && -cp.first > bound()) break;
        skip_stop = false;
        cand.pop();
        int* data = (int*)h->get_linklist0(cp.second);
        const size_t size = h->getListCount((linklistsizeint*)data);
        h->metric_hops++;
        h->metric_distance_computations += size;
#ifdef USE_SSE
        _mm_prefetch((char*)(visited + *(data + 1)), _MM_HINT_T0);
        _mm_prefetch((char*)(visited + *(data + 1) + 64), _MM_HINT_T0);
        _mm_prefetch(h->data_level0_memory_ + (*(data + 1)) * h->size_data_per_element_ + h->offsetData_, _MM_HINT_T0);
        _mm_prefetch((char*)(data + 2), _MM_HINT_T0);
#endif
        for (size_t j = 1; j <= size; j++) {
            const int cid = *(data + j);
#ifdef USE_SSE
            _mm_prefetch((char*)(visited + *(data + j + 1)), _MM_HINT_T0);
            _mm_prefetch(h->data_level0_memory_ + (*(data + j + 1)) * h->size_data_per_element_ + h->offsetData_,
                         _MM_HINT_T0);
#endif
            if (visited[cid] == tag) continue;
            visited[cid] = tag;
            const float d = h->fstdistfunc_(q, h->getDataByInternalId(cid), h->dist_func_param_);
            if (ss) ++ss->visits;
            if (d < bound()) {
                cand.emplace(-d, cid);
                if (!kFilter || !h->isMarkedDeleted(cid)) collect(d, cid);
            }
        }
    }
    h->visited_list_pool_->releaseVisitedList(vl);
}
}  // namespace

void HnswIndex::search_one_shared(const void* q, int ef, SharedTopK& g, double greediness, SharedSync* ss) const {
    using namespace hnswlib;
    HierarchicalNSW<float>* h = hnsw_.get();
    if (h->cur_element_count == 0) return;
    const uint64_t sentinel = EXT_QUERY;
    if (external_) {
        t_ext_query = q;
        q = &sentinel;
    }
    // hnswlib::searchKnn's greedy descent, as search_one(entry < 0)
    tableint cur = h->enterpoint_node_;
    float curdist = h->fstdistfunc_(q, h->getDataByInternalId(cur), h->dist_func_param_);
    uint64_t nv = 1;   // descent distances (E4b: they count as visits, as in Lucene's findBestEntryPoint)
    for (int level = h->maxlevel_; level > 0; level--) {
        bool changed = true;
        while (changed) {
            changed = false;
            unsigned int* data = (unsigned int*)h->get_linklist(cur, level);
            int size = h->getListCount(data);
            h->metric_hops++;
            h->metric_distance_computations += size;
            tableint* datal = (tableint*)(data + 1);
            for (int i = 0; i < size; i++) {
                tableint cand = datal[i];
                float dd = h->fstdistfunc_(q, h->getDataByInternalId(cand), h->dist_func_param_);
                ++nv;
                if (dd < curdist) {
                    curdist = dd;
                    cur = cand;
                    changed = true;
                }
            }
        }
    }
    if (ss) {
        ss->reset_segment();
        ss->visits = nv;
    }
    if (h->num_deleted_) layer0_shared<true>(h, cur, q, (size_t)ef, g, greediness, ss);
    else layer0_shared<false>(h, cur, q, (size_t)ef, g, greediness, ss);
}

HnswSearchOut search_separate_shared(const float* Q, int64_t nq, int ef, int k, const std::vector<const HnswIndex*>& idx,
                                     int threads, int shared_k, double greediness, bool size_desc,
                                     std::vector<int32_t>* order_out, int sync_mode) {
    HnswSearchOut o;
    init_out(o, nq, k);
    if (idx.empty()) return o;
    const Space& sp = *idx[0]->space();
    const size_t d = sp.d();
    for (const HnswIndex* x : idx)
        if (x->space()->d() != d || x->space()->dtype() != sp.dtype())
            throw std::invalid_argument("search_separate_shared: dimension/dtype mismatch");
    if (greediness > 1.0) throw std::invalid_argument("search_separate_shared: greediness must be < 0 (plain) or in [0, 1]");
    if (sync_mode != 0 && sync_mode != 1) throw std::invalid_argument("search_separate_shared: sync_mode must be 0 or 1");
    if (sync_mode == 1 && greediness < 0)
        throw std::invalid_argument("search_separate_shared: sync_mode 1 (lucene) needs 0 <= greediness <= 1");
    if (threads < 1) threads = 1;
    if (ef < k) ef = k;
    std::vector<int32_t> order(idx.size());
    for (size_t s = 0; s < order.size(); ++s) order[s] = (int32_t)s;
    if (size_desc) {   // largest live element count first, ties in the given order
        std::vector<int64_t> live(idx.size());
        for (size_t s = 0; s < idx.size(); ++s)
            live[s] = (int64_t)idx[s]->hnsw_->cur_element_count - (int64_t)idx[s]->hnsw_->num_deleted_;
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return live[a] > live[b]; });
    }
    if (order_out) *order_out = order;
    const size_t cap = shared_k > 0 ? (size_t)std::max(shared_k, k) : (size_t)ef;
#pragma omp parallel num_threads(threads)
    {
        SharedTopK g;
        SharedSync sync;
        SharedSync* ss = sync_mode == 1 ? &sync : nullptr;
        std::vector<int64_t> ids;
        std::vector<float> dd;
        NativeQuery nq_;
#pragma omp for schedule(dynamic, 16)
        for (int64_t i = 0; i < nq; ++i) {
            const void* q = nq_.get(sp, Q + (size_t)i * d);
            uint64_t c0 = t_hnsw_dcs;
            auto t0 = std::chrono::steady_clock::now();
            g.reset(cap);
            if (ss) ss->reset_query(cap);
            for (int32_t s : order) idx[s]->search_one_shared(q, ef, g, greediness, ss);
            std::sort(g.h.begin(), g.h.end());
            ids.clear();
            dd.clear();
            for (size_t j = 0; j < g.h.size() && (int)j < k; ++j) {
                ids.push_back(g.h[j].second);
                dd.push_back(g.h[j].first);
            }
            auto t1 = std::chrono::steady_clock::now();
            o.dcs[i] = (int64_t)(t_hnsw_dcs - c0);
            o.ns[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            put_out(o, i, k, ids, dd);
        }
    }
    return o;
}

// ---- E4b: Lucene >= 10.3 optimistic multi-segment search ("hnsw_separate_optimistic") ------------------------------
// Source read on 2026-11-20 from apache/lucene main (HEAD f2b061406c, 2026-11-19; file commits in brackets):
// lucene/core/src/java/org/apache/lucene/search/AbstractKnnVectorQuery.java [4b982fffe2]
//   L57      LAMBDA = 16
//   L106-118 phase 1: every leaf searched through OptimisticKnnCollectorManager(k, TopKnnCollectorManager(k)); the
//            per-leaf results are merged into topK = TopDocs.merge(k, ...) (L215-227, L428-429)
//   L119-152 phase 2 (one pass only, if topK is non-empty, there is > 1 leaf, the manager is optimistic and the
//            search did not terminate early): minTopKScore = the k-th (last) merged score; a leaf is re-entered iff it
//            has results and its LAST (worst) result scores >= minTopKScore; re-entered leaves are searched again with
//            ReentrantKnnCollectorManager(TopKnnCollectorManager(k)) and their results replace the phase-1 ones; topK is
//            merged again
//   L272-301 searchLeaf: perLeafTopK = perLeafTopKCalculation(k, leafProportion), leafProportion = leaf maxDoc /
//            total maxDoc (maxDoc includes deleted docs); exact search if the live-doc cost <= perLeafTopK, or if the
//            approximate search returned < perLeafTopK results; exactSearch keeps min(k, cost) (L360-373)
//   L309-335 OptimisticKnnCollectorManager: phase-1 collector = delegate.newOptimisticCollector(..., perLeafTopK)
//   L343-347 perLeafTopK = (int) max(1, k*p + LAMBDA*sqrt(k*p*(1-p)))   (truncation, not ceil; p a float)
//   L433-475 ReentrantKnnCollectorManager: collector of size k with KnnSearchStrategy.Seeded over ALL of the leaf's
//            phase-1 result docs
// search/knn/TopKnnCollectorManager.java [b6e57da01a] L42-53: newCollector = TopKnnCollector(k), newOptimisticCollector
//   = TopKnnCollector(perLeafTopK): plain per-leaf collectors, no global heap (the 9.10-10.2 MultiLeafKnnCollector is
//   gone; CHANGES 10.3.0 GITHUB#14226).
// util/hnsw/SeededHnswGraphSearcher.java [e4321619bb] L62-77: no descent; layer 0 entered at the seeds
//   (HnswGraphSearcher.searchLevel scores and collects every seed, then the usual loop).
// Implemented here (K = ef = Lucene's k, p_i = segment elements incl. deleted / all elements): phase 1 = search_one with
// beam = result size = k_i (hierarchy descent), exact scan when live_i <= k_i or fewer than k_i results; merge to the
// best K; re-enter every segment whose worst phase-1 result is <= the K-th merged distance with search_one_seeded
// (beam K, seeds = its phase-1 results, distances recomputed and counted) or the exact scan under the same two
// fallback rules; answer = top-k of the best K. Segments are independent, so the order does not matter. Differences:
// hnswlib graphs and beam rule; the visitedLimit / timeout early termination is not modelled.
namespace {
template <bool kFilter>
void layer0_seeded(hnswlib::HierarchicalNSW<float>* h, const std::vector<hnswlib::tableint>& eps, const void* q,
                   size_t ef, std::vector<int64_t>& ids, std::vector<float>& dist) {
    using namespace hnswlib;
    using P = std::pair<float, tableint>;
    using PQ = std::priority_queue<P, std::vector<P>, HierarchicalNSW<float>::CompareByFirst>;
    VisitedList* vl = h->visited_list_pool_->getFreeVisitedList();
    vl_type* visited = vl->mass;
    const vl_type tag = vl->curV;
    PQ top, cand;
    auto bound = [&]() -> float { return top.size() == ef ? top.top().first : INFINITY; };
    for (tableint ep : eps) {   // searchLevel: score and collect every seed first
        if (visited[ep] == tag) continue;
        visited[ep] = tag;
        const float d = h->fstdistfunc_(q, h->getDataByInternalId(ep), h->dist_func_param_);
        cand.emplace(-d, ep);
        if (!kFilter || !h->isMarkedDeleted(ep)) {
            top.emplace(d, ep);
            while (top.size() > ef) top.pop();
        }
    }
    while (!cand.empty()) {
        const P cp = cand.top();
        if (-cp.first > bound()) break;
        cand.pop();
        int* data = (int*)h->get_linklist0(cp.second);
        const size_t size = h->getListCount((linklistsizeint*)data);
        for (size_t j = 1; j <= size; j++) {
            const int cid = *(data + j);
            if (visited[cid] == tag) continue;
            visited[cid] = tag;
            const float d = h->fstdistfunc_(q, h->getDataByInternalId(cid), h->dist_func_param_);
            if (d < bound()) {
                cand.emplace(-d, cid);
                if (!kFilter || !h->isMarkedDeleted(cid)) {
                    top.emplace(d, cid);
                    while (top.size() > ef) top.pop();
                }
            }
        }
    }
    h->visited_list_pool_->releaseVisitedList(vl);
    const size_t m = top.size();
    ids.resize(m);
    dist.resize(m);
    for (size_t i = m; i-- > 0;) {
        ids[i] = (int64_t)h->getExternalLabel(top.top().second);
        dist[i] = top.top().first;
        top.pop();
    }
}
}  // namespace

void HnswIndex::search_one_seeded(const void* q, int ef, const std::vector<int64_t>& seeds, std::vector<int64_t>& ids,
                                  std::vector<float>& d) const {
    using namespace hnswlib;
    ids.clear();
    d.clear();
    HierarchicalNSW<float>* h = hnsw_.get();
    if (h->cur_element_count == 0 || seeds.empty()) return;
    const uint64_t sentinel = EXT_QUERY;
    if (external_) {
        t_ext_query = q;
        q = &sentinel;
    }
    std::vector<tableint> eps;
    eps.reserve(seeds.size());
    for (int64_t l : seeds) {
        auto it = h->label_lookup_.find((labeltype)l);
        if (it == h->label_lookup_.end()) throw std::runtime_error("search_one_seeded: seed label not in index");
        eps.push_back(it->second);
    }
    if (h->num_deleted_) layer0_seeded<true>(h, eps, q, (size_t)ef, ids, d);
    else layer0_seeded<false>(h, eps, q, (size_t)ef, ids, d);
}

void HnswIndex::search_exact(const void* q, int k, std::vector<int64_t>& ids, std::vector<float>& d) const {
    using namespace hnswlib;
    ids.clear();
    d.clear();
    HierarchicalNSW<float>* h = hnsw_.get();
    const uint64_t sentinel = EXT_QUERY;
    if (external_) {
        t_ext_query = q;
        q = &sentinel;
    }
    std::vector<std::pair<float, int64_t>> best;   // max-heap of the k best (distance, label)
    const size_t kk = (size_t)std::max(k, 1);
    for (size_t i = 0; i < h->cur_element_count; ++i) {
        if (h->isMarkedDeleted((tableint)i)) continue;
        const float dd = h->fstdistfunc_(q, h->getDataByInternalId((tableint)i), h->dist_func_param_);
        const int64_t l = (int64_t)h->getExternalLabel((tableint)i);
        if (best.size() < kk) {
            best.emplace_back(dd, l);
            std::push_heap(best.begin(), best.end());
        } else if (dd < best.front().first) {
            std::pop_heap(best.begin(), best.end());
            best.back() = {dd, l};
            std::push_heap(best.begin(), best.end());
        }
    }
    std::sort(best.begin(), best.end());
    for (auto& x : best) {
        ids.push_back(x.second);
        d.push_back(x.first);
    }
}

HnswSearchOut search_separate_optimistic(const float* Q, int64_t nq, int ef, int k, const std::vector<const HnswIndex*>& idx,
                                         int threads, double lambda, std::vector<int64_t>* reentries) {
    HnswSearchOut o;
    init_out(o, nq, k);
    if (reentries) reentries->assign(nq, 0);
    if (idx.empty()) return o;
    const Space& sp = *idx[0]->space();
    const size_t d = sp.d();
    for (const HnswIndex* x : idx)
        if (x->space()->d() != d || x->space()->dtype() != sp.dtype())
            throw std::invalid_argument("search_separate_optimistic: dimension/dtype mismatch");
    if (threads < 1) threads = 1;
    if (ef < k) ef = k;
    const size_t S = idx.size();
    std::vector<int64_t> maxdoc(S), live(S);
    int64_t total = 0;
    for (size_t s = 0; s < S; ++s) {
        maxdoc[s] = (int64_t)idx[s]->hnsw_->cur_element_count;
        live[s] = maxdoc[s] - (int64_t)idx[s]->hnsw_->num_deleted_;
        total += maxdoc[s];
    }
    std::vector<int> kleaf(S);
    for (size_t s = 0; s < S; ++s) {   // AbstractKnnVectorQuery L343-347, float arithmetic as in Java
        const float p = total > 0 ? (float)maxdoc[s] / (float)total : 0.f;
        const float kp = (float)ef * p;
        const double v = (double)kp + lambda * std::sqrt((double)(kp * (1.f - p)));
        kleaf[s] = (int)std::max(1.0, v);
    }
#pragma omp parallel num_threads(threads)
    {
        std::vector<std::vector<int64_t>> rid(S);
        std::vector<std::vector<float>> rd(S);
        std::vector<std::pair<float, int64_t>> merged;
        std::vector<int64_t> ids;
        std::vector<float> dd;
        NativeQuery nq_;
        // searchLeaf (L272-301): exact when live <= k_i or when the approximate search returned < k_i results
        auto leaf = [&](size_t s, const void* q, bool seeded) {
            const HnswIndex* x = idx[s];
            if (live[s] <= kleaf[s]) {
                x->search_exact(q, ef, rid[s], rd[s]);
                return;
            }
            if (seeded) {
                const std::vector<int64_t> seeds = rid[s];
                x->search_one_seeded(q, ef, seeds, rid[s], rd[s]);
            } else {
                x->search_one(q, kleaf[s], kleaf[s], -1, rid[s], rd[s]);
            }
            if ((int64_t)rid[s].size() < kleaf[s]) x->search_exact(q, ef, rid[s], rd[s]);
        };
        auto merge_topK = [&]() {   // TopDocs.merge(k = ef, ...)
            merged.clear();
            for (size_t s = 0; s < S; ++s)
                for (size_t j = 0; j < rid[s].size(); ++j) merged.emplace_back(rd[s][j], rid[s][j]);
            std::sort(merged.begin(), merged.end());
            if (merged.size() > (size_t)ef) merged.resize(ef);
        };
#pragma omp for schedule(dynamic, 16)
        for (int64_t i = 0; i < nq; ++i) {
            const void* q = nq_.get(sp, Q + (size_t)i * d);
            uint64_t c0 = t_hnsw_dcs;
            auto t0 = std::chrono::steady_clock::now();
            for (size_t s = 0; s < S; ++s) leaf(s, q, false);
            merge_topK();
            int64_t nre = 0;
            if (!merged.empty() && S > 1) {
                const float minTopK = merged.back().first;
                std::vector<char> re(S, 0);
                for (size_t s = 0; s < S; ++s)
                    if (!rd[s].empty() && rd[s].back() <= minTopK) re[s] = 1;   // last score >= minTopKScore
                for (size_t s = 0; s < S; ++s)
                    if (re[s]) {
                        leaf(s, q, true);
                        ++nre;
                    }
                if (nre) merge_topK();
            }
            ids.clear();
            dd.clear();
            for (size_t j = 0; j < merged.size() && (int)j < k; ++j) {
                ids.push_back(merged[j].second);
                dd.push_back(merged[j].first);
            }
            auto t1 = std::chrono::steady_clock::now();
            o.dcs[i] = (int64_t)(t_hnsw_dcs - c0);
            o.ns[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
            if (reentries) (*reentries)[i] = nre;
            put_out(o, i, k, ids, dd);
        }
    }
    return o;
}

double hnsw_kernel_ns(const HnswIndex& h, int64_t iters, int kind, int64_t range) {
    const Space& sp = *h.space();
    const size_t d = sp.d();
    const size_t n = (range > 0 && (size_t)range < sp.n()) ? (size_t)range : sp.n();
    hnswlib::DISTFUNC<float> f = kind == 0 ? h.cspace_->param.inner : counted_dist;
    const void* p = kind == 0 ? h.cspace_->param.inner_param : (const void*)&h.cspace_->param;
    uint64_t x = 88172645463325252ull;   // xorshift64
    double acc = 0.0;
    auto t0 = std::chrono::steady_clock::now();
    for (int64_t i = 0; i < iters; ++i) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        size_t u = (size_t)(((x >> 32) * (uint64_t)n) >> 32);   // fast range reduction (no 64-bit div)
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        size_t v = (size_t)(((x >> 32) * (uint64_t)n) >> 32);
        if (kind == 2) acc += sp.dist_raw(sp.row(u), sp.row(v));
        else if (h.external_) { uint64_t lu = u, lv = v; acc += f(&lu, &lv, p); }
        else acc += f(sp.row(u), sp.row(v), p);
    }
    auto t1 = std::chrono::steady_clock::now();
    if (acc == 12345.678) std::fprintf(stderr, "unlikely\n");
    return (double)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() / (double)iters;
}

int64_t HnswIndex::n_nodes() const { return (int64_t)hnsw_->cur_element_count; }
int64_t HnswIndex::max_elements() const { return (int64_t)hnsw_->max_elements_; }

int64_t HnswIndex::n_edges() const {
    int64_t s = 0;
    const size_t m = hnsw_->cur_element_count;
    for (size_t i = 0; i < m; ++i) s += hnsw_->getListCount(hnsw_->get_linklist0((hnswlib::tableint)i));
    return s;
}

std::vector<int32_t> HnswIndex::degrees() const {
    std::vector<int32_t> deg(n(), 0);
    const size_t m = hnsw_->cur_element_count;
    for (size_t i = 0; i < m; ++i)
        deg[hnsw_->getExternalLabel((hnswlib::tableint)i)] = hnsw_->getListCount(hnsw_->get_linklist0((hnswlib::tableint)i));
    return deg;
}

std::vector<uint8_t> HnswIndex::present() const {
    std::vector<uint8_t> p(n(), 0);
    const size_t m = hnsw_->cur_element_count;
    for (size_t i = 0; i < m; ++i) p[hnsw_->getExternalLabel((hnswlib::tableint)i)] = 1;
    return p;
}

std::vector<int32_t> HnswIndex::levels() const {
    std::vector<int32_t> lv(n(), -1);
    const size_t m = hnsw_->cur_element_count;
    for (size_t i = 0; i < m; ++i) lv[hnsw_->getExternalLabel((hnswlib::tableint)i)] = hnsw_->element_levels_[i];
    return lv;
}

int HnswIndex::max_level() const { return hnsw_->cur_element_count ? hnsw_->maxlevel_ : -1; }

int64_t HnswIndex::entry_point() const {
    if (hnsw_->cur_element_count == 0) return -1;
    return (int64_t)hnsw_->getExternalLabel(hnsw_->enterpoint_node_);
}

std::vector<int32_t> HnswIndex::neighbors(int64_t label) const {
    std::vector<int32_t> out;
    auto it = hnsw_->label_lookup_.find((hnswlib::labeltype)label);
    if (it == hnsw_->label_lookup_.end()) return out;
    hnswlib::linklistsizeint* ll = hnsw_->get_linklist0(it->second);
    int cnt = hnsw_->getListCount(ll);
    const hnswlib::tableint* nb = (const hnswlib::tableint*)(ll + 1);
    out.resize(cnt);
    for (int j = 0; j < cnt; ++j) out[j] = (int32_t)hnsw_->getExternalLabel(nb[j]);
    return out;
}

std::vector<int32_t> HnswIndex::in_degrees() const {
    std::vector<int32_t> in(n(), 0);
    const size_t m = hnsw_->cur_element_count;
    for (size_t i = 0; i < m; ++i) {
        hnswlib::linklistsizeint* ll = hnsw_->get_linklist0((hnswlib::tableint)i);
        int cnt = hnsw_->getListCount(ll);
        const hnswlib::tableint* nb = (const hnswlib::tableint*)(ll + 1);
        for (int j = 0; j < cnt; ++j) in[hnsw_->getExternalLabel(nb[j])]++;
    }
    return in;
}

void HnswIndex::to_csr(std::vector<int64_t>& indptr, std::vector<int32_t>& indices) const {
    const int64_t nn = n();
    std::vector<int32_t> deg = degrees();
    indptr.assign(nn + 1, 0);
    for (int64_t u = 0; u < nn; ++u) indptr[u + 1] = indptr[u] + deg[u];
    indices.resize(indptr[nn]);
    const size_t m = hnsw_->cur_element_count;
    for (size_t i = 0; i < m; ++i) {
        int64_t u = (int64_t)hnsw_->getExternalLabel((hnswlib::tableint)i);
        hnswlib::linklistsizeint* ll = hnsw_->get_linklist0((hnswlib::tableint)i);
        int cnt = hnsw_->getListCount(ll);
        const hnswlib::tableint* nb = (const hnswlib::tableint*)(ll + 1);
        for (int j = 0; j < cnt; ++j) indices[indptr[u] + j] = (int32_t)hnsw_->getExternalLabel(nb[j]);
    }
}

uint64_t HnswIndex::metric_hops() const { return (uint64_t)hnsw_->metric_hops.load(); }
uint64_t HnswIndex::metric_list_dcs() const { return (uint64_t)hnsw_->metric_distance_computations.load(); }
void HnswIndex::reset_metrics() {
    hnsw_->metric_hops = 0;
    hnsw_->metric_distance_computations = 0;
}

// ---------------------------------------------------------------- deletes
void HnswIndex::enable_replace_deleted() { hnsw_->allow_replace_deleted_ = true; }

void HnswIndex::mark_deleted(const std::vector<int32_t>& labels) {
    for (int32_t l : labels) hnsw_->markDelete((hnswlib::labeltype)l);
}

int64_t HnswIndex::n_deleted() const { return (int64_t)hnsw_->num_deleted_; }

namespace {
using HNf = hnswlib::HierarchicalNSW<float>;
using DPf = std::pair<float, hnswlib::tableint>;
using MaxQf = std::priority_queue<DPf, std::vector<DPf>, HNf::CompareByFirst>;

// beam search on `level` seeded with several entry points (ef results, largest on top); never returns `exclude`
MaxQf beam_multi(HNf* o, const void* x, int level, const std::vector<hnswlib::tableint>& eps, size_t ef,
                 hnswlib::tableint exclude) {
    using namespace hnswlib;
    MaxQf top, cand;
    VisitedList* vl = o->visited_list_pool_->getFreeVisitedList();
    vl_type* vis = vl->mass;
    const vl_type tag = vl->curV;
    vis[exclude] = tag;
    for (tableint e : eps) {
        if (vis[e] == tag) continue;
        vis[e] = tag;
        const float de = o->fstdistfunc_(x, o->getDataByInternalId(e), o->dist_func_param_);
        top.emplace(de, e);
        cand.emplace(-de, e);
    }
    while (top.size() > ef) top.pop();
    while (!cand.empty()) {
        DPf c = cand.top();
        if (!top.empty() && -c.first > top.top().first && top.size() >= ef) break;
        cand.pop();
        std::unique_lock<std::mutex> lk(o->link_list_locks_[c.second]);
        linklistsizeint* ll = o->get_linklist_at_level(c.second, level);
        const int sz = o->getListCount(ll);
        const tableint* d = (const tableint*)(ll + 1);
        for (int t = 0; t < sz; ++t) {
            const tableint v = d[t];
            if (vis[v] == tag) continue;
            vis[v] = tag;
            const float dv = o->fstdistfunc_(x, o->getDataByInternalId(v), o->dist_func_param_);
            if (top.size() < ef || dv < top.top().first) {
                cand.emplace(-dv, v);
                top.emplace(dv, v);
                if (top.size() > ef) top.pop();
            }
        }
    }
    o->visited_list_pool_->releaseVisitedList(vl);
    return top;
}

// hnswlib::HierarchicalNSW::addPoint(data, label, -1) with Lucene's layer-0 seeding: when eps0 is non-empty the
// layer-0 search starts from eps0 with beam ef0 instead of from the descent's closest node (upper levels unchanged).
hnswlib::tableint add_point_eps(HNf* o, const void* data_point, hnswlib::labeltype label,
                                const std::vector<hnswlib::tableint>& eps0, size_t ef0) {
    using namespace hnswlib;
    tableint cur_c;
    {
        std::unique_lock<std::mutex> lock_table(o->label_lookup_lock);
        if (o->label_lookup_.count(label)) throw std::runtime_error("lucene join: label already present");
        if (o->cur_element_count >= o->max_elements_) throw std::runtime_error("lucene join: capacity");
        cur_c = (tableint)o->cur_element_count;
        o->cur_element_count++;
        o->label_lookup_[label] = cur_c;
    }
    std::unique_lock<std::mutex> lock_el(o->link_list_locks_[cur_c]);
    const int curlevel = o->getRandomLevel(o->mult_);
    o->element_levels_[cur_c] = curlevel;
    std::unique_lock<std::mutex> templock(o->global);
    const int maxlevelcopy = o->maxlevel_;
    if (curlevel <= maxlevelcopy) templock.unlock();
    tableint currObj = o->enterpoint_node_;
    memset(o->data_level0_memory_ + cur_c * o->size_data_per_element_ + o->offsetLevel0_, 0, o->size_data_per_element_);
    memcpy(o->getExternalLabeLp(cur_c), &label, sizeof(labeltype));
    memcpy(o->getDataByInternalId(cur_c), data_point, o->data_size_);
    if (curlevel) {
        o->linkLists_[cur_c] = (char*)malloc(o->size_links_per_element_ * curlevel + 1);
        if (!o->linkLists_[cur_c]) throw std::runtime_error("lucene join: out of memory");
        memset(o->linkLists_[cur_c], 0, o->size_links_per_element_ * curlevel + 1);
    }
    if ((signed)currObj != -1) {
        if (curlevel < maxlevelcopy) {
            float curdist = o->fstdistfunc_(data_point, o->getDataByInternalId(currObj), o->dist_func_param_);
            for (int level = maxlevelcopy; level > curlevel; level--) {
                bool changed = true;
                while (changed) {
                    changed = false;
                    std::unique_lock<std::mutex> lock(o->link_list_locks_[currObj]);
                    unsigned int* data = o->get_linklist(currObj, level);
                    const int size = o->getListCount(data);
                    tableint* datal = (tableint*)(data + 1);
                    for (int i = 0; i < size; i++) {
                        const float d = o->fstdistfunc_(data_point, o->getDataByInternalId(datal[i]), o->dist_func_param_);
                        if (d < curdist) {
                            curdist = d;
                            currObj = datal[i];
                            changed = true;
                        }
                    }
                }
            }
        }
        for (int level = std::min(curlevel, maxlevelcopy); level >= 0; level--) {
            MaxQf top = (level == 0 && !eps0.empty()) ? beam_multi(o, data_point, 0, eps0, ef0, cur_c)
                                                      : o->searchBaseLayer(currObj, data_point, level);
            if (top.empty()) continue;
            currObj = o->mutuallyConnectNewElement(data_point, cur_c, top, level, false);
        }
    } else {
        o->enterpoint_node_ = 0;
        o->maxlevel_ = curlevel;
    }
    if (curlevel > maxlevelcopy) {
        o->enterpoint_node_ = cur_c;
        o->maxlevel_ = curlevel;
    }
    return cur_c;
}

// UpdateGraphsUtils.computeJoinSet on g's layer 0 (ordinals = g's internal ids); returns J sorted ascending
std::vector<hnswlib::tableint> join_set(const HNf* g) {
    using namespace hnswlib;
    const int64_t size = (int64_t)g->cur_element_count;
    auto nbrs = [&](int64_t v, int& deg) {
        linklistsizeint* ll = g->get_linklist0((tableint)v);
        deg = g->getListCount(ll);
        return (const tableint*)(ll + 1);
    };
    auto coverage = [](int degree) {
        int k = degree < 9 ? 2 : (degree + 3) / 4;
        return std::min(k, degree);
    };
    auto enc = [](int64_t gain, int64_t v) { return (int64_t)((uint64_t)(-gain) << 32) | (v & 0xFFFFFFFFLL); };
    std::priority_queue<int64_t, std::vector<int64_t>, std::greater<int64_t>> heap;   // min of encoded = max gain
    std::vector<uint8_t> inJ((size_t)size, 0), stale((size_t)size, 0);
    std::vector<int16_t> counts((size_t)size, 0);
    int64_t gExit = 0;
    for (int64_t v = 0; v < size; ++v) {
        int deg;
        nbrs(v, deg);
        const int k = coverage(deg);
        gExit += k;
        heap.push(enc(k + deg, v));
    }
    int64_t gTot = 0;
    while (gTot < gExit && !heap.empty()) {
        const int64_t el = heap.top();
        heap.pop();
        const int64_t gain = -(el >> 32);
        const int64_t v = el & 0xFFFFFFFFLL;
        int deg;
        const tableint* ns = nbrs(v, deg);
        const int k = coverage(deg);
        if (stale[(size_t)v]) {
            int64_t ng = std::max<int64_t>(0, k - counts[(size_t)v]);
            for (int i = 0; i < deg; ++i)
                if (counts[ns[i]] < k && !inJ[ns[i]]) ng += 1;
            if (ng > 0) {
                heap.push(enc(ng, v));
                stale[(size_t)v] = 0;
            }
        } else {
            inJ[(size_t)v] = 1;
            gTot += gain;
            const bool mark = counts[(size_t)v] < k;
            for (int i = 0; i < deg; ++i) {
                const tableint u = ns[i];
                if (mark) stale[u] = 1;
                if (counts[u] < k - 1) {
                    int du;
                    const tableint* nu = nbrs(u, du);
                    for (int t = 0; t < du; ++t) stale[nu[t]] = 1;
                }
                counts[u] += 1;
            }
        }
    }
    std::vector<tableint> J;
    for (int64_t v = 0; v < size; ++v)
        if (inJ[(size_t)v]) J.push_back((tableint)v);
    return J;
}
// repair the flagged (node, level) pairs of o, top level first: multi-entry beam search (ef_construction) on that level
// from the node's remaining neighbours, or a descent + level search if it has none (counted in iso), then hnswlib's
// heuristic connect in update mode. Parallel over the nodes of a level with hnswlib's locks. Returns the dcs spent.
uint64_t repair_levels(HNf* o, const std::vector<std::vector<hnswlib::tableint>>& flagged, int threads,
                       std::atomic<int64_t>& iso) {
    using namespace hnswlib;
    std::atomic<uint64_t> drep{0};
    for (int l = (int)flagged.size() - 1; l >= 0; --l) {
        const auto& fl = flagged[(size_t)l];
        const int64_t m = (int64_t)fl.size();
#pragma omp parallel num_threads(threads)
        {
            const uint64_t c0 = t_hnsw_dcs;
            typedef std::pair<float, tableint> DP;
#pragma omp for schedule(dynamic, 64)
            for (int64_t k = 0; k < m; ++k) {
                const tableint u = fl[(size_t)k];
                const void* xu = o->getDataByInternalId(u);
                std::vector<tableint> eps;
                {
                    std::unique_lock<std::mutex> lk(o->link_list_locks_[u]);
                    linklistsizeint* ll = o->get_linklist_at_level(u, l);
                    const int sz = o->getListCount(ll);
                    const tableint* d = (const tableint*)(ll + 1);
                    eps.assign(d, d + sz);
                }
                std::priority_queue<DP, std::vector<DP>, HierarchicalNSW<float>::CompareByFirst> top;
                if (eps.empty()) {   // addConnections: descend from the entry point, then search this level
                    iso++;
                    tableint cur = o->enterpoint_node_;
                    float cd = o->fstdistfunc_(xu, o->getDataByInternalId(cur), o->dist_func_param_);
                    for (int lv = o->maxlevel_; lv > l; --lv) {
                        bool ch = true;
                        while (ch) {
                            ch = false;
                            std::unique_lock<std::mutex> lk(o->link_list_locks_[cur]);
                            linklistsizeint* ll = o->get_linklist(cur, lv);
                            const int sz = o->getListCount(ll);
                            const tableint* d = (const tableint*)(ll + 1);
                            for (int t = 0; t < sz; ++t) {
                                const float dv = o->fstdistfunc_(xu, o->getDataByInternalId(d[t]), o->dist_func_param_);
                                if (dv < cd) {
                                    cd = dv;
                                    cur = d[t];
                                    ch = true;
                                }
                            }
                        }
                    }
                    top = o->searchBaseLayer(cur, xu, l);
                } else {   // multi-entry beam search on level l from the remaining neighbours (ef = ef_construction)
                    VisitedList* vl = o->visited_list_pool_->getFreeVisitedList();
                    vl_type* vis = vl->mass;
                    const vl_type tag = vl->curV;
                    std::priority_queue<DP, std::vector<DP>, HierarchicalNSW<float>::CompareByFirst> cand;
                    vis[u] = tag;   // never return u itself
                    for (tableint e : eps) {
                        if (vis[e] == tag) continue;
                        vis[e] = tag;
                        const float de = o->fstdistfunc_(xu, o->getDataByInternalId(e), o->dist_func_param_);
                        top.emplace(de, e);
                        cand.emplace(-de, e);
                    }
                    while (top.size() > o->ef_construction_) top.pop();
                    while (!cand.empty()) {
                        DP c = cand.top();
                        if (-c.first > top.top().first && top.size() >= o->ef_construction_) break;
                        cand.pop();
                        std::unique_lock<std::mutex> lk(o->link_list_locks_[c.second]);
                        linklistsizeint* ll = o->get_linklist_at_level(c.second, l);
                        const int sz = o->getListCount(ll);
                        const tableint* d = (const tableint*)(ll + 1);
                        for (int t = 0; t < sz; ++t) {
                            const tableint v = d[t];
                            if (vis[v] == tag) continue;
                            vis[v] = tag;
                            const float dv = o->fstdistfunc_(xu, o->getDataByInternalId(v), o->dist_func_param_);
                            if (top.size() < o->ef_construction_ || dv < top.top().first) {
                                cand.emplace(-dv, v);
                                top.emplace(dv, v);
                                if (top.size() > o->ef_construction_) top.pop();
                            }
                        }
                    }
                    o->visited_list_pool_->releaseVisitedList(vl);
                }
                // drop u if the descent search returned it
                std::priority_queue<DP, std::vector<DP>, HierarchicalNSW<float>::CompareByFirst> clean;
                while (!top.empty()) {
                    if (top.top().second != u) clean.push(top.top());
                    top.pop();
                }
                if (!clean.empty()) o->mutuallyConnectNewElement(xu, u, clean, l, true);
            }
            drep += t_hnsw_dcs - c0;
        }
    }
    return drep.load();
}
}  // namespace

std::unique_ptr<HnswIndex> HnswIndex::lucene_merge(const HnswIndex& base, const std::vector<uint8_t>& dead,
                                                   const std::vector<int32_t>& reinsert, int threads, uint64_t seed,
                                                   LuceneStats& st, double keep_factor, double floor_factor,
                                                   const HnswIndex* join, int join_ef, double degree_floor) {
    using namespace hnswlib;
    using Clock = std::chrono::steady_clock;
    auto secs = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    if (threads < 1) threads = 1;
    HierarchicalNSW<float>* h = base.hnsw_.get();
    const size_t cnt = h->cur_element_count;
    auto t0 = Clock::now();
    // old internal -> new internal (-1 = removed)
    std::vector<int64_t> map(cnt, -1);
    int64_t live = 0;
    for (size_t i = 0; i < cnt; ++i) {
        const labeltype lab = h->getExternalLabel((tableint)i);
        const bool is_dead = h->isMarkedDeleted((tableint)i) || (lab < dead.size() && dead[lab]);
        if (is_dead) {
            st.base_dead++;
        } else {
            map[i] = live++;
        }
    }
    st.base_live = live;
    const int64_t njoin = join ? (int64_t)join->hnsw_->cur_element_count : 0;
    auto out = std::unique_ptr<HnswIndex>(new HnswIndex(base.sp_, base.M_, base.efc_,
                                                        std::max<int64_t>(1, live + njoin + (int64_t)reinsert.size()), seed,
                                                        base.kernel_, base.external_));
    out->cspace_->nocount = base.cspace_->nocount;
    HierarchicalNSW<float>* o = out->hnsw_.get();
    // flagged (node, level) pairs
    std::vector<std::vector<tableint>> flagged(1);
    int maxlev = -1;
    tableint ep = 0;
    for (size_t i = 0; i < cnt; ++i) {
        if (map[i] < 0) continue;
        const tableint j = (tableint)map[i];
        const labeltype lab = h->getExternalLabel((tableint)i);
        const int lvl = h->element_levels_[i];
        memset(o->data_level0_memory_ + (size_t)j * o->size_data_per_element_ + o->offsetLevel0_, 0, o->size_data_per_element_);
        memcpy(o->getExternalLabeLp(j), &lab, sizeof(labeltype));
        memcpy(o->getDataByInternalId(j), h->getDataByInternalId((tableint)i), o->data_size_);
        o->label_lookup_[lab] = j;
        o->element_levels_[j] = lvl;
        if (lvl > 0) {
            o->linkLists_[j] = (char*)malloc(o->size_links_per_element_ * lvl + 1);
            if (!o->linkLists_[j]) throw std::runtime_error("lucene_merge: out of memory");
            memset(o->linkLists_[j], 0, o->size_links_per_element_ * lvl + 1);
        }
        if ((int)flagged.size() < lvl + 1) flagged.resize(lvl + 1);
        for (int l = 0; l <= lvl; ++l) {
            linklistsizeint* src = h->get_linklist_at_level((tableint)i, l);
            linklistsizeint* dst = o->get_linklist_at_level(j, l);
            const int sz = h->getListCount(src);
            const tableint* sd = (const tableint*)(src + 1);
            tableint* dd = (tableint*)(dst + 1);
            int kept = 0;
            for (int t = 0; t < sz; ++t)
                if (map[sd[t]] >= 0) dd[kept++] = (tableint)map[sd[t]];
            o->setListCount(dst, (unsigned short)kept);
            const size_t budget = l == 0 ? o->maxM0_ : o->maxM_;
            if (kept < sz && (kept < keep_factor * sz || kept < floor_factor * (double)budget)) {
                flagged[l].push_back(j);
                st.flagged[std::min(l, 7)]++;
            }
        }
        if (lvl > maxlev) {
            maxlev = lvl;
            ep = j;
        }
    }
    o->cur_element_count = (size_t)live;
    if (live > 0) {
        // keep the base's entry point when it survives and is on the top level (Lucene trySetNewEntryNode keeps the
        // first node seen on the highest level)
        const int64_t bep = h->enterpoint_node_ < cnt ? map[h->enterpoint_node_] : -1;
        if (bep >= 0 && o->element_levels_[(size_t)bep] == maxlev) ep = (tableint)bep;
        o->maxlevel_ = maxlev;
        o->enterpoint_node_ = ep;
    }
    auto t1 = Clock::now();
    st.copy_s = secs(t0, t1);
    // repair, top level first (Lucene repairDisconnectedNodes walks the levels of the initializer graph)
    std::atomic<int64_t> iso{0};
    const uint64_t drep = repair_levels(o, flagged, threads, iso);
    st.isolated = iso.load();
    st.dcs_repair = drep;
    auto t2 = Clock::now();
    st.repair_s = secs(t1, t2);
    if (join && njoin > 0) {
        HierarchicalNSW<float>* g = join->hnsw_.get();
        const Space& sp = *out->sp_;
        const bool ext = out->external_;
        auto label_of = [&](tableint v) { return (int64_t)g->getExternalLabel(v); };
        std::vector<tableint> J = join_set(g);
        std::vector<uint8_t> inJ((size_t)njoin, 0);
        for (tableint v : J) inJ[v] = 1;
        st.join_set = (int64_t)J.size();
        st.joined = njoin;
        st.join_concurrent = threads > 1;
        std::vector<int64_t> bmap((size_t)njoin, -1);   // join ordinal -> merged internal id
        const size_t ef0 = join_ef > 0 ? (size_t)join_ef : std::min<size_t>(o->ef_construction_ / 2, 3 * o->M_);
        st.join_ef = (int64_t)ef0;
        const uint64_t c0 = t_hnsw_dcs;
        auto t3 = Clock::now();
        // (1) join set, full insertion in ascending ordinal order
        {
            std::vector<int32_t> jl(J.size());
            for (size_t i = 0; i < J.size(); ++i) jl[i] = (int32_t)label_of(J[i]);
            if (threads > 1) {
                st.dcs_join_set = out->add_items(jl, threads);
            } else {
                st.dcs_join_set = out->add_items(jl, 1);
            }
            for (tableint v : J) bmap[v] = (int64_t)o->label_lookup_.at((labeltype)label_of(v));
        }
        (void)c0;
        // (2) the rest, seeded from already-joined neighbours (serial: v < u or v in J; concurrent: v in J only)
        auto seeds_of = [&](tableint u, bool serial, std::vector<tableint>& eps) {
            eps.clear();
            linklistsizeint* ll = g->get_linklist0(u);
            const int deg = g->getListCount(ll);
            const tableint* nb = (const tableint*)(ll + 1);
            for (int i = 0; i < deg; ++i) {
                const tableint v = nb[i];
                if (!(inJ[v] || (serial && v < u))) continue;
                const int64_t nv = bmap[v];
                if (nv < 0) continue;
                eps.push_back((tableint)nv);
                std::unique_lock<std::mutex> lk(o->link_list_locks_[(tableint)nv]);
                linklistsizeint* l2 = o->get_linklist0((tableint)nv);
                const int d2 = o->getListCount(l2);
                const tableint* n2 = (const tableint*)(l2 + 1);
                eps.insert(eps.end(), n2, n2 + d2);
            }
            std::sort(eps.begin(), eps.end());
            eps.erase(std::unique(eps.begin(), eps.end()), eps.end());
        };
        std::atomic<uint64_t> drest{0};
        if (threads <= 1) {
            const uint64_t a0 = t_hnsw_dcs;
            std::vector<tableint> eps;
            for (int64_t u = 0; u < njoin; ++u) {
                if (inJ[(size_t)u]) continue;
                seeds_of((tableint)u, true, eps);
                const uint64_t lab = (uint64_t)label_of((tableint)u);
                const void* x = ext ? (const void*)&lab : sp.row((size_t)lab);
                bmap[(size_t)u] = (int64_t)add_point_eps(o, x, (labeltype)lab, eps, ef0);
            }
            drest = t_hnsw_dcs - a0;
        } else {
#pragma omp parallel num_threads(threads)
            {
                const uint64_t a0 = t_hnsw_dcs;
                std::vector<tableint> eps;
#pragma omp for schedule(dynamic, 64)
                for (int64_t u = 0; u < njoin; ++u) {
                    if (inJ[(size_t)u]) continue;
                    seeds_of((tableint)u, false, eps);
                    const uint64_t lab = (uint64_t)label_of((tableint)u);
                    const void* x = ext ? (const void*)&lab : sp.row((size_t)lab);
                    add_point_eps(o, x, (labeltype)lab, eps, ef0);
                }
                drest += t_hnsw_dcs - a0;
            }
        }
        st.dcs_join_rest = drest.load();
        st.join_s = secs(t3, Clock::now());
        t2 = Clock::now();
    }
    st.reinserted = (int64_t)reinsert.size();
    st.dcs_reinsert = reinsert.empty() ? 0 : out->add_items(reinsert, threads);
    st.reinsert_s = secs(t2, Clock::now());
    if (degree_floor > 0) {   // E5: post-merge degree floor over every node of the merged graph (no loss gate)
        auto t4 = Clock::now();
        st.degree_floor = degree_floor;
        const size_t m = o->cur_element_count;
        std::vector<std::vector<tableint>> ff(1);
        double d0 = 0;
        for (size_t i = 0; i < m; ++i) {
            const int lvl = o->element_levels_[i];
            if ((int)ff.size() < lvl + 1) ff.resize(lvl + 1);
            for (int l = 0; l <= lvl; ++l) {
                const int dg = o->getListCount(o->get_linklist_at_level((tableint)i, l));
                if (l == 0) d0 += dg;
                const size_t budget = l == 0 ? o->maxM0_ : o->maxM_;
                if (dg < degree_floor * (double)budget) {
                    ff[l].push_back((tableint)i);
                    st.floor_flagged[std::min(l, 7)]++;
                }
            }
        }
        st.floor_deg0_before = m ? d0 / (double)m : 0;
        std::atomic<int64_t> fiso{0};
        st.dcs_floor = repair_levels(o, ff, threads, fiso);
        st.floor_isolated = fiso.load();
        double d1 = 0;
        for (size_t i = 0; i < m; ++i) {
            const int lvl = o->element_levels_[i];
            for (int l = 0; l <= lvl; ++l) {
                const int dg = o->getListCount(o->get_linklist_at_level((tableint)i, l));
                if (l == 0) d1 += dg;
                const size_t budget = l == 0 ? o->maxM0_ : o->maxM_;
                if (dg < degree_floor * (double)budget) st.floor_below_after[std::min(l, 7)]++;
            }
        }
        st.floor_deg0_after = m ? d1 / (double)m : 0;
        st.floor_s = secs(t4, Clock::now());
    }
    return out;
}

}  // namespace mb
