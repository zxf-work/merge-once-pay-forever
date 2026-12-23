// hnswlib baseline wrapper (vendored hnswlib 0.8.0 header, bench/third_party/hnswlib, Apache-2.0).
//
// HnswIndex(space, M, ef_construction, max_elements, seed): hnswlib::HierarchicalNSW over the
// same matrix as the FlatGraphs (global ids are the hnswlib labels; hnswlib copies the
// vectors into its own memory, in the Space's dtype: 1 byte per dimension for a uint8 Space).
// Squared L2: float32 -> hnswlib's L2Space kernel, or the harness kernel with kernel="mb" so
// that µs/query compare kernel-for-kernel; uint8 -> the harness int32-accumulating kernel
// (mb::l2sq_u8) through a SpaceInterface<float> of our own (hnswlib has no uint8 space).
// Queries arrive as float32 and are converted to the Space's dtype per query (Space::to_native:
// round + clamp for uint8, exact for integer-valued queries).
//
// Counting. The index's distance function is wrapped so that every evaluation increments a
// thread_local counter: per-query dcs are exact and comparable to FlatGraph's counts (actual
// distance evaluations) even with threads > 1. hnswlib's own `metric_distance_computations`
// (sum of neighbour-list sizes scanned, visited or not) and `metric_hops` are per-index atomics
// collected with collect_metrics=true in the layer-0 search; they are reported per query only
// when threads == 1 (delta per query), otherwise -1 per query and the totals via metrics().
//
// Merge semantics. "Insert into larger" (Lucene MergingHnswGraphBuilder / hnswlib addItems) is
// just add_items() on an existing index. "Search separately" is search_separate() over several
// indexes with a top-k merge by distance.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "space.h"

namespace hnswlib {
template <typename T> class HierarchicalNSW;
template <typename T> class SpaceInterface;
}  // namespace hnswlib

namespace mb {

struct SharedTopK;   // E4: global top-K heap shared across per-segment searches (hnsw_wrap.cpp)
struct SharedSync;   // E4b: Lucene 9.10-10.2 MultiLeafKnnCollector synchronisation state (hnsw_wrap.cpp)

struct HnswSearchOut {
    std::vector<int64_t> ids;     // nq*k, -1 padded
    std::vector<float> dists;     // nq*k, INFINITY padded
    std::vector<int64_t> dcs;     // exact distance evaluations per query
    std::vector<int64_t> ns;      // wall ns per query
    std::vector<int64_t> hops;    // hnswlib metric_hops delta (threads==1), else -1
    std::vector<int64_t> list_dcs;   // hnswlib metric_distance_computations delta (threads==1), else -1
};

class HnswIndex {
public:
    // external_storage: hnswlib keeps only links; each element's data slot holds its 8-byte label
    // and the distance function reads the vectors from the shared Space (no vector copy; the
    // Space must outlive the index and hold every inserted id). save/load work in both modes as
    // long as the index is loaded with the same mode (and, for external, the same Space).
    HnswIndex(std::shared_ptr<Space> sp, int M, int ef_construction, int64_t max_elements, uint64_t seed,
              const std::string& kernel, bool external_storage = false);
    ~HnswIndex();

    static std::unique_ptr<HnswIndex> load(std::shared_ptr<Space> sp, const std::string& path, const std::string& kernel,
                                           bool external_storage = false);
    bool external_storage() const { return external_; }
    void save(const std::string& path) const;

    // Insert global ids as labels in the given order (callers shuffle if they want). threads > 1
    // = OpenMP parallel insert (hnswlib's per-node locks; result then depends on scheduling).
    // Grows max_elements if needed. Returns the exact dcs spent.
    uint64_t add_items(const std::vector<int32_t>& ids, int threads, bool replace_deleted = false);

    // ---- deletes ----
    // hnswlib's own mechanism: markDelete keeps the element in the graph and search skips it in the results
    // (search_one switches to hnswlib's filtered layer-0 search when any element is deleted). Call
    // enable_replace_deleted() before marking if add_items(..., replace_deleted=true) is to reuse the dead slots
    // (hnswlib addPoint(replace_deleted) -> updatePoint with neighbour repair).
    void enable_replace_deleted();
    void mark_deleted(const std::vector<int32_t>& labels);
    int64_t n_deleted() const;
    // Lucene's merge rule (apache/lucene main, IncrementalHnswGraphMerger + InitializedHnswGraphBuilder, read
    // 2026-11-07) on hnswlib graphs: copy `base` without the elements whose label has dead[label] != 0 (or that are
    // marked deleted), dropping edges to them on every level; flag a node on a level if it lost neighbours there and
    // kept < 0.85 of them or has fewer than 0.5 x the level budget (2M at layer 0, M above); repair flagged nodes by a
    // beam search (ef_construction) from their remaining neighbours on that level + hnswlib's heuristic connect
    // (mutuallyConnectNewElement, update mode), or a full descent-and-search if no neighbour is left; then insert
    // `reinsert` (the live vectors of the inputs that cannot be joined) with add_items. Lucene's hierarchy
    // rebalancing is not reproduced. Repair is parallel over flagged nodes per level with hnswlib's locks.
    struct LuceneStats {
        int64_t base_live = 0, base_dead = 0, reinserted = 0;
        int64_t flagged[8] = {0, 0, 0, 0, 0, 0, 0, 0};   // per level (levels >= 7 summed into 7)
        int64_t isolated = 0;
        uint64_t dcs_repair = 0, dcs_reinsert = 0;
        double copy_s = 0, repair_s = 0, reinsert_s = 0;
        // join path (deletion-free non-base input `join`): Lucene MergingHnswGraphBuilder.updateGraph
        int64_t joined = 0, join_set = 0;
        uint64_t dcs_join_set = 0, dcs_join_rest = 0;
        double join_s = 0;
        bool join_concurrent = false;
        int64_t join_ef = 0;   // layer-0 beam of the seeded insertion (Lucene: min(ef_c/2, 3M))
        // E5 post-merge degree floor (degree_floor > 0 only; see lucene_merge)
        double degree_floor = 0;
        int64_t floor_flagged[8] = {0, 0, 0, 0, 0, 0, 0, 0};        // nodes repaired, per level
        int64_t floor_below_after[8] = {0, 0, 0, 0, 0, 0, 0, 0};    // nodes still under the floor after the pass
        int64_t floor_isolated = 0;
        uint64_t dcs_floor = 0;
        double floor_s = 0, floor_deg0_before = 0, floor_deg0_after = 0;   // mean layer-0 degree before/after
    };
    // join != nullptr: after the base copy/repair, `join` (a deletion-free input graph, all of whose labels are live)
    // is joined as Lucene's MergingHnswGraphBuilder.updateGraph does: join set J = UpdateGraphsUtils.computeJoinSet
    // on its layer 0 (greedy cover, coverage k = degree < 9 ? 2 : ceil(degree/4)); J inserted with a full search in
    // ascending J ordinal order; every other node u (ascending ordinal) inserted with its layer-0 search seeded by
    // eps = {v, N_merged0(v)} over its `join` layer-0 neighbours v already in the merged graph (v < u or v in J),
    // beam min(ef_c/2, 3M) (join_ef > 0 overrides it: the beam study). threads > 1: J by parallel add_items, then the rest in parallel seeded from J neighbours
    // only (Lucene's concurrent merger, #16794). `reinsert` is inserted afterwards (inputs with deletions).
    // degree_floor > 0 (E5; 0 = off, identical to before): after the join and the re-insertion, every node of the
    // merged graph whose degree on a level is < degree_floor x the level budget (2M at layer 0, M above) is repaired
    // once by the same repair path as the flagged base nodes (beam search from its neighbours + heuristic connect,
    // update mode), top level first. Unlike floor_factor (Lucene's #16559 rule, which needs the node to have lost a
    // neighbour to a deletion in this merge and so never fires on deletion-free merges) there is no loss gate.
    static std::unique_ptr<HnswIndex> lucene_merge(const HnswIndex& base, const std::vector<uint8_t>& dead,
                                                   const std::vector<int32_t>& reinsert, int threads, uint64_t seed,
                                                   LuceneStats& st, double keep_factor = 0.85, double floor_factor = 0.5,
                                                   const HnswIndex* join = nullptr, int join_ef = 0,
                                                   double degree_floor = 0.0);

    // entries == nullptr: hnswlib's search (greedy descent through the hierarchy, then layer 0).
    // entries given: layer-0 beam search from that label only (the first entry; the common-entry
    // policy of the lifecycle driver). ef is max(ef, k).
    HnswSearchOut search_batch(const float* Q, int64_t nq, int ef, int k, const int32_t* entries, int n_entries,
                               int threads) const;

    std::shared_ptr<Space> space() const { return sp_; }
    int M() const { return M_; }
    int ef_construction() const { return efc_; }
    int64_t n() const { return (int64_t)sp_->n(); }
    int64_t n_nodes() const;
    int64_t n_edges() const;        // layer 0
    int64_t max_elements() const;
    std::vector<int32_t> degrees() const;    // int32[n] over global ids, 0 for absent (layer 0)
    std::vector<uint8_t> present() const;    // uint8[n]
    std::vector<int32_t> levels() const;     // int32[n] element level, -1 absent
    int max_level() const;
    int64_t entry_point() const;             // label of hnswlib's entry point, -1 if empty
    std::vector<int32_t> neighbors(int64_t label) const;   // layer-0 out-neighbour labels (empty if absent)
    std::vector<int32_t> in_degrees() const;   // int32[n] layer-0 in-degree over global ids (no CSR)
    void to_csr(std::vector<int64_t>& indptr, std::vector<int32_t>& indices) const;   // layer 0 over all n ids
    uint64_t metric_hops() const;
    uint64_t metric_list_dcs() const;
    void reset_metrics();

    hnswlib::HierarchicalNSW<float>* raw() const { return hnsw_.get(); }

private:
    struct CountedSpace;
    std::shared_ptr<Space> sp_;
    int M_, efc_;
    std::string kernel_;
    bool external_ = false;
    std::unique_ptr<CountedSpace> cspace_;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> hnsw_;
    // one query (in the Space's dtype): ids/dists ascending (<= k), using the hierarchy (entry < 0)
    // or layer 0 from `entry`
    void search_one(const void* q, int ef, int k, int64_t entry, std::vector<int64_t>& ids, std::vector<float>& d) const;
    // E4: hierarchy descent + layer-0 beam search (beam ef) bounded by a cross-segment top-K heap (hnsw_wrap.cpp)
    void search_one_shared(const void* q, int ef, SharedTopK& g, double greediness, SharedSync* ss = nullptr) const;
    // E4b (optimistic search): layer-0 beam search (beam ef) entered at several labels, no descent (Lucene's seeded
    // re-entry); and an exact top-k scan of the live elements (Lucene's exactSearch fallback)
    void search_one_seeded(const void* q, int ef, const std::vector<int64_t>& seeds, std::vector<int64_t>& ids,
                           std::vector<float>& d) const;
    void search_exact(const void* q, int k, std::vector<int64_t>& ids, std::vector<float>& d) const;
    friend HnswSearchOut search_separate(const float*, int64_t, int, int, const std::vector<const HnswIndex*>&, int);
    friend HnswSearchOut search_separate_shared(const float*, int64_t, int, int, const std::vector<const HnswIndex*>&, int,
                                                int, double, bool, std::vector<int32_t>*, int);
    friend HnswSearchOut search_separate_optimistic(const float*, int64_t, int, int, const std::vector<const HnswIndex*>&,
                                                    int, double, std::vector<int64_t>*);
    friend double hnsw_kernel_ns(const HnswIndex&, int64_t, int, int64_t);
};

// Search every index (from its own hierarchy) and merge the top-k by distance; dcs over all.
HnswSearchOut search_separate(const float* Q, int64_t nq, int ef, int k, const std::vector<const HnswIndex*>& idx,
                              int threads);

// E4: shared-threshold multi-segment search, the realistic "no merge" baseline. The indexes
// are searched one after the other (size_desc: by live element count, largest first, ties in the given order; else the
// given order) and every segment's layer-0 search is bounded by one global heap of the best `shared_k` live results
// collected so far over all segments (shared_k <= 0: shared_k = ef, i.e. Lucene's collector size; the beam of each
// segment is ef as in search_separate). greediness < 0: plain shared bound (prune against the global K-th distance as
// soon as the global heap is full); 0 <= greediness <= 1: Lucene MultiLeafKnnCollector's formula (see hnsw_wrap.cpp).
// Returns the top-k of the global heap; dcs = every distance evaluation (descents + layer 0) over all segments.
// order_out (optional) receives the segment search order (indexes into idx).
// sync_mode 0 ("live", the E4 default): the bound reads the global heap after every collected node (above).
// sync_mode 1 ("lucene", E4b): Lucene 9.10-10.2 MultiLeafKnnCollector synchronisation; needs 0 <= greediness <= 1
// (semantics and line citations in hnsw_wrap.cpp above SharedSync).
HnswSearchOut search_separate_shared(const float* Q, int64_t nq, int ef, int k, const std::vector<const HnswIndex*>& idx,
                                     int threads, int shared_k, double greediness, bool size_desc,
                                     std::vector<int32_t>* order_out = nullptr, int sync_mode = 0);

// E4b: Lucene >= 10.3 optimistic multi-segment search (AbstractKnnVectorQuery on apache/lucene main; semantics and line
// citations in hnsw_wrap.cpp above search_separate_optimistic). K = ef is Lucene's query k. reentries (optional, nq):
// number of segments re-entered per query.
HnswSearchOut search_separate_optimistic(const float* Q, int64_t nq, int ef, int k, const std::vector<const HnswIndex*>& idx,
                                         int threads, double lambda = 16.0, std::vector<int64_t>* reentries = nullptr);

// thread-local exact distance counter used by the wrapped distance function
uint64_t hnsw_thread_dcs();

// Calibration micro-benchmark: `iters` distances between random pairs of the index's points
// through (kind 0) hnswlib's own kernel pointer, (1) the counting wrapper pointer, (2) inline
// mb::l2sq; pairs drawn from the first `range` points (0 = all: memory-bound like a real search;
// e.g. 2048 = cache-hot kernel cost); returns ns per distance (the checksum keeps the loop alive).
double hnsw_kernel_ns(const HnswIndex& h, int64_t iters, int kind, int64_t range);

}  // namespace mb
