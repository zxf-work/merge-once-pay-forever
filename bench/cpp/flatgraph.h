// FlatGraph: fixed-slot adjacency proximity graph (port of mvi/graph.py::Graph).
//   adjacency : int32[n*R], -1 padded; deg int32[n]; present uint8[n]; entries.
//   Vertex ids are global (0..n-1 over the whole vector matrix) so graphs over disjoint
//   id sets can be unioned by copying rows.
//
// Build / insert_merge are sequential with threads == 1 (parity with the prototype) and
// hnswlib-style concurrent with threads > 1: the insertion permutation is cut into batches of
// `batch` points, each batch is an OpenMP parallel loop over its points, and every neighbour-
// list read/write goes through a striped array of MB_LOCK_STRIPES mutexes keyed by node id
// (set_neighbors, add_reverse_edges and the search's neighbour read while `concurrent_` is
// set). threads == 1 reproduces the sequential graph bit for bit; threads > 1 changes the
// graph slightly (a point inserted concurrently with its near neighbours may not see them,
// and reverse edges arrive in scheduling order), exactly like hnswlib's parallel addItems.
#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include "phase.h"
#include "space.h"

namespace mb {

// ---- edge provenance ----
// Per adjacency slot a 1-byte class and a 1-byte creation round (the change epoch at creation, clamped to 255),
// allocated only for graphs created while set_provenance(true) is in effect (2 B x n x R; 64 MB at 1M, R=32).
// Low 3 bits = origin class; bit 3 (PV_SURVIVOR) = the edge was kept through a merge-time re-prune of its list.
// Every write path maintains it: an id already in the old list keeps its class/round, a new id gets the class of the
// write path (insert beam: PV_BUILD during build(), PV_SEARCH during insert_merge; closure seeds / stitch / fallback:
// PV_SEARCH; closure propagation and refine: PV_PROP; reverse edges: PV_REVERSE; interventions: PV_INTERVENTION /
// PV_RANDOM). union_graphs copies both arrays row by row.
enum ProvClass : uint8_t {
    PV_BUILD = 0, PV_SEARCH = 1, PV_PROP = 2, PV_REVERSE = 3, PV_INTERVENTION = 4, PV_RANDOM = 5, PV_UNKNOWN = 7,
    PV_SURVIVOR = 0x08
};
void set_provenance(bool on);   // graphs constructed from now on carry provenance
bool get_provenance();

// Instrumented search (D1/D2 search-path anatomy): same beam search and the same results/dcs as search(), but the
// distances of one expansion are computed in a block before the heap updates (same order, same values), with
// steady_clock ticks around the visited-set loop, the distance block and the heap work of every hop.
struct SearchTrace {
    std::vector<int32_t> ids;
    std::vector<float> dists;
    int64_t hops = 0;           // expansions (nodes whose list was scanned)
    int64_t dcs = 0;            // distance computations (entries included)
    int64_t nav_hops = -1, nav_dcs = -1;   // first hop after which best <= radius (-1: never reached)
    int64_t nav_ns = -1;
    int64_t total_ns = 0, kernel_ns = 0, queue_ns = 0, visit_ns = 0;
    std::vector<int32_t> hop_dcs;    // new distances per expansion
    std::vector<int32_t> expanded;   // expanded node per hop
    std::vector<int32_t> vis_ids;    // every evaluated node
    std::vector<int32_t> vis_parent; // the expanded node whose list produced it (-1: entry)
};

constexpr int MB_LOCK_STRIPES = 65536;

// Change epoch: every neighbour-list write that actually changes the list stamps the node with
// the current epoch (set by the driver before each operator, e.g. the merge round). -1 = never
// written. Preserved by copy / union; cheap (one R-element compare per list write). Read back
// with FlatGraph::stamps().
void set_change_epoch(int32_t e);
int32_t get_change_epoch();

// Per-thread search visit set, shared by every graph in the process (sized to the largest n seen):
// 'bitset' (default): n/8 bytes + a touched list cleared after each search (64 threads at 1B =
// 8 GB instead of 256 GB); 'tags': uint32 epoch tags (4n bytes per thread, no clearing).
// Call between searches only (not from inside a parallel region).
void set_visit_mode(const std::string& mode);
std::string get_visit_mode();

struct SearchResult {
    std::vector<int32_t> ids;   // sorted ascending by distance (top-ef, or first k)
    std::vector<float> dists;
    std::vector<int32_t> vis_ids;   // every evaluated node (only if requested)
    std::vector<float> vis_d;
};

struct IdDist {
    int32_t id;
    float d;
};

class FlatGraph {
public:
    FlatGraph(std::shared_ptr<Space> sp, int R = 32, float alpha = 1.2f, bool keep_pruned = false);

    // ---- basic accessors ----
    std::shared_ptr<Space> space() const { return sp_; }
    int R() const { return R_; }
    float alpha() const { return alpha_; }
    bool keep_pruned() const { return keep_pruned_; }
    int64_t n() const { return n_; }
    int64_t n_nodes() const { return n_present_.load(); }
    int64_t n_edges() const;
    const std::vector<int32_t>& adj() const { return adj_; }
    const std::vector<int32_t>& deg() const { return deg_; }
    const std::vector<uint8_t>& present() const { return present_; }
    const std::vector<int32_t>& stamps() const { return stamp_; }
    void set_stamp(int64_t u, int32_t s) { stamp_[u] = s; }
    std::vector<int32_t>& entries() { return entries_; }
    const std::vector<int32_t>& entries() const { return entries_; }
    void set_entries(std::vector<int32_t> e) { entries_ = std::move(e); }
    const int32_t* nbrs(int64_t u) const { return adj_.data() + u * R_; }
    int32_t degree(int64_t u) const { return deg_[u]; }
    bool is_present(int64_t u) const { return present_[u] != 0; }
    std::vector<int32_t> nodes() const;
    std::vector<int32_t> in_degrees() const;   // int32[n] in-degree over present nodes (no CSR)

    // ---- tombstones ----
    // dead: uint8[n] (1 = deleted) or empty to clear. search() then expands dead vertices like live ones but never
    // returns them (hnswlib markDelete / FreshDiskANN query semantics; the beam keeps ef live results). Without
    // tombstones search() is unchanged bit for bit. search_traced() ignores tombstones (diagnosis only).
    void set_tombstones(std::vector<uint8_t> dead) { dead_ = std::move(dead); }
    const std::vector<uint8_t>& tombstones() const { return dead_; }
    bool is_dead(int64_t u) const { return !dead_.empty() && dead_[u] != 0; }
    // physically remove vertices (degree 0, absent); does not touch other lists
    void remove_nodes(const std::vector<int32_t>& ids);

    // Overwrite u's list (marks u present). ids must have size <= R. Provenance (if enabled): ids already in u's list
    // keep their class/round (+PV_SURVIVOR if `pruned` and the epoch > 0 and the list changed); new ids get `cls`
    // (-1 = the graph's insertion class) and the current epoch.
    void set_neighbors(int64_t u, const int32_t* ids, int cnt, int cls = -1, bool pruned = false);
    // provenance
    bool has_provenance() const { return !prov_.empty(); }
    void enable_provenance();   // allocate (existing slots: PV_UNKNOWN, round 0)
    const std::vector<uint8_t>& prov() const { return prov_; }
    const std::vector<uint8_t>& born() const { return born_; }
    void set_row_provenance(int64_t u, const uint8_t* pv, const uint8_t* bn);   // deg(u) entries each
    void set_insert_class(int c) { ins_cls_ = c; }
    int insert_class() const { return ins_cls_; }
    // copy u's row (adjacency, degree, stamp, provenance) from another graph over the same Space
    void copy_row_from(const FlatGraph& src, int64_t u);
    void copy_from(const FlatGraph& o);   // same space; copies adjacency, presence, entries
    std::unique_ptr<FlatGraph> copy() const;

    // ---- search (prototype beam search) ----
    // q: query vector in the Space's dtype (d floats, or d bytes for uint8). ef >= 1. k <= 0
    // means "return all top-ef". entries==nullptr -> use the graph's entries.
    SearchResult search(const void* q, int ef, int k, const int32_t* entries, int n_entries,
                        bool want_visited) const;
    // instrumented search; radius = squared-L2 radius that ends the navigation phase (<0: never)
    SearchTrace search_traced(const void* q, int ef, int k, const int32_t* entries, int n_entries, float radius) const;

    // ---- neighbour selection ----
    // alpha-RNG prune over candidates (ids, dists to u). Candidates are sorted by distance;
    // c is kept iff d(c,u) < alpha * d(c,s) for every already-selected s. The distances
    // d(c, sel) are computed (and counted) in one batch per candidate exactly as the
    // prototype does. Returns (id, d(u,id)) of the selected, at most R.
    std::vector<IdDist> prune(int64_t u, const int32_t* cids, const float* cds, int64_t cnt) const;

    // Add u into each neighbour v's list (reverse edge), re-pruning v on overflow.
    void add_reverse_edges(int64_t u, const std::vector<IdDist>& nbrs);

    // ---- build ----
    void insert(int64_t u, int ef_c);
    // Insert `order` as given (first point sequentially if the graph is empty), then batches of
    // `batch` points, each an OpenMP parallel loop over `threads` threads (1 = sequential).
    void insert_many(const std::vector<int32_t>& order, int ef_c, int threads, int batch);
    // Seeded permutation (mt19937_64 + portable Fisher-Yates, see rng.h: NOT numpy's
    // default_rng stream, but bit-identical on every machine); entry = 'medoid' (exact: nearest to the mean of all ids, default),
    // 'medoid_sample' (prototype: mean of a 5000 sample) or 'first'; insertion by insert_many.
    void build(const std::vector<int32_t>& ids, int ef_c, uint64_t seed, const std::string& entry, int threads = 1,
               int batch = 1024);

    // bytes of the per-thread visit set for n points in the current visit mode (memory estimate)
    static size_t scratch_bytes_per_thread(int64_t n);

private:
    std::shared_ptr<Space> sp_;
    int R_;
    float alpha_;
    bool keep_pruned_;
    int64_t n_;
    std::atomic<int64_t> n_present_{0};
    std::vector<int32_t> adj_;
    std::vector<int32_t> deg_;
    std::vector<uint8_t> present_;
    std::vector<int32_t> stamp_;   // change epoch of the last list write, -1 never
    std::vector<int32_t> entries_;
    std::vector<uint8_t> dead_;          // tombstones (empty = none)
    std::vector<uint8_t> prov_, born_;   // provenance per slot (empty = off)
    int ins_cls_ = PV_BUILD;             // class of edges created by insert()
    // Striped per-node locks (node u -> locks_[u % MB_LOCK_STRIPES]); used only while
    // concurrent_ is set (parallel build / insert_merge).
    mutable std::unique_ptr<std::mutex[]> locks_;
    bool concurrent_ = false;
    std::mutex& lock_of(int64_t u) const { return locks_[(size_t)u % MB_LOCK_STRIPES]; }
    void set_neighbors_unlocked(int64_t u, const int32_t* ids, int cnt, int cls = -1, bool pruned = false);
    void write_row(int64_t u, const int32_t* ids, int cnt, int cls, bool pruned);   // list + provenance + stamp
};

}  // namespace mb
