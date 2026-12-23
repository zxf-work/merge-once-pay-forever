// Merge operators over FlatGraphs with disjoint vertex sets.
// Ports of mvi/merge.py (union, stitch_by_search, insert_merge) and
// mvi/batch.py (collect_by_search, collect_by_closure, apply_batch, closure_merge_batched).
#pragma once
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "flatgraph.h"

namespace mb {

// Candidate lists in insertion order: (node, candidate ids). Distances are never carried
// because apply_batch recomputes them (prototype accounting).
struct CandList {
    std::vector<int32_t> nodes;
    std::vector<std::vector<int32_t>> cands;
    size_t size() const { return nodes.size(); }
    bool empty() const { return nodes.empty(); }
    void add(int32_t u, std::vector<int32_t> c) {
        nodes.push_back(u);
        cands.push_back(std::move(c));
    }
};

// CSR of in-neighbours over all n ids (each row ascending, for any thread count).
struct ReverseAdj {
    std::vector<int64_t> indptr;
    std::vector<int32_t> indices;
};
// threads > 1: atomic count, parallel prefix sum, atomic fill, per-row sort (identical CSR); ph = phase charged by the
// worker threads (thread 0 also charges the caller's open phase).
ReverseAdj reverse_adjacency(const FlatGraph& g, int threads = 1, int ph = PH_CL_REVADJ);

std::unique_ptr<FlatGraph> union_graphs(const FlatGraph& gA, const FlatGraph& gB);
// copy gA and insert B_ids in a seeded permutation; threads > 1 = batched parallel insertion
// (FlatGraph::insert_many; threads == 1 reproduces the sequential result exactly).
std::unique_ptr<FlatGraph> insert_merge(const FlatGraph& gA, const std::vector<int32_t>& B_ids, int ef_c, uint64_t seed,
                                        int threads = 1, int batch = 1024);
// the same insertion into gA itself (no copy; identical result for the same seed/threads)
void insert_merge_inplace(FlatGraph& gA, const std::vector<int32_t>& B_ids, int ef_c, uint64_t seed, int threads = 1,
                          int batch = 1024);
void stitch_by_search(FlatGraph& g, const std::vector<int32_t>& nodes, const FlatGraph& other, int ef_s, bool reverse);

// Parallel variants (threads > 1) return exactly the serial result: same nodes, same candidate lists in the same
// order (per-thread scratch, per-block outputs concatenated in input order). `ph`: phase charged by worker threads.
CandList collect_by_search(const FlatGraph& g, const std::vector<int32_t>& nodes, const FlatGraph& other, int ef_s,
                           int threads = 1, int ph = PH_CL_SEED_SEARCH);
CandList collect_by_closure(const FlatGraph& g, const std::vector<int32_t>& nodes, const int8_t* side_of,
                            const ReverseAdj& rev, const std::vector<uint8_t>& has_cross, int hops, int threads = 1,
                            int ph = PH_CL_PROP_COLLECT);
// Returns the number of nodes whose lists changed. ph_prune / ph_reverse: phase-timer ids of the two halves; cls:
// provenance class of the candidate edges (reverse deliveries are PV_REVERSE).
// threads > 1 (requires distinct cands.nodes; falls back to the serial code otherwise): (1) per-vertex prune of
// own ∪ candidates in parallel, each vertex writing only its own list; (2) reverse deliveries grouped by receiver
// (counting sort, sources in batch order as in the serial stable sort) and processed in parallel over receivers,
// each receiver's list touched by one thread. No locks; the result equals the serial one bit for bit (every write
// depends only on the written vertex's own list and on vectors).
int64_t apply_batch(FlatGraph& g, const CandList& cands, int ph_prune = PH_CL_PROP_PRUNE, int ph_reverse = PH_CL_PROP_REVERSE,
                    int cls = PV_PROP, int threads = 1);

struct ClosureStats {
    uint64_t dcs = 0;
    int64_t n_seeds = 0;
    int64_t n_rounds = 0;
    int64_t n_fallback = 0;
    int64_t n_cross_after_seeds = 0;
    // per propagation round: (round, vertices stitched, dcs of the round, ns of the round)
    std::vector<std::array<int64_t, 4>> round_log;
};

// Diagnosis interventions: rewrite the lists of `nodes` (sequential when threads == 1).
// keep: uint8 per current slot, aligned with to_csr() order of the whole graph (nnz entries; 1 = keep the slot).
// cand: m x K candidate ids (-1 = none) with distances cd (m x K, may be null when prune == false) for node i.
// prune == true: the kept slots are fixed, candidates are taken in ascending distance and accepted iff not
// alpha-dominated by any already selected neighbour (fixed or new; alpha-RNG rule of FlatGraph::prune), up to R.
// prune == false (random backfill): candidates are appended in the given order (skipping duplicates and u) until
// the list has target_deg[i] entries (or R; target_deg may be null).  New slots get provenance `cls`.
// Returns the number of distance computations spent.
uint64_t refill_lists(FlatGraph& g, const std::vector<int32_t>& nodes, const uint8_t* keep, int64_t nnz,
                      const int32_t* cand, const float* cd, int K, const int32_t* target_deg, bool prune, int cls,
                      int threads);
// side_of: int8 over all n ids (0 = gA side, 1 = gB side). gA/gB are the pre-union graphs.
ClosureStats closure_merge_batched(FlatGraph& g, const int8_t* side_of, const std::vector<int32_t>& seeds,
                                   const FlatGraph& gA, const FlatGraph& gB, int ef_s, int refine_passes,
                                   bool verbose, int threads = 1, int prop_beam = 0, int cover = 0);
// cover: 0 = default has_cross rule; 1 = incoming (side 1) vertices must take their own step; 2 = all vertices.
// prop_beam > 0 (closure_search): propagation candidates come from a width-prop_beam beam search of
// the other side's pre-union graph entered at the closure-hop set, instead of the closure-hop set itself.

// ---- delete consolidation ----
struct ConsolidateStats {
    uint64_t dcs = 0;
    int64_t n_dead = 0;        // dead vertices removed (present in g)
    int64_t n_affected = 0;    // live vertices that had >= 1 dead out-neighbour
    int64_t n_isolated = 0;    // live vertices left with degree 0
    bool entry_reset = false;  // every entry was dead: entry reset to the exact medoid of the survivors
};
// Remove the vertices with dead[u] != 0 from g and repair the live vertices that pointed to them.
// policy "fresh": FreshDiskANN Alg. 4: candidates = (N(p) minus dead) ∪ (N(v) minus dead, v ∈ dead N(p)), minus p;
//   alpha-RNG prune (FlatGraph::prune) to R; distances counted (one per candidate + the prune's).
// policy "drop": the dead ids are removed from every list, no repair, no distances.
// Parallel over affected vertices: each writes only its own list and reads its own list and dead lists
// (never rewritten), so the result is identical for every thread count. Clears g's tombstones.
ConsolidateStats consolidate(FlatGraph& g, const uint8_t* dead, const std::string& policy, int threads = 1);

}  // namespace mb
