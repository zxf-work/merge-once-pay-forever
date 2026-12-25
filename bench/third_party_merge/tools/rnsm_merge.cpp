// rnsm_merge: leaf builds and two-way merges with the RNSM code (JingLiuchang/hnsw-merge, hnswlib/mergealg.h,
// MergeHierarchicalNSW::mgraph_merge with method RGTM = RNSM or NGM = the CM baseline of the RNSM paper) for the
// repeated-merge driver bench/driver/lifecycle_ext.py (operators rnsm, rnsm_ngm).
//
// Modes
//   build <vectors.fvecs|.bvecs> <lo> <hi> <M> <efc> <threads> <labelmap.i64> <out.hnswlib>
//       Their hnswlib HierarchicalNSW (seed 100, addPoint in parallel, as their examples/cpp/test_hnsw_index.cpp) over
//       rows [lo, hi) of the vector file; label of row i = labelmap[i] (int64 global id); max_elements = hi - lo.
//   merge <RGTM|NGM> <acc.hnswlib> <leaf.hnswlib> <dim> <out_prefix> [options]
//       mgraph_merge(2, graphs, params) on the two index files, then
//         <out_prefix>.hnswlib  their saveIndex (the stock hnswlib 0.8.0 layout), labels = global ids; this file is
//                               both the evaluated graph and the accumulated input of the next merge;
//         <out_prefix>.l0csr    int64 n, int64 indptr[n+1], int32 indices, int64 entry, int32 levels[n] (global ids).
//       Options (defaults = the authors' scripts/test_RGTM_merge.sh values for sift):
//         --M 16              merged-graph M (layer-0 capacity 2M; must equal the inputs' M)
//         --global_ef 40      their "global_ef" = ef_construction of the merged index (RGTM global search; NGM ef)
//         --local_ef 10       RGTM local sliding ef            --self_ef 3   RGTM block construction (self kNN) ef
//         --et 0 --ratio 1.0  early termination flag / ratio   --order unweighted-graph   their merge_order_selection
//         --direction acc_first|leaf_first   which input is the searched-from graph G1 of their
//                             *_merge_into_later(G1, G2) (G1's nodes search G2 and get new lists; G2's nodes receive
//                             reverse edges only). The wrapper places the inputs in the graph vector so that the pair
//                             produced by --order for two graphs has the chosen graph first. Default acc_first: the
//                             accumulated index is G1, which is what their code does with the inputs in the order
//                             (accumulated, leaf) and the order selection unweighted-graph (pair (0, 1)).
//         --threads T         OpenMP threads (default: OMP_NUM_THREADS / runtime default)
//
// Ids. mgraph_merge maps graph g's local label l to the merged id globalid_offset[g] + l and copies graph g's nodes in
// internal-id order to the same block, i.e. it assumes label == internal id inside every input (true for the
// sub-indexes of their pipeline, labels 0..n_g-1). Our inputs carry global-id labels, so the wrapper sets every input
// label to its internal id before the merge, checks after the merge that merged node k carries label k, and then
// writes the original global ids back (block g, position i -> original label of internal id i of input g). The entry
// point (their rule: entry of the input with the highest top level, mapped by the same offset) follows the same map.
//
// Cost. merge_dcs counts every call of the distance function during mgraph_merge (a counting wrapper around the
// space's distance function, per-thread counters): the same quantity as the HNSW-Merger wrapper's counter.
// merge_dcs_theirs is the sum of their metric_distance_computations counters. During a merge only the upper-level
// greedy descent of Global_merge increments it (hnswalg.h; the layer-0 searches are instantiated with
// collect_metrics = false, and the pruning / candidate distances in mergealg.h are never counted), so it is far below
// the true count and is recorded for reference only. merge_wall_s / merge_cpu_s (getrusage, all threads) cover
// the mgraph_merge call only. Their printed timers (block construction) are captured into "phases".
// Searches. n_pivots = nodes of G1 that run a global search from G2's entry point (RGTM: block heads, from their
// "L : G" line; NGM: every node of G1), n_followers = nodes of G1 that run a local search seeded by their head's
// results (RGTM block members; NGM 0). Every node of G1 gets exactly one of the two; there is no fallback search in
// the code. G2's nodes get no search (reverse edges only). n_g1 / n_g2 are the sizes of G1 / G2.
//
// Build: g++ -O3 -march=native -fopenmp -std=c++17 -DNDEBUG -I <shim> -I <hnsw-merge> rnsm_merge.cpp -o rnsm_merge
// (<shim> provides tbb/parallel_sort.h; see shim/README.)
#include "hnswlib/hnswlib.h"
#include <omp.h>
#include <sys/resource.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <vector>

// ---- distance-call counter: per-thread slots (never freed, so threads may exit), summed on demand ----
struct Slot { unsigned long long n = 0; };
static std::mutex g_slots_mu;
static std::vector<Slot*> g_slots;
static Slot* new_slot() { Slot* s = new Slot(); std::lock_guard<std::mutex> g(g_slots_mu); g_slots.push_back(s); return s; }
static thread_local Slot* t_slot = nullptr;
static unsigned long long dist_calls() {
    std::lock_guard<std::mutex> g(g_slots_mu);
    unsigned long long s = 0;
    for (auto* p : g_slots) s += p->n;
    return s;
}
static hnswlib::DISTFUNC<float> g_inner = nullptr;
static float counted_dist(const void* a, const void* b, const void* p) {
    if (!t_slot) t_slot = new_slot();
    t_slot->n++;
    return g_inner(a, b, p);
}
class CountingL2 : public hnswlib::SpaceInterface<float> {
    hnswlib::L2Space inner_;
 public:
    explicit CountingL2(size_t dim) : inner_(dim) { g_inner = inner_.get_dist_func(); }
    size_t get_data_size() override { return inner_.get_data_size(); }
    hnswlib::DISTFUNC<float> get_dist_func() override { return counted_dist; }
    void* get_dist_func_param() override { return inner_.get_dist_func_param(); }
};

static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double cpu_s() { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_utime.tv_sec + r.ru_utime.tv_usec * 1e-6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec * 1e-6; }
static double rss_mb() { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / 1024.0; }
static void die(const std::string& m) { fprintf(stderr, "rnsm_merge: %s\n", m.c_str()); exit(2); }

static std::vector<int64_t> read_i64(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) die("cannot open " + path);
    f.seekg(0, std::ios::end); size_t sz = f.tellg(); f.seekg(0);
    std::vector<int64_t> v(sz / 8); f.read((char*)v.data(), sz);
    return v;
}

// rows [lo, hi) of an .fvecs (float32) or .bvecs (uint8, widened) file
static std::vector<float> read_rows(const std::string& path, size_t lo, size_t hi, size_t& dim) {
    const bool bvecs = path.size() > 6 && path.substr(path.size() - 6) == ".bvecs";
    std::ifstream f(path, std::ios::binary);
    if (!f) die("cannot open " + path);
    int32_t d = 0; f.read((char*)&d, 4); dim = (size_t)d;
    const size_t esz = bvecs ? 1 : 4, rec = 4 + esz * dim, n = hi - lo;
    std::vector<float> X(n * dim);
    std::vector<char> buf(rec * std::min<size_t>(n, 65536));
    f.seekg((std::streamoff)(lo * rec));
    for (size_t s = 0; s < n; s += 65536) {
        const size_t c = std::min<size_t>(65536, n - s);
        f.read(buf.data(), rec * c);
        if ((size_t)f.gcount() != rec * c) die("short read in " + path);
        for (size_t i = 0; i < c; i++) {
            const char* r = buf.data() + i * rec + 4;
            float* o = X.data() + (s + i) * dim;
            if (bvecs) for (size_t j = 0; j < dim; j++) o[j] = (float)(uint8_t)r[j];
            else std::memcpy(o, r, 4 * dim);
        }
    }
    return X;
}

static int build(int argc, char** argv) {
    if (argc != 10) die("usage: build <vectors.fvecs|.bvecs> <lo> <hi> <M> <efc> <threads> <labelmap.i64> <out.hnswlib>");
    const std::string vf = argv[2], mapf = argv[8], out = argv[9];
    const size_t lo = std::stoull(argv[3]), hi = std::stoull(argv[4]), M = std::stoul(argv[5]), efc = std::stoul(argv[6]);
    const int T = std::stoi(argv[7]);
    size_t dim = 0;
    std::vector<float> X = read_rows(vf, lo, hi, dim);
    const std::vector<int64_t> map = read_i64(mapf);
    if (map.size() < hi) die("labelmap shorter than hi");
    const size_t n = hi - lo;
    CountingL2 space(dim);
    auto* g = new hnswlib::HierarchicalNSW<float>(&space, n, M, efc, 100);
    omp_set_num_threads(T);
    const unsigned long long d0 = dist_calls();
    const double t0 = now_s(), c0 = cpu_s();
#pragma omp parallel for schedule(dynamic, 64)
    for (size_t i = 0; i < n; i++) g->addPoint(X.data() + i * dim, (hnswlib::labeltype)map[lo + i]);
    const double wall = now_s() - t0, cpu = cpu_s() - c0;
    const unsigned long long dcs = dist_calls() - d0;
    g->saveIndex(out);
    printf("{\"mode\": \"build\", \"n\": %zu, \"dim\": %zu, \"lo\": %zu, \"hi\": %zu, \"M\": %zu, \"efc\": %zu, \"threads\": %d, "
           "\"build_wall_s\": %.4f, \"build_cpu_s\": %.4f, \"build_dcs\": %llu, \"maxlevel\": %d, \"peak_rss_mb\": %.1f}\n",
           n, dim, lo, hi, M, efc, T, wall, cpu, dcs, g->maxlevel_, rss_mb());
    delete g;
    return 0;
}

// the (G1, G2) pair their merge_order_selection produces for m = 2 (mergealg.h::mgraph_merge)
static std::pair<unsigned, unsigned> pair_for_two(const std::string& order) {
    std::vector<std::pair<unsigned, unsigned>> mo;
    if (order == "unweighted-graph") unweighted_graph_order(2, mo);
    else if (order == "pairwise") mo.emplace_back(0, 1);
    else if (order == "path") {   // same code as theirs: shuffle with mt19937(42), then consecutive pairs
        std::vector<unsigned> nodes{0, 1};
        std::mt19937 g(42);
        std::shuffle(nodes.begin(), nodes.end(), g);
        mo.emplace_back(nodes[0], nodes[1]);
    } else die("unsupported --order " + order + " (unweighted-graph | pairwise | path)");
    if (mo.size() != 1) die("order " + order + " gives " + std::to_string(mo.size()) + " pairs for two graphs");
    return mo[0];
}

static std::map<std::string, double> parse_timers(const std::string& txt) {
    static const std::pair<const char*, const char*> keys[] = {
        {"Greedy Block Construction Breakdown: kNN search time:", "block_self_knn_s"},
        {"Greedy Block Construction Breakdown: reverse NN construction time:", "block_reverse_nn_s"},
        {"Greedy Block Construction Breakdown: blocking time:", "block_select_s"}};
    std::map<std::string, double> out;
    std::istringstream is(txt); std::string line;
    while (std::getline(is, line))
        for (auto& k : keys) {
            size_t p = line.find(k.first);
            if (p != std::string::npos) out[k.second] += std::atof(line.c_str() + p + std::strlen(k.first));
        }
    return out;
}

static int merge(int argc, char** argv) {
    if (argc < 7) die("usage: merge <RGTM|NGM> <acc.hnswlib> <leaf.hnswlib> <dim> <out_prefix> [options]");
    const std::string method = argv[2], pa = argv[3], pb = argv[4], out = argv[6];
    const size_t dim = std::stoul(argv[5]);
    size_t M = 16; int gef = 40, lef = 10, sef = 3, et = 0, T = 0; float ratio = 1.0f;
    std::string order = "unweighted-graph", direction = "acc_first";
    for (int i = 7; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--M") M = std::stoul(v);
        else if (k == "--global_ef") gef = std::stoi(v);
        else if (k == "--local_ef") lef = std::stoi(v);
        else if (k == "--self_ef") sef = std::stoi(v);
        else if (k == "--et") et = std::stoi(v);
        else if (k == "--ratio") ratio = std::stof(v);
        else if (k == "--order") order = v;
        else if (k == "--direction") direction = v;
        else if (k == "--threads") T = std::stoi(v);
        else die("unknown option " + k);
    }
    if (method != "RGTM" && method != "NGM") die("method must be RGTM or NGM");
    if (direction != "leaf_first" && direction != "acc_first") die("--direction leaf_first | acc_first");
    if (T > 0) omp_set_num_threads(T);
    CountingL2 space(dim);
    const double tl0 = now_s();
    auto* A = new hnswlib::HierarchicalNSW<float>(&space);
    auto* B = new hnswlib::HierarchicalNSW<float>(&space);
    A->loadIndex(pa, &space);
    B->loadIndex(pb, &space);
    const double load_s = now_s() - tl0;
    for (auto* g : {A, B}) {
        if (g->cur_element_count != g->max_elements_) die("input with cur_element_count != max_elements (their id offsets use max_elements)");
        if (g->M_ != M) die("input M differs from --M (layer-0 rows are copied as is)");
    }
    hnswlib::HierarchicalNSW<float>* G1 = direction == "leaf_first" ? B : A;
    hnswlib::HierarchicalNSW<float>* G2 = direction == "leaf_first" ? A : B;
    const auto pr = pair_for_two(order);
    std::vector<hnswlib::HierarchicalNSW<float>*> graphs(2);
    graphs[pr.first] = G1;
    graphs[pr.second] = G2;
    // labels -> internal ids (see header), remembering the original global ids
    std::vector<std::vector<hnswlib::labeltype>> orig(2);
    for (int g = 0; g < 2; g++) {
        const size_t n = graphs[g]->cur_element_count;
        orig[g].resize(n);
        for (size_t i = 0; i < n; i++) { orig[g][i] = graphs[g]->getExternalLabel(i); graphs[g]->setExternalLabel(i, i); }
    }
    const size_t n = A->cur_element_count + B->cur_element_count;
    fprintf(stderr, "loaded acc n=%zu maxlevel=%d, leaf n=%zu maxlevel=%d, M=%zu; method=%s G=%d L=%d S=%d ET=%d ratio=%.3f order=%s "
            "direction=%s pair=(%u,%u) threads=%d\n", (size_t)A->cur_element_count, A->maxlevel_, (size_t)B->cur_element_count,
            B->maxlevel_, M, method.c_str(), gef, lef, sef, et, ratio, order.c_str(), direction.c_str(), pr.first, pr.second,
            omp_get_max_threads());
    auto* G = new hnswlib::MergeHierarchicalNSW<float>(&space, n, M, gef);
    hnswlib::Parameters params;   // as their examples/cpp/test_{RGTM,NGM}_merge.cpp
    params.Set<bool>("early_terminate", et);
    params.Set<float>("et_ratio", ratio);
    if (method == "RGTM") { params.Set<int>("local_ef", lef); params.Set<int>("self_ef", sef); }
    params.Set<std::string>("method", method);
    params.Set<std::string>("merge_order_selection", order);
    params.Set<std::string>("merge_order_file", "None");
    params.Set<bool>("print", true);
    A->metric_distance_computations = 0; B->metric_distance_computations = 0; G->metric_distance_computations = 0;
    std::ostringstream cap;   // their timers go to std::cout from the calling thread
    std::cout.flush();
    std::streambuf* old = std::cout.rdbuf(cap.rdbuf());
    const unsigned long long d0 = dist_calls();
    const double t0 = now_s(), c0 = cpu_s();
    G->mgraph_merge(2, graphs, params);
    const double wall = now_s() - t0, cpu = cpu_s() - c0;
    const unsigned long long dcs = dist_calls() - d0;
    std::cout.rdbuf(old);
    fputs(cap.str().c_str(), stderr);
    const long long theirs = (long long)A->metric_distance_computations + (long long)B->metric_distance_computations
                             + (long long)G->metric_distance_computations;
    const double rss = rss_mb();
    if ((size_t)G->cur_element_count != n) die("merged index has " + std::to_string((size_t)G->cur_element_count) + " elements, expected " + std::to_string(n));
    // id check and restore of the global ids
    size_t bad = 0;
    for (size_t k = 0; k < n; k++) if (G->getExternalLabel(k) != k) bad++;
    if (bad) die(std::to_string(bad) + " merged nodes do not carry label == merged id; id map would be wrong");
    for (int g = 0; g < 2; g++) {
        const size_t off = G->globalid_offset[g];
        for (size_t i = 0; i < orig[g].size(); i++) G->setExternalLabel(off + i, orig[g][i]);
    }
    if ((size_t)G->enterpoint_node_ >= n) die("entry point out of range");
    const double ts0 = now_s();
    G->saveIndex(out + ".hnswlib");
    // layer-0 CSR by global id
    int64_t N = 0;
    for (size_t i = 0; i < n; i++) N = std::max<int64_t>(N, (int64_t)G->getExternalLabel(i) + 1);
    std::vector<int64_t> indptr(N + 1, 0); std::vector<int32_t> deg(N, 0), levels(N, -1);
    for (size_t i = 0; i < n; i++) {
        const int64_t g = (int64_t)G->getExternalLabel(i);
        deg[g] = (int32_t)G->getListCount(G->get_linklist0((hnswlib::tableint)i));
        levels[g] = G->element_levels_[i];
    }
    for (int64_t u = 0; u < N; u++) indptr[u + 1] = indptr[u] + deg[u];
    std::vector<int32_t> ind(indptr[N]);
    for (size_t i = 0; i < n; i++) {
        auto* ll = G->get_linklist0((hnswlib::tableint)i);
        const int c = G->getListCount(ll);
        const auto* d = (const hnswlib::tableint*)(ll + 1);
        int64_t o = indptr[(int64_t)G->getExternalLabel(i)];
        for (int j = 0; j < c; j++) ind[o + j] = (int32_t)G->getExternalLabel(d[j]);
    }
    const int64_t entry = (int64_t)G->getExternalLabel(G->enterpoint_node_);
    {
        std::ofstream o(out + ".l0csr", std::ios::binary);
        o.write((const char*)&N, 8); o.write((const char*)indptr.data(), 8 * (N + 1)); o.write((const char*)ind.data(), 4 * indptr[N]);
        o.write((const char*)&entry, 8); o.write((const char*)levels.data(), 4 * N);
    }
    const double save_s = now_s() - ts0;
    long long n_followers = -1, n_pivots = -1;
    if (method == "NGM") { n_pivots = (long long)G1->cur_element_count; n_followers = 0; }
    else {
        const std::string t = cap.str();
        const size_t p = t.find("L : G = ");
        if (p != std::string::npos) sscanf(t.c_str() + p, "L : G = %lld : %lld", &n_followers, &n_pivots);
        if (n_pivots < 0 || n_followers + n_pivots != (long long)G1->cur_element_count) die("could not read their block counts");
    }
    std::string ph = "{";
    for (auto& kv : parse_timers(cap.str())) { char b[128]; snprintf(b, sizeof(b), "\"%s\": %.4f, ", kv.first.c_str(), kv.second); ph += b; }
    { char b[192]; snprintf(b, sizeof(b), "\"wrapper_load_s\": %.4f, \"wrapper_merge_s\": %.4f, \"wrapper_save_export_s\": %.4f}", load_s, wall, save_s); ph += b; }
    printf("{\"mode\": \"merge\", \"phases\": %s, \"method\": \"%s\", \"M\": %zu, \"global_ef\": %d, \"local_ef\": %d, \"self_ef\": %d, "
           "\"et\": %d, \"ratio\": %.4f, \"order\": \"%s\", \"direction\": \"%s\", \"pair\": [%u, %u], \"threads\": %d, "
           "\"merge_wall_s\": %.4f, \"merge_cpu_s\": %.4f, \"merge_dcs\": %llu, \"merge_dcs_theirs\": %lld, \"peak_rss_mb\": %.1f, "
           "\"n\": %zu, \"n_a\": %zu, \"n_b\": %zu, \"g1\": \"%s\", \"n_g1\": %zu, \"n_g2\": %zu, \"n_pivots\": %lld, \"n_followers\": %lld, "
           "\"n_fallback_searches\": 0, \"edges_l0\": %lld, \"maxlevel\": %d, \"entry\": %lld, \"id_check\": \"ok\"}\n",
           ph.c_str(), method.c_str(), M, gef, lef, sef, et, ratio, order.c_str(), direction.c_str(), pr.first, pr.second,
           omp_get_max_threads(), wall, cpu, dcs, theirs, rss, n, (size_t)A->cur_element_count, (size_t)B->cur_element_count,
           direction == "leaf_first" ? "leaf" : "acc", (size_t)G1->cur_element_count, (size_t)G2->cur_element_count,
           n_pivots, n_followers, (long long)indptr[N], G->maxlevel_, (long long)entry);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "build") return build(argc, argv);
    if (argc >= 2 && std::string(argv[1]) == "merge") return merge(argc, argv);
    fprintf(stderr, "usage: %s build ... | merge ...   (see the header of rnsm_merge.cpp)\n", argv[0]);
    return 1;
}
