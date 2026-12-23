// fgim_chain: FGIM (Mingle-2012/pg-fast-merging @ ac60860, MGraph = FGIM + hierarchical reconstruction) as a
// repeated-compaction operator (sequential schedule): acc_0 = HNSW(leaf 0); round r: acc_r = MGraph.Combine({acc_{r-1}, HNSW(leaf r)}).
// Everything is the authors' code: leaves are their hnsw::HNSW(dataset, M, efc).build(); the merge is MGraph(M, efc).Combine
// (datasets aggregated by their Dataset::aggregate, i.e. rows = acc rows then leaf rows = the X_perm prefix); the merged
// hierarchical graph is handed to the next round through their own wrapping constructor
// hnsw::HNSW(dataset, HGraph&, partial=false, M, efc). That constructor scans the moved-from graph for the entry point and
// therefore always leaves enter_point_ = 0, so the (public) enter_point_ is set to MGraph::enter_point_ (the entry the
// merged graph is searched from); nothing else is changed.
//   modes:
//     chain   <M> <efc> <build_threads> <merge_threads> <out_dir> <labelmap.i64> <leaf0.fvecs> ... <leafR.fvecs>
//             -> per round r=1..R: <out_dir>/fgim_r<r>.{l0csr,hnswlib} and one JSON line {"round": r, ...} on stdout
//     rebuild <M> <efc> <threads> <out_prefix> <labelmap.i64> <leaf0.fvecs> ... <leafk.fvecs>
//             -> their hnsw::HNSW over the aggregated leaves 0..k (the matched fresh reference), <out_prefix>.{l0csr,hnswlib}
//   labelmap = int64[N] (row of the concatenated leaves = X_perm row -> global id); exports are keyed by global id
//   (.l0csr: int64 N, int64 indptr[N+1], int32 indices, int64 entry, int32 levels[N] with -1 for absent ids;
//    .hnswlib: stock hnswlib 0.8.0 saveIndex layout, labels = global ids, internal link ids).
// Phases: MGraph::Combine's phases (CrossQuery, Refinement, ReconstructHGraph) are private members, so
// they cannot be called or timed from outside; the wrapper captures the authors' own logger timers (written to
// std::cout) during Combine by swapping std::cout's buffer, echoes them to stderr, and reports them as "phases"
// (seconds, wall): cross_query_s, iterative_update_s (NN-descent refinement), pruning_s, reverse_edge_s, reconstruct_s
// (kNNG -> hierarchical PG), merging_s (their total), plus wrapper_combine_s and wrapper_export_s.
// Build: g++ -std=c++17 -Ofast -march=native -msse4.2 -mavx2 -mfma -fopenmp -DNDEBUG -DHAVE_CXX0X -I<repo>/src/include -I<repo>/src \
//        fgim_chain.cpp <build>/src/libfgim.a -o fgim_chain
#include "annslib.h"
#include <omp.h>
#include <sys/resource.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
using namespace graph;

static double cpu_s() { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_utime.tv_sec + r.ru_utime.tv_usec * 1e-6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec * 1e-6; }
static double peak_mb() { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / 1024.0; }
static double cur_mb() {
    std::ifstream f("/proc/self/status"); std::string k;
    while (f >> k) { if (k == "VmRSS:") { double v; f >> v; return v / 1024.0; } std::getline(f, k); }
    return -1;
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<int64_t> g_map;
static inline int64_t gid(int64_t u) { return g_map.empty() ? u : g_map.at(u); }
template <class T> static void pod(std::ofstream& o, const T& v) { o.write((const char*)&v, sizeof(T)); }

static std::vector<int> node_levels(const HGraph& hg, int entry) {   // as fgim_bench.cpp
    const size_t n = hg[0].size();
    std::vector<int> lv(n, 0);
    for (size_t l = 1; l < hg.size(); ++l)
        for (size_t u = 0; u < n; ++u)
            if (!hg[l][u].candidates_.empty()) lv[u] = (int)l;
    int top = 0; for (size_t u = 0; u < n; ++u) top = std::max(top, lv[u]);
    if (entry >= 0) lv[entry] = std::max(lv[entry], top);
    return lv;
}

// layer-0 CSR keyed by global id over N = |labelmap| ids (absent ids: degree 0, level -1)
static void write_l0csr(const Graph& g0, const std::vector<int>& lv, int64_t entry, const std::string& path) {
    const int64_t n = (int64_t)g0.size(), N = g_map.empty() ? n : (int64_t)g_map.size();
    std::vector<int64_t> indptr(N + 1, 0);
    std::vector<int32_t> deg(N, 0), lv32(N, -1);
    for (int64_t u = 0; u < n; ++u) { deg[gid(u)] = (int32_t)g0[u].candidates_.size(); lv32[gid(u)] = lv[u]; }
    for (int64_t u = 0; u < N; ++u) indptr[u + 1] = indptr[u] + deg[u];
    std::vector<int32_t> ind(indptr[N]);
    for (int64_t u = 0; u < n; ++u) { int64_t o = indptr[gid(u)]; for (auto& c : g0[u].candidates_) ind[o++] = (int32_t)gid(c.id); }
    const int64_t gentry = entry < 0 ? -1 : gid(entry);
    std::ofstream o(path, std::ios::binary);
    o.write((const char*)&N, 8); o.write((const char*)indptr.data(), 8 * (N + 1));
    o.write((const char*)ind.data(), 4 * indptr[N]); o.write((const char*)&gentry, 8);
    o.write((const char*)lv32.data(), 4 * N);
    fprintf(stderr, "l0csr: n=%ld N=%ld nnz=%ld mean_deg=%.2f entry=%ld\n", (long)n, (long)N, (long)indptr[N], (double)indptr[N] / n, (long)gentry);
}

static void write_hnswlib(const HGraph& hg, const std::vector<int>& lv, unsigned entry, const Matrix<float>& base, size_t M, size_t efc, const std::string& path) {
    const size_t n = hg[0].size(), dim = base.dim();   // as fgim_bench.cpp
    size_t maxM0 = 2 * M, maxM = M; int maxlevel = 0;
    for (size_t u = 0; u < n; ++u) { maxM0 = std::max(maxM0, hg[0][u].candidates_.size()); maxlevel = std::max(maxlevel, lv[u]); }
    for (size_t l = 1; l < hg.size(); ++l) for (size_t u = 0; u < n; ++u) maxM = std::max(maxM, hg[l][u].candidates_.size());
    const size_t links0 = maxM0 * 4 + 4, data_size = dim * 4, sdpe = links0 + data_size + 8, label_off = links0 + data_size, off_data = links0;
    const size_t slpe = maxM * 4 + 4; const double mult = 1.0 / log(1.0 * M);
    std::ofstream o(path, std::ios::binary);
    pod(o, (size_t)0); pod(o, n); pod(o, n); pod(o, sdpe); pod(o, label_off); pod(o, off_data); pod(o, maxlevel); pod(o, entry);
    pod(o, maxM); pod(o, maxM0); pod(o, M); pod(o, mult); pod(o, efc);
    std::vector<char> row(sdpe);
    for (size_t u = 0; u < n; ++u) {
        std::memset(row.data(), 0, sdpe);
        const auto& c = hg[0][u].candidates_; unsigned cnt = (unsigned)c.size(); std::memcpy(row.data(), &cnt, 4);
        for (size_t j = 0; j < c.size(); ++j) { unsigned id = (unsigned)c[j].id; std::memcpy(row.data() + 4 + 4 * j, &id, 4); }
        std::memcpy(row.data() + off_data, base[u], data_size);
        size_t lab = (size_t)gid(u); std::memcpy(row.data() + label_off, &lab, 8);
        o.write(row.data(), sdpe);
    }
    std::vector<char> ll;
    for (size_t u = 0; u < n; ++u) {
        unsigned size = lv[u] > 0 ? (unsigned)(slpe * lv[u]) : 0; pod(o, size);
        if (!size) continue;
        ll.assign(size, 0);
        for (int l = 1; l <= lv[u]; ++l) {
            const auto& c = hg[l][u].candidates_; unsigned cnt = (unsigned)c.size(); char* p = ll.data() + slpe * (l - 1);
            std::memcpy(p, &cnt, 4); for (size_t j = 0; j < c.size(); ++j) { unsigned id = (unsigned)c[j].id; std::memcpy(p + 4 + 4 * j, &id, 4); }
        }
        o.write(ll.data(), size);
    }
    fprintf(stderr, "hnswlib export: n=%zu maxlevel=%d entry=%u maxM=%zu maxM0=%zu\n", n, maxlevel, entry, maxM, maxM0);
}

// their logger lines "[Thread t] <label> time: <x>s" -> {key: seconds} (summed over repeats)
static std::map<std::string, double> parse_timers(const std::string& txt) {
    static const std::pair<const char*, const char*> keys[] = {
        {"Cross query time:", "cross_query_s"}, {"Iterative update time:", "iterative_update_s"},
        {"Pruning time:", "pruning_s"}, {"Adding reverse edge time:", "reverse_edge_s"},
        {"Reconstruct time:", "reconstruct_s"}, {"Merging time:", "merging_s"}};
    std::map<std::string, double> out;
    std::istringstream is(txt); std::string line;
    while (std::getline(is, line))
        for (auto& k : keys) {
            size_t p = line.find(k.first);
            if (p != std::string::npos) out[k.second] += std::atof(line.c_str() + p + std::strlen(k.first));
        }
    return out;
}
static std::string phases_json(const std::map<std::string, double>& m, double combine_s, double export_s) {
    std::string ph = "{";
    for (auto& kv : m) { char b[128]; snprintf(b, sizeof(b), "\"%s\": %.4f, ", kv.first.c_str(), kv.second); ph += b; }
    char b[160]; snprintf(b, sizeof(b), "\"wrapper_combine_s\": %.4f, \"wrapper_export_s\": %.4f}", combine_s, export_s);
    return ph + b;
}

static size_t edges0(const HGraph& hg) { size_t e = 0; for (auto& nb : hg[0]) e += nb.candidates_.size(); return e; }

static void export_h(HGraph& hg, unsigned entry, DatasetPtr& ds, int M, int efc, const std::string& prefix) {
    auto lv = node_levels(hg, (int)entry);
    write_l0csr(hg[0], lv, entry, prefix + ".l0csr");
    write_hnswlib(hg, lv, entry, ds->getBase(), M, efc, prefix + ".hnswlib");
}

static std::shared_ptr<hnsw::HNSW> build_leaf(const std::string& path, int M, int efc, int threads, double& wall, double& cpu) {
    auto d = Dataset::getInstance(path, DISTANCE::L2);
    omp_set_num_threads(threads);
    auto h = std::make_shared<hnsw::HNSW>(d, M, efc);
    double c0 = cpu_s(), t0 = now(); h->build(); wall = now() - t0; cpu = cpu_s() - c0;
    return h;
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: see header\n"); return 1; }
    std::string mode = argv[1];
    Log::setVerbose(true);
    if (mode == "chain") {
        if (argc < 10) { fprintf(stderr, "chain: need M efc build_threads merge_threads out_dir labelmap leaf0 leaf1 ...\n"); return 1; }
        int M = std::stoi(argv[2]), efc = std::stoi(argv[3]), tb = std::stoi(argv[4]), tm = std::stoi(argv[5]);
        std::string out = argv[6];
        { std::ifstream f(argv[7], std::ios::binary); f.seekg(0, std::ios::end); size_t sz = f.tellg(); f.seekg(0); g_map.resize(sz / 8); f.read((char*)g_map.data(), sz); }
        std::vector<std::string> leaves(argv + 8, argv + argc);
        const int R = (int)leaves.size() - 1;
        double bw, bc;
        auto acc = build_leaf(leaves[0], M, efc, tb, bw, bc);
        printf("{\"leaf\": 0, \"build_wall_s\": %.4f, \"build_cpu_s\": %.4f, \"n\": %zu}\n", bw, bc, (size_t)acc->extractDataset()->getOracle()->size());
        fflush(stdout);
        double cum_w = 0, cum_c = 0;
        for (int r = 1; r <= R; ++r) {
            auto leaf = build_leaf(leaves[r], M, efc, tb, bw, bc);
            const size_t na = acc->extractDataset()->getOracle()->size(), nb = leaf->extractDataset()->getOracle()->size();
            printf("{\"leaf\": %d, \"build_wall_s\": %.4f, \"build_cpu_s\": %.4f, \"n\": %zu}\n", r, bw, bc, nb);
            fflush(stdout);
            std::vector<IndexPtr> idx = {acc, leaf};
            omp_set_num_threads(tm);
            auto mg = std::make_shared<MGraph>(M, efc);   // no dataset: Combine aggregates acc rows then leaf rows
            const double rss_before = cur_mb();
            std::ostringstream cap;
            std::cout.flush();
            std::streambuf* old_buf = std::cout.rdbuf(cap.rdbuf());   // their logger writes to std::cout
            double c0 = cpu_s(), t0 = now();
            mg->Combine(idx);
            const double w = now() - t0, c = cpu_s() - c0;
            std::cout.rdbuf(old_buf);
            fputs(cap.str().c_str(), stderr);
            const std::map<std::string, double> their = parse_timers(cap.str());
            const double pk = peak_mb(), cur = cur_mb();
            cum_w += w; cum_c += c;
            idx.clear(); acc.reset(); leaf.reset();      // inputs released
            auto ds = mg->extractDataset();
            auto& hg = mg->extractHGraph();
            const unsigned ep = mg->enter_point_;
            const size_t n = hg[0].size(), e0 = edges0(hg);
            char pre[4096]; snprintf(pre, sizeof(pre), "%s/fgim_r%d", out.c_str(), r);
            double x0 = now(); export_h(hg, ep, ds, M, efc, pre); const double xw = now() - x0;
            printf("{\"phases\": %s, \"phases_source\": \"their logger timers (captured) + wrapper timers; CrossQuery/Refinement/ReconstructHGraph are private\", ",
                   phases_json(their, w, xw).c_str());
            printf("\"round\": %d, \"n_a\": %zu, \"n_b\": %zu, \"n\": %zu, \"merge_wall_s\": %.4f, \"merge_cpu_s\": %.4f, \"cum_merge_wall_s\": %.4f, "
                   "\"cum_merge_cpu_s\": %.4f, \"peak_rss_mb\": %.1f, \"rss_after_merge_mb\": %.1f, \"rss_before_merge_mb\": %.1f, \"edges_l0\": %zu, "
                   "\"levels\": %zu, \"entry\": %u, \"entry_global\": %lld, \"merge_threads\": %d, \"build_threads\": %d, \"M\": %d, \"efc\": %d, "
                   "\"export_wall_s\": %.2f, \"prefix\": \"%s\"}\n",
                   r, na, nb, n, w, c, cum_w, cum_c, pk, cur, rss_before, e0, hg.size(), ep, (long long)gid(ep), tm, tb, M, efc, xw, pre);
            fflush(stdout);
            if (r < R) {   // the merged hierarchical graph becomes the next round's input HNSW (their wrapping constructor)
                auto h = std::make_shared<hnsw::HNSW>(ds, hg, false, M, efc);
                h->enter_point_ = ep;
                mg.reset();
                acc = h;
            }
        }
        return 0;
    } else if (mode == "rebuild") {
        if (argc < 8) { fprintf(stderr, "rebuild: need M efc threads out_prefix labelmap leaf0 ...\n"); return 1; }
        int M = std::stoi(argv[2]), efc = std::stoi(argv[3]), t = std::stoi(argv[4]);
        std::string out = argv[5];
        { std::ifstream f(argv[6], std::ios::binary); f.seekg(0, std::ios::end); size_t sz = f.tellg(); f.seekg(0); g_map.resize(sz / 8); f.read((char*)g_map.data(), sz); }
        std::vector<DatasetPtr> dss;
        for (int i = 7; i < argc; ++i) dss.push_back(Dataset::getInstance(argv[i], DISTANCE::L2));
        DatasetPtr ds = dss.size() == 1 ? dss[0] : Dataset::aggregate(dss);
        dss.clear();
        omp_set_num_threads(t);
        auto h = std::make_shared<hnsw::HNSW>(ds, M, efc);
        double c0 = cpu_s(), t0 = now(); h->build(); const double w = now() - t0, c = cpu_s() - c0;
        auto& hg = h->extractHGraph();
        const unsigned ep = h->enter_point_;
        export_h(hg, ep, ds, M, efc, out);
        printf("{\"mode\": \"rebuild\", \"n\": %zu, \"build_wall_s\": %.4f, \"build_cpu_s\": %.4f, \"peak_rss_mb\": %.1f, \"edges_l0\": %zu, \"levels\": %zu, "
               "\"entry\": %u, \"threads\": %d, \"M\": %d, \"efc\": %d}\n", hg[0].size(), w, c, peak_mb(), edges0(hg), hg.size(), ep, t, M, efc);
        return 0;
    }
    fprintf(stderr, "unknown mode %s\n", mode.c_str());
    return 1;
}
