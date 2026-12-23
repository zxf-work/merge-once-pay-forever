// fgim_bench: run FGIM (Mingle-2012/pg-fast-merging, SIGMOD 2026) on two fvecs halves with the
// authors' own classes, report merge time and recall@10 with their search, and export the merged
// graph for the mergebench harness.
//   modes:  mgraph  = MGraph (FGIM + hierarchical reconstruction; what tests/test_merge_from_raw.cpp runs)
//           fgim    = FGIM flat merged graph (what tests/test_merge_two_pg_indexes.cpp produces; searched from random entries)
//           rebuild = hnsw::HNSW over the full base (their own HNSW implementation, not hnswlib)
//           insert  = hnsw::HNSW built on half A, then HNSW::add(half B)   (incremental-construction baseline)
//   exports: <out>.l0csr  (same layout as hm_export: int64 n, int64 indptr[n+1], int32 indices, int64 entry, int32 levels[n])
//            <out>.hnswlib (stock hnswlib 0.8.0 saveIndex layout built from the HGraph, so mergebench.HnswIndex.load
//                           can run the same greedy-descent + layer-0 beam search; mgraph/rebuild/insert only)
// Build: g++ -std=c++17 -Ofast -march=native -msse4.2 -mavx2 -mfma -fopenmp -DNDEBUG -I<repo>/src/include -I<repo>/src \
//        fgim_bench.cpp <build>/src/libfgim.a -o fgim_bench
// Usage: fgim_bench <mode> <full_base.fvecs> <query.fvecs> <gt.ivecs> <A.fvecs> <B.fvecs> <M> <efc> <build_threads> <merge_threads> <out_prefix> [Ls|none] [labelmap.i64]
//   Ls = comma list of search L for their own recall@10 (default 10,50,100,200); "none" skips it.
//   labelmap = int64[n] file mapping their node id (row of full_base) -> global id used in the exports.
//   Prints one JSON line {"mode","merge_wall_s","merge_cpu_s","peak_rss_mb",...} after the merge.
#include "annslib.h"
#include <omp.h>
#include <sys/resource.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
using namespace graph;

static double cpu_s() { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_utime.tv_sec + r.ru_utime.tv_usec * 1e-6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec * 1e-6; }
static double rss_mb() { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / 1024.0; }
static std::vector<int64_t> g_map;   // optional label map (their id -> global id)
static inline int64_t gid(int64_t u) { return g_map.empty() ? u : g_map.at(u); }

template <class T> static void pod(std::ofstream& o, const T& v) { o.write((const char*)&v, sizeof(T)); }

// level of node u = highest layer in which it has a neighbour list (plus the entry point's top level)
static std::vector<int> node_levels(const HGraph& hg, int entry) {
    const size_t n = hg[0].size();
    std::vector<int> lv(n, 0);
    for (size_t l = 1; l < hg.size(); ++l)
        for (size_t u = 0; u < n; ++u)
            if (!hg[l][u].candidates_.empty()) lv[u] = (int)l;
    int top = 0; for (size_t u = 0; u < n; ++u) top = std::max(top, lv[u]);
    if (entry >= 0) lv[entry] = std::max(lv[entry], top);
    return lv;
}

static void write_l0csr(const Graph& g0, const std::vector<int>& lv, int64_t entry, const std::string& path) {
    const int64_t n = (int64_t)g0.size();   // rows keyed by global id (identity without a label map)
    std::vector<int64_t> indptr(n + 1, 0);
    std::vector<int32_t> deg(n, 0), lv32(n, -1);
    for (int64_t u = 0; u < n; ++u) { deg[gid(u)] = (int32_t)g0[u].candidates_.size(); lv32[gid(u)] = lv[u]; }
    for (int64_t u = 0; u < n; ++u) indptr[u + 1] = indptr[u] + deg[u];
    std::vector<int32_t> ind(indptr[n]);
    for (int64_t u = 0; u < n; ++u) { int64_t o = indptr[gid(u)]; for (auto& c : g0[u].candidates_) ind[o++] = (int32_t)gid(c.id); }
    const int64_t gentry = entry < 0 ? -1 : gid(entry);
    std::ofstream o(path, std::ios::binary);
    o.write((const char*)&n, 8); o.write((const char*)indptr.data(), 8 * (n + 1));
    o.write((const char*)ind.data(), 4 * indptr[n]); o.write((const char*)&gentry, 8);
    o.write((const char*)lv32.data(), 4 * n);
    printf("l0csr: n=%ld nnz=%ld mean_deg=%.2f entry=%ld\n", (long)n, (long)indptr[n], (double)indptr[n] / n, (long)gentry);
}

static void write_hnswlib(const HGraph& hg, const std::vector<int>& lv, unsigned entry, Dataset& ds, size_t M, size_t efc, const std::string& path) {
    const size_t n = hg[0].size(), dim = ds.getBase().dim();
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
        std::memcpy(row.data() + off_data, ds.getBase()[u], data_size);
        size_t lab = (size_t)gid(u); std::memcpy(row.data() + label_off, &lab, 8);   // labels = global ids; link ids stay internal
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
    printf("hnswlib export: n=%zu maxlevel=%d entry=%u maxM=%zu maxM0=%zu\n", n, maxlevel, entry, maxM, maxM0);
}

int main(int argc, char** argv) {
    if (argc < 12) { fprintf(stderr, "usage: see header\n"); return 1; }
    std::string mode = argv[1], base = argv[2], query = argv[3], gt = argv[4], A = argv[5], B = argv[6];
    int M = std::stoi(argv[7]), efc = std::stoi(argv[8]), tb = std::stoi(argv[9]), tm = std::stoi(argv[10]);
    std::string out = argv[11];
    std::vector<int> Ls = {10, 50, 100, 200};
    if (argc > 12) { Ls.clear(); std::string s = argv[12]; if (s != "none") { size_t p = 0; while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); Ls.push_back(std::stoi(s.substr(p, q - p))); p = q + 1; } } }
    if (argc > 13) { std::ifstream f(argv[13], std::ios::binary); f.seekg(0, std::ios::end); size_t sz = f.tellg(); f.seekg(0); g_map.resize(sz / 8); f.read((char*)g_map.data(), sz); fprintf(stderr, "labelmap: %zu entries\n", g_map.size()); }
    double c_merge = 0, w_merge = 0;
    auto summary = [&](const char* what) {
        printf("{\"mode\": \"%s\", \"merge_wall_s\": %.4f, \"merge_cpu_s\": %.4f, \"peak_rss_mb\": %.1f, \"merge_threads\": %d, \"build_threads\": %d, \"M\": %d, \"efc\": %d}\n",
               what, w_merge, c_merge, rss_mb(), tm, tb, M, efc);
        fflush(stdout);
    };
    Log::setVerbose(true);
    auto full = Dataset::getInstance(base, query, gt, DISTANCE::L2);
    printf("full n=%zu dim=%zu nq=%zu\n", (size_t)full->getOracle()->size(), (size_t)full->getBase().dim(), (size_t)full->getQuery().size());
    Timer t;
    IndexPtr result;
    if (mode == "mgraph" || mode == "fgim") {
        auto dA = Dataset::getInstance(A, DISTANCE::L2), dB = Dataset::getInstance(B, DISTANCE::L2);
        omp_set_num_threads(tb);
        auto hA = std::make_shared<hnsw::HNSW>(dA, M, efc), hB = std::make_shared<hnsw::HNSW>(dB, M, efc);
        t.start(); hA->build(); t.end(); printf("build A: %.3f s (threads=%d)\n", t.elapsed(), tb);
        t.start(); hB->build(); t.end(); printf("build B: %.3f s (threads=%d)\n", t.elapsed(), tb);
        std::vector<IndexPtr> idx = {hA, hB};
        omp_set_num_threads(tm);
        if (mode == "mgraph") {
            auto mg = std::make_shared<MGraph>(full, M, efc);
            double c0 = cpu_s(); t.start(); mg->Combine(idx); t.end(); c_merge = cpu_s() - c0; w_merge = t.elapsed();
            printf("MERGE mgraph: %.3f s (threads=%d)\n", t.elapsed(), tm); summary("mgraph");
            auto& hg = mg->extractHGraph(); auto lv = node_levels(hg, (int)mg->enter_point_);
            write_l0csr(hg[0], lv, mg->enter_point_, out + ".l0csr"); write_hnswlib(hg, lv, mg->enter_point_, *full, M, efc, out + ".hnswlib");
            result = mg;
        } else {
            auto fg = std::make_shared<FGIM>(full, M);
            double c0 = cpu_s(); t.start(); fg->Combine(idx); t.end(); c_merge = cpu_s() - c0; w_merge = t.elapsed();
            printf("MERGE fgim-flat: %.3f s (threads=%d)\n", t.elapsed(), tm); summary("fgim");
            auto& g = fg->extractGraph(); std::vector<int> lv(g.size(), 0);
            write_l0csr(g, lv, -1, out + ".l0csr");
            result = fg;
        }
    } else if (mode == "rebuild") {
        omp_set_num_threads(tm);
        auto h = std::make_shared<hnsw::HNSW>(full, M, efc);
        double c0 = cpu_s(); t.start(); h->build(); t.end(); c_merge = cpu_s() - c0; w_merge = t.elapsed();
        printf("REBUILD hnsw(fgim impl): %.3f s (threads=%d)\n", t.elapsed(), tm); summary("rebuild");
        auto& hg = h->extractHGraph(); auto lv = node_levels(hg, (int)h->enter_point_);
        write_l0csr(hg[0], lv, h->enter_point_, out + ".l0csr"); write_hnswlib(hg, lv, h->enter_point_, *full, M, efc, out + ".hnswlib");
        result = h;
    } else if (mode == "insert") {
        auto dA = Dataset::getInstance(A, query, gt, DISTANCE::L2), dB = Dataset::getInstance(B, DISTANCE::L2);
        omp_set_num_threads(tb);
        auto h = std::make_shared<hnsw::HNSW>(dA, M, efc);
        t.start(); h->build(); t.end(); printf("build A: %.3f s (threads=%d)\n", t.elapsed(), tb);
        omp_set_num_threads(tm);
        double c0 = cpu_s(); t.start(); h->add(dB); t.end(); c_merge = cpu_s() - c0; w_merge = t.elapsed();
        printf("INSERT hnsw(fgim impl)::add: %.3f s (threads=%d)\n", t.elapsed(), tm); summary("insert");
        auto& hg = h->extractHGraph(); auto lv = node_levels(hg, (int)h->enter_point_);
        write_l0csr(hg[0], lv, h->enter_point_, out + ".l0csr"); write_hnswlib(hg, lv, h->enter_point_, *dA, M, efc, out + ".hnswlib");
        full = dA; result = h;
    } else { fprintf(stderr, "unknown mode\n"); return 1; }
    Log::setVerbose(false);
    printf("search (their search path, single thread), recall@10:\n");
    for (int L : Ls) recall(result, full, L, 10, 3);
    return 0;
}
