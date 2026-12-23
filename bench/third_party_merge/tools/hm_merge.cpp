// hm_merge: merge two HNSW-Merger (Kimchuls/HNSWMerger) index files with one of the methods shipped in
// their tree, measure the merge alone (wall, process CPU via getrusage, distance calls via their static
// counter, peak RSS), and export the result for the mergebench harness:
//   <out>.hnswlib  stock hnswlib 0.8.0 saveIndex layout (edge-distance arrays dropped, vectors kept),
//                  labels rewritten through --labelmap (int64[n_labels]: their label -> global id) if given
//   <out>.l0csr    int64 n, int64 indptr[n+1], int32 indices, int64 entry, int32 levels[n]  (global ids)
// Methods: two_merge (HNSWMerger, --lambda, --alpha), es (their Lucene/Elasticsearch port), ngm, igtm, cgtm
// (their Ponomarenko ports). Threads: OMP_NUM_THREADS (only two_merge is parallel). One JSON line on stdout.
// Phases: HNSWMerger / HNSWMerger_ES are single monolithic functions in their headers, so no phase can
// be timed from outside them. The wrapper times what is separable (load, merge call, save, export) and captures the
// authors' own printf timers from the merge call's stdout (redirected to a temp file, echoed to stderr):
//   two_merge: "time for new layer" (allocation / level assignment), "mergeIndex1BasedOnIndex2Connection sum0"
//              (forward search: index-1 nodes searched in index 2 + prune, wall, summed over shared levels), "sum1"
//              (lazy backward connect of index-2 nodes), "sum2" (both loops); copied levels are the remainder;
//   es:        "time for new layer", "time for computeJoinSet", "time for addPoint in join set",
//              "time for addPoint in non-join set".
// They appear as "phases": {...} in the JSON line (seconds, wall).
// Build: g++ -O3 -fopenmp [-march=native] -I <repo>/HNSW-Merger hm_merge.cpp -o hm_merge
// Usage: hm_merge <method> <indexA> <indexB> <dim> <out_prefix> [--lambda 4] [--alpha 1.05] [--labelmap f] [--save_theirs f]
#include "extension.h"
#include "baseline.h"
#include "baseline2.h"
#include <sys/resource.h>
#include <unistd.h>
#include <cstdlib>
#include <iostream>
#include <map>
#include <sstream>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
float global_counter = 0.0f;

static double cpu_s() { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_utime.tv_sec + r.ru_utime.tv_usec * 1e-6 + r.ru_stime.tv_sec + r.ru_stime.tv_usec * 1e-6; }
static double rss_mb() { struct rusage r; getrusage(RUSAGE_SELF, &r); return r.ru_maxrss / 1024.0; }

// stdout capture around a call (their timers are printf'ed): fd 1 -> unlinked temp file, then back
struct StdoutCapture {
    int saved = -1, fd = -1;
    void begin() {
        std::cout.flush(); fflush(stdout);
        char tmpl[] = "/tmp/hm_merge_capXXXXXX";
        fd = mkstemp(tmpl);
        if (fd < 0) return;
        unlink(tmpl);
        saved = dup(1);
        dup2(fd, 1);
    }
    std::string end() {
        std::cout.flush(); fflush(stdout);
        if (fd < 0) return "";
        dup2(saved, 1); close(saved);
        std::string txt; char buf[65536]; ssize_t r;
        lseek(fd, 0, SEEK_SET);
        while ((r = read(fd, buf, sizeof(buf))) > 0) txt.append(buf, (size_t)r);
        close(fd);
        fputs(txt.c_str(), stderr);   // keep their output in the log
        return txt;
    }
};
// "<label>: <seconds>" lines of their timers -> {key: seconds} (repeated labels are summed)
static std::map<std::string, double> parse_timers(const std::string& txt) {
    static const std::pair<const char*, const char*> keys[] = {
        {"time for new layer:", "new_layer_s"},
        {"mergeIndex1BasedOnIndex2Connection sum0:", "forward_search_s"},
        {"mergeIndex1BasedOnIndex2Connection sum1:", "backward_connect_s"},
        {"mergeIndex1BasedOnIndex2Connection sum2:", "shared_levels_s"},
        {"time for computeJoinSet:", "join_set_s"},
        {"time for addPoint in join set:", "insert_join_set_s"},
        {"time for addPoint in non-join set:", "insert_non_join_s"}};
    std::map<std::string, double> out;
    std::istringstream is(txt); std::string line;
    while (std::getline(is, line))
        for (auto& k : keys) {
            size_t p = line.find(k.first);
            if (p != std::string::npos) out[k.second] += std::atof(line.c_str() + p + std::strlen(k.first));
        }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s <method> <indexA> <indexB> <dim> <out_prefix> [--lambda 4] [--alpha 1.05] [--labelmap f] [--save_theirs f]\n", argv[0]); return 1; }
    std::string method = argv[1], pa = argv[2], pb = argv[3], out = argv[5];
    const int dim = std::stoi(argv[4]);
    int lambda = 4; float alpha = 1.05f; std::string labelmap, save_theirs;
    for (int i = 6; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        if (k == "--lambda") lambda = std::stoi(argv[i + 1]);
        else if (k == "--alpha") alpha = std::stof(argv[i + 1]);
        else if (k == "--labelmap") labelmap = argv[i + 1];
        else if (k == "--save_theirs") save_theirs = argv[i + 1];
        else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
    }
    hnswlib::L2Space space(dim);
    const double tl0 = elapsed();
    auto* A = new hnswlib::HierarchicalNSW<float>(&space, 16, 16, 100);
    auto* B = new hnswlib::HierarchicalNSW<float>(&space, 16, 16, 100);
    A->loadIndex(pa, &space);
    B->loadIndex(pb, &space);
    fprintf(stderr, "loaded A n=%zu maxlevel=%d, B n=%zu maxlevel=%d, M=%zu efc=%zu threads=%d\n", (size_t)A->cur_element_count, A->maxlevel_,
            (size_t)B->cur_element_count, B->maxlevel_, A->M_, A->ef_construction_, omp_get_max_threads());
    const double load_s = elapsed() - tl0;
    hnswlib::HierarchicalNSW<float>::reset_dist_call_counter();
    StdoutCapture cap;
    cap.begin();
    const double c0 = cpu_s(), t0 = elapsed();
    hnswlib::HierarchicalNSW<float>* G = nullptr;
    if (method == "two_merge") G = hnswlib::HNSWMerger<float>(A, B, &space, lambda, alpha);
    else if (method == "es") G = hnswlib::HNSWMerger_ES<float>(A, B, &space);
    else if (method == "ngm") G = hnswlib::HNSWMerger_Naive<float>(A, B, &space);
    else if (method == "igtm") G = hnswlib::HNSWMerger_IGTM<float>(A, B, &space);
    else if (method == "cgtm") G = hnswlib::HNSWMerger_CGTM<float>(A, B, &space);
    else { fprintf(stderr, "unknown method %s\n", method.c_str()); return 1; }
    const double wall = elapsed() - t0, cpu = cpu_s() - c0;
    const std::map<std::string, double> their = parse_timers(cap.end());
    const unsigned long long dcs = hnswlib::HierarchicalNSW<float>::get_dist_call_counter();
    const double rss = rss_mb();
    const double ts0 = elapsed();
    if (!save_theirs.empty()) G->saveIndex(save_theirs);
    const double save_s = elapsed() - ts0, tx0 = elapsed();

    const size_t n = G->cur_element_count;
    std::vector<int64_t> map;
    if (!labelmap.empty()) {
        std::ifstream f(labelmap, std::ios::binary); f.seekg(0, std::ios::end); size_t sz = f.tellg(); f.seekg(0);
        map.resize(sz / 8); f.read((char*)map.data(), sz);
    }
    auto glabel = [&](size_t i) -> int64_t { int64_t l = (int64_t)G->getExternalLabel(i); return map.empty() ? l : map.at(l); };
    // stock hnswlib file (labels rewritten)
    {
        std::ofstream o(out + ".hnswlib", std::ios::binary);
        hnswlib::writeBinaryPOD(o, G->offsetLevel0_); hnswlib::writeBinaryPOD(o, G->max_elements_); hnswlib::writeBinaryPOD(o, G->cur_element_count);
        hnswlib::writeBinaryPOD(o, G->size_data_per_element_); hnswlib::writeBinaryPOD(o, G->label_offset_); hnswlib::writeBinaryPOD(o, G->offsetData_);
        hnswlib::writeBinaryPOD(o, G->maxlevel_); hnswlib::writeBinaryPOD(o, G->enterpoint_node_); hnswlib::writeBinaryPOD(o, G->maxM_);
        hnswlib::writeBinaryPOD(o, G->maxM0_); hnswlib::writeBinaryPOD(o, G->M_); hnswlib::writeBinaryPOD(o, G->mult_); hnswlib::writeBinaryPOD(o, G->ef_construction_);
        std::vector<char> row(G->size_data_per_element_);
        for (size_t i = 0; i < n; i++) {
            std::memcpy(row.data(), G->data_level0_memory_ + i * G->size_data_per_element_, G->size_data_per_element_);
            hnswlib::labeltype lab = (hnswlib::labeltype)glabel(i);
            std::memcpy(row.data() + G->label_offset_, &lab, sizeof(lab));
            o.write(row.data(), row.size());
        }
        for (size_t i = 0; i < n; i++) {
            unsigned int s = G->element_levels_[i] > 0 ? G->size_links_per_element_ * G->element_levels_[i] : 0;
            hnswlib::writeBinaryPOD(o, s);
            if (s) o.write(G->linkLists_[i], s);
        }
    }
    // layer-0 CSR by global id
    int64_t N = 0;
    for (size_t i = 0; i < n; i++) N = std::max(N, glabel(i) + 1);
    std::vector<int64_t> indptr(N + 1, 0); std::vector<int32_t> deg(N, 0), levels(N, -1);
    for (size_t i = 0; i < n; i++) { int64_t g = glabel(i); deg[g] = (int32_t)G->getListCount(G->get_linklist0((hnswlib::tableint)i)); levels[g] = G->element_levels_[i]; }
    for (int64_t u = 0; u < N; u++) indptr[u + 1] = indptr[u] + deg[u];
    std::vector<int32_t> ind(indptr[N]);
    for (size_t i = 0; i < n; i++) {
        auto* ll = G->get_linklist0((hnswlib::tableint)i); const int c = G->getListCount(ll); const auto* d = (const hnswlib::tableint*)(ll + 1);
        int64_t o = indptr[glabel(i)];
        for (int j = 0; j < c; j++) ind[o + j] = (int32_t)glabel(d[j]);
    }
    const int64_t entry = glabel(G->enterpoint_node_);
    {
        std::ofstream o(out + ".l0csr", std::ios::binary);
        o.write((const char*)&N, 8); o.write((const char*)indptr.data(), 8 * (N + 1)); o.write((const char*)ind.data(), 4 * indptr[N]);
        o.write((const char*)&entry, 8); o.write((const char*)levels.data(), 4 * N);
    }
    const double export_s = elapsed() - tx0;
    std::string ph = "{";
    for (auto& kv : their) { char b[128]; snprintf(b, sizeof(b), "\"%s\": %.4f, ", kv.first.c_str(), kv.second); ph += b; }
    { char b[256]; snprintf(b, sizeof(b), "\"wrapper_load_s\": %.4f, \"wrapper_merge_s\": %.4f, \"wrapper_save_theirs_s\": %.4f, \"wrapper_export_s\": %.4f}",
                            load_s, wall, save_s, export_s); ph += b; }
    printf("{\"phases\": %s, \"phases_source\": \"their printf timers (captured) + wrapper timers; merge internals not separable from outside\", ", ph.c_str());
    printf("\"method\": \"%s\", \"lambda\": %d, \"alpha\": %.3f, \"threads\": %d, \"merge_wall_s\": %.4f, \"merge_cpu_s\": %.4f, \"merge_dcs\": %llu, "
           "\"peak_rss_mb\": %.1f, \"n\": %zu, \"edges_l0\": %lld, \"maxlevel\": %d, \"entry\": %lld, \"n_a\": %zu, \"n_b\": %zu}\n",
           method.c_str(), lambda, alpha, omp_get_max_threads(), wall, cpu, dcs, rss, n, (long long)indptr[N], G->maxlevel_, (long long)entry,
           (size_t)A->cur_element_count, (size_t)B->cur_element_count);
    return 0;
}
