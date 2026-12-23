// hm_export: load an HNSW-Merger index file (Kimchuls/HNSWMerger modified hnswlib, which also
// stores per-edge distances) and write
//   <out>.hnswlib : the same index in stock hnswlib 0.8.0 saveIndex() layout (edge-distance arrays
//                   dropped), loadable by stock hnswlib / mergebench.HnswIndex.load(space, path);
//                   labels are the external labels (global ids), vectors are the index's own copies
//   <out>.l0csr   : layer-0 adjacency keyed by external label: int64 n (= max label + 1), int64
//                   indptr[n+1], int32 indices[nnz] (labels), int64 entry_label, int32 levels[n]
//                   (-1 for labels absent from the index)
// Build: g++ -O2 -std=c++14 -fopenmp -I <HNSWMerger>/HNSW-Merger hm_export.cpp -o hm_export
// Usage: hm_export <index.hnsw> <dim> <out_prefix>
#include "hnswlib.h"
#include <cstdio>
#include <fstream>
#include <vector>
#include <algorithm>
#include <string>
float global_counter = 0.0f;   // referenced by extension.h in the authors' tree; harmless here

int main(int argc, char** argv) {
    if (argc != 4) { fprintf(stderr, "usage: %s <index.hnsw> <dim> <out_prefix>\n", argv[0]); return 1; }
    const int dim = std::stoi(argv[2]);
    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> idx(&space, 16, 16, 100);   // sizes are overwritten by loadIndex
    idx.loadIndex(argv[1], &space);
    const size_t n = idx.cur_element_count;
    printf("loaded %zu elements, maxlevel=%d, entry internal=%u label=%lu, M=%zu maxM0=%zu efc=%zu\n", n, idx.maxlevel_,
           idx.enterpoint_node_, (unsigned long)idx.getExternalLabel(idx.enterpoint_node_), idx.M_, idx.maxM0_, idx.ef_construction_);

    // (1) stock hnswlib layout: header, level-0 block (links0 | vector | label per element), upper link lists
    {
        std::ofstream out(std::string(argv[3]) + ".hnswlib", std::ios::binary);
        hnswlib::writeBinaryPOD(out, idx.offsetLevel0_);
        hnswlib::writeBinaryPOD(out, idx.max_elements_);
        hnswlib::writeBinaryPOD(out, idx.cur_element_count);
        hnswlib::writeBinaryPOD(out, idx.size_data_per_element_);
        hnswlib::writeBinaryPOD(out, idx.label_offset_);
        hnswlib::writeBinaryPOD(out, idx.offsetData_);
        hnswlib::writeBinaryPOD(out, idx.maxlevel_);
        hnswlib::writeBinaryPOD(out, idx.enterpoint_node_);
        hnswlib::writeBinaryPOD(out, idx.maxM_);
        hnswlib::writeBinaryPOD(out, idx.maxM0_);
        hnswlib::writeBinaryPOD(out, idx.M_);
        hnswlib::writeBinaryPOD(out, idx.mult_);
        hnswlib::writeBinaryPOD(out, idx.ef_construction_);
        out.write(idx.data_level0_memory_, n * idx.size_data_per_element_);
        for (size_t i = 0; i < n; i++) {
            unsigned int linkListSize = idx.element_levels_[i] > 0 ? idx.size_links_per_element_ * idx.element_levels_[i] : 0;
            hnswlib::writeBinaryPOD(out, linkListSize);
            if (linkListSize) out.write(idx.linkLists_[i], linkListSize);
        }
    }
    // (2) layer-0 CSR by external label
    {
        std::vector<hnswlib::labeltype> lab(n);
        hnswlib::labeltype maxlab = 0;
        for (size_t i = 0; i < n; i++) { lab[i] = idx.getExternalLabel(i); maxlab = std::max(maxlab, lab[i]); }
        const int64_t N = (int64_t)maxlab + 1;
        std::vector<int64_t> indptr(N + 1, 0);
        std::vector<int32_t> levels(N, -1);
        std::vector<int32_t> deg(N, 0);
        for (size_t i = 0; i < n; i++) {
            deg[lab[i]] = (int32_t)idx.getListCount(idx.get_linklist0((hnswlib::tableint)i));
            levels[lab[i]] = idx.element_levels_[i];
        }
        for (int64_t u = 0; u < N; u++) indptr[u + 1] = indptr[u] + deg[u];
        std::vector<int32_t> indices(indptr[N]);
        for (size_t i = 0; i < n; i++) {
            hnswlib::linklistsizeint* ll = idx.get_linklist0((hnswlib::tableint)i);
            const int c = idx.getListCount(ll);
            const hnswlib::tableint* d = (const hnswlib::tableint*)(ll + 1);
            int64_t o = indptr[lab[i]];
            for (int j = 0; j < c; j++) indices[o + j] = (int32_t)lab[d[j]];
        }
        const int64_t entry = (int64_t)lab[idx.enterpoint_node_];
        std::ofstream out(std::string(argv[3]) + ".l0csr", std::ios::binary);
        out.write((const char*)&N, 8);
        out.write((const char*)indptr.data(), 8 * (N + 1));
        out.write((const char*)indices.data(), 4 * indptr[N]);
        out.write((const char*)&entry, 8);
        out.write((const char*)levels.data(), 4 * N);
        printf("l0csr: n=%ld nnz=%ld mean_deg=%.2f entry_label=%ld\n", (long)N, (long)indptr[N], (double)indptr[N] / n, (long)entry);
    }
    return 0;
}
