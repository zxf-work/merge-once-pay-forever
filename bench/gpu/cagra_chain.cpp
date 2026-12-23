// cagra_chain: cuVS CAGRA under repeated compaction, through the cuVS 26.10 C API (libcuvs_c.so of the
// installed cuvs-cu12 wheel; no other cuVS code).
//
// Input: a float32 .fbin (int32 n, int32 d, n*d floats) whose rows are already in history order (leaf 0 rows, then
// leaf 1 rows, ...), and the leaf sizes. Sequential history: A = CAGRA(leaf 0); round r: B = CAGRA(leaf r),
// A <- merge([A, B]) with algo FASTENER / REBUILD / AUTO. Mode "fresh": round r = CAGRA over rows [0, cum_r)
// (the rebuild reference on the same live set). The merged index's rows are A's rows then B's rows, i.e. again
// the prefix [0, cum_r) of the file, so graph row i is file row i in every mode.
//
// Output per round r: <out>/<mode>_r<r>.graph (int64 n, int64 deg, uint32 n*deg neighbour rows) and one JSON line
// on stdout: {"round", "n", "deg", "build_B_s", "merge_s" | "build_s", "gpu_mem_used_mb"}. Timings are wall seconds
// around the call + cuvsStreamSync (B's segment build is reported separately from the merge).
#include <cuda_runtime.h>
#include <cuvs/core/c_api.h>
#include <cuvs/core/dataset.h>
#include <cuvs/neighbors/cagra.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cuvsError_t e_ = (x);                                                                   \
        if (e_ != CUVS_SUCCESS) {                                                               \
            fprintf(stderr, "cuVS error at %s:%d: %s\n", __FILE__, __LINE__, cuvsGetLastErrorText()); \
            exit(2);                                                                            \
        }                                                                                       \
    } while (0)
#define CU(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            exit(3);                                                                             \
        }                                                                                        \
    } while (0)

using Clock = std::chrono::steady_clock;
static double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

struct Tensor2D {   // non-owning DLManagedTensor over a row-major float32 device matrix
    DLManagedTensor t{};
    int64_t shape[2];
    Tensor2D(float* dptr, int64_t rows, int64_t d) {
        shape[0] = rows;
        shape[1] = d;
        t.dl_tensor.data = dptr;
        t.dl_tensor.device.device_type = kDLCUDA;
        t.dl_tensor.device.device_id = 0;
        t.dl_tensor.ndim = 2;
        t.dl_tensor.dtype.code = kDLFloat;
        t.dl_tensor.dtype.bits = 32;
        t.dl_tensor.dtype.lanes = 1;
        t.dl_tensor.shape = shape;
        t.dl_tensor.strides = nullptr;
        t.dl_tensor.byte_offset = 0;
        t.manager_ctx = nullptr;
        t.deleter = nullptr;
    }
};

static double gpu_used_mb() {
    size_t fr = 0, tot = 0;
    cudaMemGetInfo(&fr, &tot);
    return (double)(tot - fr) / 1048576.0;
}

static void dump_graph(cuvsCagraIndex_t idx, const std::string& path, int64_t* n_out, int64_t* deg_out) {
    int64_t n = 0, deg = 0;
    CK(cuvsCagraIndexGetSize(idx, &n));
    CK(cuvsCagraIndexGetGraphDegree(idx, &deg));
    DLManagedTensor g{};
    CK(cuvsCagraIndexGetGraph(idx, &g));
    std::vector<uint32_t> host((size_t)n * (size_t)deg);
    const DLDeviceType dt = g.dl_tensor.device.device_type;
    const char* src = (const char*)g.dl_tensor.data + g.dl_tensor.byte_offset;
    if (dt == kDLCUDA || dt == kDLCUDAManaged) {
        CU(cudaMemcpy(host.data(), src, host.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    } else {
        memcpy(host.data(), src, host.size() * sizeof(uint32_t));
    }
    if (g.deleter) g.deleter(&g);
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) {
        perror(path.c_str());
        exit(4);
    }
    fwrite(&n, 8, 1, f);
    fwrite(&deg, 8, 1, f);
    fwrite(host.data(), sizeof(uint32_t), host.size(), f);
    fclose(f);
    *n_out = n;
    *deg_out = deg;
}


// Post-build / post-merge check: size, dims and graph shape, and rows {0, n/2, n-1, 7 random}
// of the index's dataset compared bit for bit with the expected input rows (prefix [0, n) of the history file).
static void verify_index(cuvsCagraIndex_t idx, const float* dX, int64_t expect_n, int64_t d, const char* what, size_t r) {
    int64_t n = 0, dim = 0, deg = 0;
    CK(cuvsCagraIndexGetSize(idx, &n));
    CK(cuvsCagraIndexGetDims(idx, &dim));
    CK(cuvsCagraIndexGetGraphDegree(idx, &deg));
    DLManagedTensor g{};
    CK(cuvsCagraIndexGetGraph(idx, &g));
    const int64_t g0 = g.dl_tensor.shape[0], g1 = g.dl_tensor.ndim > 1 ? g.dl_tensor.shape[1] : -1;
    if (g.deleter) g.deleter(&g);
    DLManagedTensor ds{};
    CK(cuvsCagraIndexGetDataset(idx, &ds));
    const int64_t rows = ds.dl_tensor.shape[0], cols = ds.dl_tensor.shape[1];
    const int64_t stride = ds.dl_tensor.strides ? ds.dl_tensor.strides[0] : cols;
    const char* base = (const char*)ds.dl_tensor.data + ds.dl_tensor.byte_offset;
    const bool on_dev = ds.dl_tensor.device.device_type == kDLCUDA || ds.dl_tensor.device.device_type == kDLCUDAManaged;
    std::vector<int64_t> probe = {0, n / 2, n - 1};
    uint64_t z = 0x9E3779B97F4A7C15ULL ^ (uint64_t)r;
    for (int i = 0; i < 7 && n > 0; ++i) {
        z ^= z << 13; z ^= z >> 7; z ^= z << 17;
        probe.push_back((int64_t)(z % (uint64_t)n));
    }
    int bad = 0;
    std::vector<float> got((size_t)d), want((size_t)d);
    for (int64_t row : probe) {
        if (row < 0 || row >= rows) { ++bad; continue; }
        const char* src = base + (size_t)row * (size_t)stride * sizeof(float);
        if (on_dev) CU(cudaMemcpy(got.data(), src, (size_t)d * sizeof(float), cudaMemcpyDeviceToHost));
        else memcpy(got.data(), src, (size_t)d * sizeof(float));
        CU(cudaMemcpy(want.data(), dX + row * d, (size_t)d * sizeof(float), cudaMemcpyDeviceToHost));
        if (memcmp(got.data(), want.data(), (size_t)d * sizeof(float)) != 0) ++bad;
    }
    if (ds.deleter) ds.deleter(&ds);
    const bool ok = n == expect_n && dim == d && g0 == expect_n && g1 == deg && rows == expect_n && cols == d && bad == 0;
    printf("{\"verify\": \"%s\", \"round\": %zu, \"ok\": %s, \"size\": %lld, \"expect\": %lld, \"dims\": %lld, "
           "\"graph_shape\": [%lld, %lld], \"dataset_shape\": [%lld, %lld], \"dataset_row_stride\": %lld, "
           "\"dataset_on_device\": %s, \"rows_checked\": %zu, \"rows_mismatch\": %d}\n",
           what, r, ok ? "true" : "false", (long long)n, (long long)expect_n, (long long)dim, (long long)g0, (long long)g1,
           (long long)rows, (long long)cols, (long long)stride, on_dev ? "true" : "false", probe.size(), bad);
    fflush(stdout);
    if (!ok) {
        fprintf(stderr, "verify failed: %s round %zu\n", what, r);
        exit(5);
    }
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr,
                "usage: cagra_chain <data.fbin> <leaf_sizes comma list> <fastener|rebuild|auto|fresh> <out_dir> "
                "[graph_degree=64] [intermediate_degree=128] [build_algo: auto|ivf_pq|nn_descent]\n");
        return 1;
    }
    const std::string fbin = argv[1], mode = argv[3], out = argv[4];
    std::vector<int64_t> leaves;
    for (const char* p = argv[2]; *p;) {
        leaves.push_back(strtoll(p, (char**)&p, 10));
        if (*p == ',') ++p;
    }
    const size_t gdeg = argc > 5 ? (size_t)atoll(argv[5]) : 64, ideg = argc > 6 ? (size_t)atoll(argv[6]) : 128;
    const std::string balgo = argc > 7 ? argv[7] : "auto";

    FILE* f = fopen(fbin.c_str(), "rb");
    if (!f) {
        perror(fbin.c_str());
        return 4;
    }
    int32_t n32, d32;
    if (fread(&n32, 4, 1, f) != 1 || fread(&d32, 4, 1, f) != 1) return 4;
    const int64_t n = n32, d = d32;
    int64_t total = 0;
    for (int64_t s : leaves) total += s;
    if (total > n) {
        fprintf(stderr, "leaf sizes sum %lld > n %lld\n", (long long)total, (long long)n);
        return 1;
    }
    std::vector<float> X((size_t)total * (size_t)d);
    if (fread(X.data(), sizeof(float), X.size(), f) != X.size()) return 4;
    fclose(f);

    cuvsResources_t res;
    CK(cuvsResourcesCreate(&res));
    float* dX = nullptr;
    CU(cudaMalloc((void**)&dX, X.size() * sizeof(float)));
    CU(cudaMemcpy(dX, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<float>().swap(X);

    cuvsCagraIndexParams_t ip;
    CK(cuvsCagraIndexParamsCreate(&ip));
    ip->graph_degree = gdeg;
    ip->intermediate_graph_degree = ideg;
    if (balgo == "ivf_pq") ip->build_algo = IVF_PQ;
    else if (balgo == "nn_descent") ip->build_algo = NN_DESCENT;
    cuvsCagraMergeParams_t mp;
    CK(cuvsCagraMergeParamsCreate(&mp));
    if (mode == "fastener") mp->algo = CUVS_CAGRA_MERGE_FASTENER;
    else if (mode == "rebuild") mp->algo = CUVS_CAGRA_MERGE_REBUILD;
    else mp->algo = CUVS_CAGRA_MERGE_AUTO;
    printf("{\"params\": {\"mode\": \"%s\", \"graph_degree\": %zu, \"intermediate_graph_degree\": %zu, \"build_algo\": \"%s\", "
           "\"merge_levels\": %u, \"root_fanout\": %u, \"lower_fanout\": %u, \"leader_fraction\": %g, \"max_leaders\": %u, "
           "\"leaf_size\": %u, \"leaf_degree\": %u, \"n\": %lld, \"d\": %lld}}\n",
           mode.c_str(), gdeg, ideg, balgo.c_str(), mp->levels, mp->root_fanout, mp->lower_fanout, mp->leader_fraction,
           mp->max_leaders, mp->leaf_size, mp->leaf_degree, (long long)total, (long long)d);
    fflush(stdout);

    // build an index over rows [r0, r0+rows): returns index (and keeps the view alive in *view)
    auto build = [&](int64_t r0, int64_t rows, cuvsDataset_t* view, double* sec) {
        Tensor2D t(dX + r0 * d, rows, d);
        CK(cuvsDatasetMakeStandardView(res, &t.t, view));
        cuvsCagraIndex_t idx;
        CK(cuvsCagraIndexCreate(&idx));
        auto t0 = Clock::now();
        CK(cuvsCagraBuild(res, ip, *view, idx));
        CK(cuvsStreamSync(res));
        *sec = secs(t0, Clock::now());
        return idx;
    };

    std::vector<int64_t> cum(leaves.size());
    int64_t c = 0;
    for (size_t i = 0; i < leaves.size(); ++i) cum[i] = (c += leaves[i]);

    if (mode == "fresh") {
        for (size_t r = 1; r < leaves.size(); ++r) {
            cuvsDataset_t view;
            double s;
            cuvsCagraIndex_t idx = build(0, cum[r], &view, &s);
            int64_t gn, gd;
            verify_index(idx, dX, cum[r], d, "fresh", r);
            dump_graph(idx, out + "/fresh_r" + std::to_string(r) + ".graph", &gn, &gd);
            printf("{\"round\": %zu, \"n\": %lld, \"deg\": %lld, \"build_s\": %.6f, \"gpu_mem_used_mb\": %.1f}\n", r,
                   (long long)gn, (long long)gd, s, gpu_used_mb());
            fflush(stdout);
            CK(cuvsCagraIndexDestroy(idx));
            CK(cuvsDatasetDestroy(view));
        }
    } else {
        cuvsDataset_t viewA, dsA = nullptr;
        double s0;
        cuvsCagraIndex_t A = build(0, leaves[0], &viewA, &s0);
        printf("{\"round\": 0, \"n\": %lld, \"build_s\": %.6f}\n", (long long)leaves[0], s0);
        fflush(stdout);
        for (size_t r = 1; r < leaves.size(); ++r) {
            cuvsDataset_t viewB;
            double sb;
            fprintf(stderr, "[cagra_chain] build B round %zu\n", r);
            cuvsCagraIndex_t B = build(cum[r - 1], leaves[r], &viewB, &sb);
            fprintf(stderr, "[cagra_chain] merge round %zu\n", r);
            cuvsCagraIndex_t M;
            CK(cuvsCagraIndexCreate(&M));
            cuvsDataset_t dsM;
            CK(cuvsDatasetCreate(&dsM));
            cuvsCagraIndex_t in[2] = {A, B};
            cuvsFilter nf;
            nf.type = NO_FILTER;
            nf.addr = 0;
            auto t0 = Clock::now();
            CK(cuvsCagraMergeWithParams(res, ip, mp, in, 2, nf, dsM, M));
            CK(cuvsStreamSync(res));
            const double sm = secs(t0, Clock::now());
            const double mem = gpu_used_mb();
            cuvsDatasetMemType_t mt;
            CK(cuvsDatasetGetMemType(dsM, &mt));
            fprintf(stderr, "[cagra_chain] merge round %zu done\n", r);
            verify_index(M, dX, cum[r], d, mode.c_str(), r);
            int64_t gn, gd;
            dump_graph(M, out + "/" + mode + "_r" + std::to_string(r) + ".graph", &gn, &gd);
            printf("{\"round\": %zu, \"n\": %lld, \"deg\": %lld, \"build_B_s\": %.6f, \"merge_s\": %.6f, "
                   "\"merged_dataset_on_device\": %s, \"gpu_mem_used_mb\": %.1f}\n",
                   r, (long long)gn, (long long)gd, sb, sm, mt == CUVS_DATASET_MEM_TYPE_DEVICE ? "true" : "false", mem);
            fflush(stdout);
            CK(cuvsCagraIndexDestroy(A));
            CK(cuvsCagraIndexDestroy(B));
            CK(cuvsDatasetDestroy(viewB));
            if (r == 1) CK(cuvsDatasetDestroy(viewA));
            else CK(cuvsDatasetDestroy(dsA));
            A = M;
            dsA = dsM;
        }
        CK(cuvsCagraIndexDestroy(A));
        if (dsA) CK(cuvsDatasetDestroy(dsA));
    }
    CK(cuvsCagraMergeParamsDestroy(mp));
    CK(cuvsCagraIndexParamsDestroy(ip));
    CU(cudaFree(dX));
    CK(cuvsResourcesDestroy(res));
    return 0;
}
