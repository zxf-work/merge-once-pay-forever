// pybind11 module `mergebench._core`.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <chrono>
#include <algorithm>
#include <cmath>
#include <memory>
#include "flatgraph.h"
#include "hnsw_wrap.h"
#include "omp_shim.h"
#include "ops.h"
#include "perfctr.h"
#include "phase.h"
#include "space.h"

namespace py = pybind11;
using namespace mb;

namespace {

// Space that keeps the numpy array it points into alive (float32, uint8 or int8 + scale/offset).
using FArr = py::array_t<float, py::array::c_style | py::array::forcecast>;
using U8Arr = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
using I8Arr = py::array_t<int8_t, py::array::c_style | py::array::forcecast>;
struct F16Tag {};
struct PySpace : public Space {
    py::object arr;
    explicit PySpace(const FArr& X) : Space(X.data(), (size_t)X.shape(0), (size_t)X.shape(1)), arr(X) {}
    PySpace(const py::array& X16, F16Tag)   // float16 (c-contiguous) viewed as uint16 bits
        : Space((const uint16_t*)X16.data(), (size_t)X16.shape(0), (size_t)X16.shape(1)), arr(X16) {}
    explicit PySpace(const U8Arr& X) : Space(X.data(), (size_t)X.shape(0), (size_t)X.shape(1)), arr(X) {}
    PySpace(const I8Arr& X, const FArr& scale, const FArr& offset)
        : Space(X.data(), (size_t)X.shape(0), (size_t)X.shape(1), scale.data(), offset.data()), arr(X) {}
};

std::shared_ptr<Space> make_space(py::array X, py::object scale, py::object offset) {
    if (X.ndim() != 2) throw std::invalid_argument("X must be a 2-d float32, uint8 or int8 array");
    if (X.dtype().is(py::dtype::of<uint8_t>())) {
        U8Arr a = U8Arr::ensure(X);
        return std::make_shared<PySpace>(a);
    }
    if (X.dtype().kind() == 'f' && X.dtype().itemsize() == 2) {   // numpy float16
        py::array a = py::array::ensure(X, py::array::c_style);
        if (!a) throw std::invalid_argument("float16 X must be convertible to a C-contiguous array");
        return std::make_shared<PySpace>(a, F16Tag{});
    }
    if (X.dtype().is(py::dtype::of<int8_t>())) {
        if (scale.is_none() || offset.is_none()) throw std::invalid_argument("int8 Space needs scale and offset (quantize_int8_table)");
        I8Arr a = I8Arr::ensure(X);
        FArr sc = scale.cast<FArr>(), of = offset.cast<FArr>();
        if (sc.size() != a.shape(1) || of.size() != a.shape(1)) throw std::invalid_argument("scale/offset must have d entries");
        return std::make_shared<PySpace>(a, sc, of);
    }
    FArr a = FArr::ensure(X);
    return std::make_shared<PySpace>(a);
}

// per-dimension affine int8 table from a float32 sample: offset = mid-range, scale = range / 254
py::tuple quantize_int8_table(FArr X) {
    if (X.ndim() != 2) throw std::invalid_argument("X must be 2-d");
    const int64_t n = X.shape(0), d = X.shape(1);
    const float* x = X.data();
    std::vector<float> lo(d, INFINITY), hi(d, -INFINITY);
    for (int64_t i = 0; i < n; ++i)
        for (int64_t j = 0; j < d; ++j) {
            float v = x[i * d + j];
            lo[j] = std::min(lo[j], v);
            hi[j] = std::max(hi[j], v);
        }
    py::array_t<float> scale(d), offset(d);
    for (int64_t j = 0; j < d; ++j) {
        offset.mutable_data()[j] = 0.5f * (lo[j] + hi[j]);
        scale.mutable_data()[j] = std::max((hi[j] - lo[j]) / 254.f, 1e-12f);
    }
    return py::make_tuple(scale, offset);
}

// int8 codes of float32 rows: round((x - offset) / scale) clamped to [-127, 127]
py::array_t<int8_t> encode_int8(FArr X, FArr scale, FArr offset) {
    if (X.ndim() != 2) throw std::invalid_argument("X must be 2-d");
    const int64_t n = X.shape(0), d = X.shape(1);
    if (scale.size() != d || offset.size() != d) throw std::invalid_argument("scale/offset must have d entries");
    py::array_t<int8_t> out({n, d});
    int8_t* o = out.mutable_data();
    const float *x = X.data(), *sc = scale.data(), *of = offset.data();
    {
        py::gil_scoped_release rel;
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; ++i)
            for (int64_t j = 0; j < d; ++j) {
                float v = std::nearbyint((x[i * d + j] - of[j]) / sc[j]);
                o[i * d + j] = (int8_t)(v < -127.f ? -127.f : (v > 127.f ? 127.f : v));
            }
    }
    return out;
}

template <class T>
py::array_t<T> to_np(const std::vector<T>& v) {
    py::array_t<T> a((py::ssize_t)v.size());
    std::copy(v.begin(), v.end(), a.mutable_data());
    return a;
}

std::vector<int32_t> to_i32(py::array_t<int64_t, py::array::c_style | py::array::forcecast> a) {
    std::vector<int32_t> v((size_t)a.size());
    const int64_t* p = a.data();
    for (size_t i = 0; i < v.size(); ++i) v[i] = (int32_t)p[i];
    return v;
}

py::array_t<int64_t> ids_i64(const std::vector<int32_t>& v) {
    py::array_t<int64_t> a((py::ssize_t)v.size());
    int64_t* p = a.mutable_data();
    for (size_t i = 0; i < v.size(); ++i) p[i] = v[i];
    return a;
}

const float* query_ptr(const py::array_t<float, py::array::c_style | py::array::forcecast>& q, size_t d) {
    if (q.ndim() != 1 || (size_t)q.shape(0) != d) throw std::invalid_argument("query must be a 1-d float32 vector of dim d");
    return q.data();
}
// float32 query -> the Space's dtype (NativeQuery buffer owned by the caller)
const void* native_query(NativeQuery& nq, const Space& sp,
                         const py::array_t<float, py::array::c_style | py::array::forcecast>& q) {
    return nq.get(sp, query_ptr(q, sp.d()));
}

struct Entries {
    std::vector<int32_t> v;
    bool given = false;
};
Entries get_entries(py::object entries) {
    Entries e;
    if (!entries.is_none()) {
        e.v = to_i32(entries.cast<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>());
        e.given = true;
    }
    return e;
}

}  // namespace

PYBIND11_MODULE(_core, m) {
    m.doc() = "mergebench: flat alpha-RNG graph + merge operators (port of mvi/graph.py, merge.py, batch.py)";
    m.attr("has_openmp") = (bool)MB_HAS_OPENMP;
    m.attr("has_fp16") = true;             // float16 Space, insert_merge_inplace (drivers guard on this)
    m.attr("features") = py::make_tuple("threads", "uint8", "int8", "external_storage", "visit_mode", "float16",
                                        "insert_merge_inplace", "phases", "perf", "provenance", "search_trace", "refill_lists",
                                        "closure_threads");
    m.attr("has_closure_threads") = true;   // closure_merge_batched(..., threads=) and reverse_adjacency(g, threads=)
    m.attr("has_closure_search") = true;    // closure_merge_batched_stats(..., prop_beam=)
    m.attr("has_closure_cover") = true;     // closure_merge_batched_stats(..., cover=)
    m.attr("MAX_THREADS") = MB_MAX_THREADS;   // counter slots (max OpenMP thread id + 1)
    // ---- diagnosis family D: phase timers, hardware counters, provenance, traced search, interventions
    m.attr("has_diag") = true;
    m.attr("has_deletes") = true;
    m.attr("has_lucene_join") = true;
    m.attr("has_lucene_degree_floor") = true;   // E5: lucene_merge(degree_floor=...) post-merge degree floor
    m.attr("has_lucene_join_ef") = true;   // lucene_merge(join=...) = MergingHnswGraphBuilder join path   // deletes: tombstones, consolidate, hnswlib markDelete/replace, lucene_merge
    m.attr("phases_compiled") = kPhasesCompiled;   // MB_PHASES build option
    m.def("phases_enable", &phases_enable, py::arg("on") = true,
          "turn the phase timers on/off (no-op unless built with -DMB_PHASES=ON; see phases_compiled)");
    m.def("phases_enabled", &phases_enabled);
    m.def("phases_reset", &phases_reset, "zero every per-thread phase accumulator");
    m.def(
        "phases_get",
        []() {
            py::dict d;
            for (const PhaseSummary& p : phases_snapshot()) {
                py::dict r;
                r["ns"] = p.ns;
                r["dcs"] = p.dcs;
                r["calls"] = p.calls;
                r["spins"] = p.spins;
                r["threads"] = p.threads;
                r["max_thread_ns"] = p.max_thread_ns;
                r["t0_ns"] = p.t0_ns;
                d[py::str(p.name)] = r;
            }
            return d;
        },
        "{phase: {ns (summed over threads, exclusive), dcs, calls, spins (lock contentions), threads (that charged it), "
        "max_thread_ns, t0_ns (thread 0's ns = wall time of the closure phases, whose parallel regions are opened by the "
        "calling thread)}} since the last phases_reset()");
    m.def(
        "perf_available",
        []() {
            std::string why;
            bool ok = PerfSession::available(&why);
            return py::make_tuple(ok, why);
        },
        "(ok, reason): can perf_event_open count user-space cycles here (Linux, perf_event_paranoid <= 2)?");
    static PerfSession* g_perf = new PerfSession();
    m.def(
        "perf_begin",
        [](int threads) {
            py::gil_scoped_release rel;
            return g_perf->begin(threads);
        },
        py::arg("threads") = 1,
        "open + start a counter group in each of `threads` OpenMP threads (1 = the calling thread); False = no-op");
    m.def(
        "perf_end",
        []() {
            PerfResult r = g_perf->end();
            py::dict d;
            d["ok"] = r.ok;
            d["groups"] = r.groups;
            d["time_enabled_ns"] = r.time_enabled_ns;
            d["time_running_ns"] = r.time_running_ns;
            if (!r.error.empty()) d["error"] = r.error;
            for (size_t i = 0; i < r.names.size(); ++i) d[py::str(r.names[i])] = r.values[i];
            return d;
        },
        "stop, read (scaled by enabled/running), sum over threads, close: {ok, groups, <event>: count, ...}");
    m.def("set_provenance", &set_provenance, py::arg("on") = true,
          "FlatGraphs constructed from now on carry per-slot provenance (class, creation round)");
    m.def("get_provenance", &get_provenance);
    m.attr("PROV_CLASSES") = py::make_tuple("build", "search", "prop", "reverse", "intervention", "random", "?", "unknown");
    m.attr("PROV_SURVIVOR") = (int)PV_SURVIVOR;
    m.def("set_num_threads", [](int t) { omp_set_num_threads(t); });
    m.def("get_max_threads", []() { return omp_get_max_threads(); });
    m.def("max_threads", []() { return omp_get_max_threads(); }, "omp_get_max_threads() (1 without OpenMP)");
    m.def("set_change_epoch", &set_change_epoch, py::arg("epoch"),
          "global epoch stamped on every FlatGraph node whose neighbour list is written from now on");
    m.def("get_change_epoch", &get_change_epoch);
    m.def("set_visit_mode", &set_visit_mode, py::arg("mode"),
          "search visit set per thread: 'bitset' (default; n/8 bytes + touched list) or 'tags' (uint32 epoch tags, 4n bytes)");
    m.def("get_visit_mode", &get_visit_mode);
    m.def("visit_bytes_per_thread", &FlatGraph::scratch_bytes_per_thread, py::arg("n"),
          "bytes of the per-thread search visit set (bitset over n) for the memory estimate");
    m.def(
        "nbr_dist_stats",
        [](std::shared_ptr<Space> sp, py::array_t<int64_t, py::array::c_style | py::array::forcecast> indptr,
           py::array_t<int32_t, py::array::c_style | py::array::forcecast> indices, py::object rows) {
            // per row mean / max squared L2 to its out-neighbours (uncounted); NaN for empty rows.
            // rows=None: row i is node i (indptr has n+1 entries); else rows[i] is the node id of CSR row i.
            const int64_t m = (int64_t)indptr.size() - 1;
            std::vector<int32_t> rid;
            if (!rows.is_none()) {
                rid = to_i32(rows.cast<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>());
                if ((int64_t)rid.size() != m) throw std::invalid_argument("nbr_dist_stats: rows must have indptr.size()-1 entries");
            } else if (m != (int64_t)sp->n()) {
                throw std::invalid_argument("nbr_dist_stats: indptr must have size n+1 (or give rows)");
            }
            const int64_t* ip = indptr.data();
            const int32_t* ix = indices.data();
            py::array_t<float> mean(m), mx(m);
            float* pm = mean.mutable_data();
            float* px = mx.mutable_data();
            const Space& s = *sp;
            const int32_t* rp = rid.empty() ? nullptr : rid.data();
            {
                py::gil_scoped_release rel;
#pragma omp parallel for schedule(dynamic, 1024)
                for (int64_t i = 0; i < m; ++i) {
                    if (ip[i + 1] == ip[i]) { pm[i] = NAN; px[i] = NAN; continue; }
                    const void* xu = s.row(rp ? (size_t)rp[i] : (size_t)i);
                    double acc = 0.0;
                    float best = 0.f;
                    for (int64_t j = ip[i]; j < ip[i + 1]; ++j) {
                        float d = s.dist_raw(xu, s.row(ix[j]));
                        acc += d;
                        if (d > best) best = d;
                    }
                    pm[i] = (float)(acc / (double)(ip[i + 1] - ip[i]));
                    px[i] = best;
                }
            }
            return py::make_tuple(mean, mx);
        },
        py::arg("space"), py::arg("indptr"), py::arg("indices"), py::arg("rows") = py::none(),
        "(nbr_dist_mean float32[m], nbr_dist_max float32[m]) over a CSR of m rows; rows=None -> m = n and row i "
        "is node i, else rows int64[m] gives the node id of each row; squared L2, not counted");

    py::class_<Space, std::shared_ptr<Space>>(m, "Space")
        .def(py::init(&make_space), py::arg("X"), py::arg("scale") = py::none(), py::arg("offset") = py::none(),
             "(n, d) C-contiguous matrix: float32, float16, uint8, or int8 codes with per-dimension (scale, offset) from "
             "quantize_int8_table (anything else is converted to float32; a copy is made only if needed). Squared-L2 "
             "distances: fp32 kernel (float16 converted with F16C, fp32 accumulate), int32-accumulated for uint8, "
             "int32 squares x fp32 weights for int8; returned as float")
        .def_static("quantize_int8_table", &quantize_int8_table, py::arg("X_sample"),
                    "(scale float32[d], offset float32[d]) fitted on a float32 sample: offset = mid-range, scale = range/254")
        .def_static("encode_int8", &encode_int8, py::arg("X"), py::arg("scale"), py::arg("offset"),
                    "int8 codes (n, d) of float32 rows under the table (OpenMP over rows)")
        .def_property_readonly("n", &Space::n)
        .def_property_readonly("d", &Space::d)
        .def_property_readonly("dtype", [](const Space& s) { return std::string(s.dtype_name()); })
        .def_property_readonly("scale", [](const Space& s) { return to_np<float>(s.scale()); }, "int8 only, else empty")
        .def_property_readonly("offset", [](const Space& s) { return to_np<float>(s.offset()); }, "int8 only, else empty")
        .def_property_readonly("elem_bytes", &Space::elem_bytes)
        .def("dcs", &Space::dcs, "total distance computations over all threads")
        .def("reset", &Space::reset)
        .def("dist", [](Space& s, int64_t u, int64_t v) { return s.dist(u, v); }, "counted d(u, v)")
        .def("dist_q", [](Space& s, py::array_t<float, py::array::c_style | py::array::forcecast> q, int64_t v) {
            NativeQuery nq;
            return s.dist_q(native_query(nq, s, q), v);
        }, "counted d(q, v); q float32 (rounded to uint8 for a uint8 Space)");

    py::class_<FlatGraph>(m, "FlatGraph")
        .def(py::init<std::shared_ptr<Space>, int, float, bool>(), py::arg("space"), py::arg("R") = 32,
             py::arg("alpha") = 1.2f, py::arg("keep_pruned") = false)
        .def_static(
            "build",
            [](std::shared_ptr<Space> sp, py::array_t<int64_t, py::array::c_style | py::array::forcecast> ids, int R,
               float alpha, int ef_c, uint64_t seed, const std::string& entry, bool keep_pruned, int threads, int batch) {
                std::vector<int32_t> v = to_i32(ids);
                auto g = std::make_unique<FlatGraph>(sp, R, alpha, keep_pruned);
                {
                    py::gil_scoped_release rel;
                    g->build(v, ef_c, seed, entry, threads, batch);
                }
                return g;
            },
            py::arg("space"), py::arg("ids"), py::arg("R") = 32, py::arg("alpha") = 1.2f, py::arg("ef_c") = 100,
            py::arg("seed") = 0, py::arg("entry") = "medoid", py::arg("keep_pruned") = false, py::arg("threads") = 1,
            py::arg("batch") = 1024,
            "Insertion build over a seeded permutation (mt19937_64), medoid first. threads=1: sequential "
            "(deterministic); threads>1: the permutation is processed in batches of `batch` points, each an OpenMP "
            "parallel loop with per-node locks (hnswlib-style; the graph then depends on scheduling).")
        .def_property_readonly("space", &FlatGraph::space)
        .def_property_readonly("R", &FlatGraph::R)
        .def_property_readonly("alpha", &FlatGraph::alpha)
        .def_property_readonly("keep_pruned", &FlatGraph::keep_pruned)
        .def_property_readonly("n", &FlatGraph::n)
        .def("n_nodes", &FlatGraph::n_nodes)
        .def("n_edges", &FlatGraph::n_edges)
        .def_property(
            "entries", [](const FlatGraph& g) { return ids_i64(g.entries()); },
            [](FlatGraph& g, py::array_t<int64_t, py::array::c_style | py::array::forcecast> e) { g.set_entries(to_i32(e)); })
        .def("nodes", [](const FlatGraph& g) { return ids_i64(g.nodes()); })
        .def("degrees", [](const FlatGraph& g) { return to_np<int32_t>(g.deg()); }, "int32[n], 0 for absent nodes")
        .def("in_degrees", [](const FlatGraph& g) {
                 std::vector<int32_t> v;
                 { py::gil_scoped_release rel; v = g.in_degrees(); }
                 return to_np<int32_t>(v);
             }, "int32[n] in-degree over present nodes (one pass over the adjacency, no CSR)")
        .def("present", [](const FlatGraph& g) { return to_np<uint8_t>(g.present()); }, "uint8[n]")
        .def("stamps", [](const FlatGraph& g) { return to_np<int32_t>(g.stamps()); },
             "int32[n]: change epoch (set_change_epoch) at the last write of each node's list, -1 never")
        .def("is_present", &FlatGraph::is_present)
        .def("has_provenance", &FlatGraph::has_provenance)
        .def("enable_provenance", &FlatGraph::enable_provenance)
        .def_property("insert_class", &FlatGraph::insert_class, &FlatGraph::set_insert_class)
        .def(
            "provenance_csr",
            [](const FlatGraph& g) {
                // per CSR slot (to_csr() order): class byte (low 3 bits class, bit 3 survivor) and creation round
                const int64_t n = g.n();
                int64_t nnz = 0;
                for (int64_t u = 0; u < n; ++u) nnz += g.is_present(u) ? g.degree(u) : 0;
                py::array_t<uint8_t> pv(nnz), bn(nnz);
                uint8_t* p = pv.mutable_data();
                uint8_t* b = bn.mutable_data();
                if (!g.has_provenance()) throw std::runtime_error("graph has no provenance (mb.set_provenance(True) before creating it)");
                const int R = g.R();
                int64_t o = 0;
                for (int64_t u = 0; u < n; ++u) {
                    if (!g.is_present(u)) continue;
                    for (int i = 0; i < g.degree(u); ++i, ++o) {
                        p[o] = g.prov()[(size_t)u * R + i];
                        b[o] = g.born()[(size_t)u * R + i];
                    }
                }
                return py::make_tuple(pv, bn);
            },
            "(prov uint8[nnz], born uint8[nnz]) aligned with to_csr() indices")
        .def(
            "set_provenance_csr",
            [](FlatGraph& g, py::array_t<uint8_t, py::array::c_style | py::array::forcecast> pv,
               py::array_t<uint8_t, py::array::c_style | py::array::forcecast> bn) {
                g.enable_provenance();
                const int64_t n = g.n();
                int64_t o = 0;
                for (int64_t u = 0; u < n; ++u) {
                    if (!g.is_present(u)) continue;
                    if (o + g.degree(u) > pv.size() || o + g.degree(u) > bn.size()) throw std::invalid_argument("set_provenance_csr: arrays too short");
                    g.set_row_provenance(u, pv.data() + o, bn.data() + o);
                    o += g.degree(u);
                }
            },
            py::arg("prov"), py::arg("born"), "restore provenance from provenance_csr() arrays (after from_csr)")
        .def(
            "search_trace_batch",
            [](const FlatGraph& g, py::array_t<float, py::array::c_style | py::array::forcecast> Q, int ef, int k,
               py::object entries, py::object radii) {
                if (Q.ndim() != 2 || (size_t)Q.shape(1) != g.space()->d()) throw std::invalid_argument("Q must be (nq, d)");
                const int64_t nq = Q.shape(0);
                Entries e = get_entries(entries);
                std::vector<float> rad(nq, -1.f);
                if (!radii.is_none()) {
                    auto ra = radii.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
                    if (ra.size() != nq) throw std::invalid_argument("radii must have nq entries");
                    std::copy(ra.data(), ra.data() + nq, rad.begin());
                }
                std::vector<SearchTrace> tr(nq);
                const Space& sp = *g.space();
                const float* qp = Q.data();
                const size_t d = sp.d();
                {
                    py::gil_scoped_release rel;
                    NativeQuery nqb;
                    for (int64_t i = 0; i < nq; ++i)
                        tr[i] = g.search_traced(nqb.get(sp, qp + i * d), ef, k, e.given ? e.v.data() : nullptr,
                                                (int)e.v.size(), rad[i]);
                }
                py::array_t<int64_t> ids({nq, (int64_t)k});
                int64_t* idp = ids.mutable_data();
                std::vector<int64_t> hops(nq), dcs(nq), nav_hops(nq), nav_dcs(nq), nav_ns(nq), tot(nq), ker(nq), que(nq), vis(nq);
                std::vector<int64_t> hop_off(nq + 1, 0), vis_off(nq + 1, 0);
                for (int64_t i = 0; i < nq; ++i) {
                    for (int j = 0; j < k; ++j) idp[i * k + j] = j < (int)tr[i].ids.size() ? tr[i].ids[j] : -1;
                    hops[i] = tr[i].hops; dcs[i] = tr[i].dcs; nav_hops[i] = tr[i].nav_hops; nav_dcs[i] = tr[i].nav_dcs;
                    nav_ns[i] = tr[i].nav_ns; tot[i] = tr[i].total_ns; ker[i] = tr[i].kernel_ns; que[i] = tr[i].queue_ns;
                    vis[i] = tr[i].visit_ns;
                    hop_off[i + 1] = hop_off[i] + (int64_t)tr[i].hop_dcs.size();
                    vis_off[i + 1] = vis_off[i] + (int64_t)tr[i].vis_ids.size();
                }
                py::array_t<int32_t> hop_dcs(hop_off[nq]), expanded(hop_off[nq]), vis_ids(vis_off[nq]), vis_parent(vis_off[nq]);
                for (int64_t i = 0; i < nq; ++i) {
                    std::copy(tr[i].hop_dcs.begin(), tr[i].hop_dcs.end(), hop_dcs.mutable_data() + hop_off[i]);
                    std::copy(tr[i].expanded.begin(), tr[i].expanded.end(), expanded.mutable_data() + hop_off[i]);
                    std::copy(tr[i].vis_ids.begin(), tr[i].vis_ids.end(), vis_ids.mutable_data() + vis_off[i]);
                    std::copy(tr[i].vis_parent.begin(), tr[i].vis_parent.end(), vis_parent.mutable_data() + vis_off[i]);
                }
                py::dict out;
                out["ids"] = ids;
                out["hops"] = to_np<int64_t>(hops); out["dcs"] = to_np<int64_t>(dcs);
                out["nav_hops"] = to_np<int64_t>(nav_hops); out["nav_dcs"] = to_np<int64_t>(nav_dcs);
                out["nav_ns"] = to_np<int64_t>(nav_ns); out["total_ns"] = to_np<int64_t>(tot);
                out["kernel_ns"] = to_np<int64_t>(ker); out["queue_ns"] = to_np<int64_t>(que); out["visit_ns"] = to_np<int64_t>(vis);
                out["hop_off"] = to_np<int64_t>(hop_off); out["hop_dcs"] = hop_dcs; out["expanded"] = expanded;
                out["vis_off"] = to_np<int64_t>(vis_off); out["vis_ids"] = vis_ids; out["vis_parent"] = vis_parent;
                return out;
            },
            py::arg("Q"), py::arg("ef"), py::arg("k"), py::arg("entries") = py::none(), py::arg("radii") = py::none(),
            "instrumented single-threaded search of every row of Q (same results/dcs as search_batch): per query hops, dcs, "
            "navigation split (nav_hops/nav_dcs/nav_ns: first hop after which the best distance <= radii[i], squared L2; -1 "
            "never), time split total/kernel/queue/visit ns (other = total - the three), and ragged arrays hop_dcs/expanded "
            "(offsets hop_off) and vis_ids/vis_parent (offsets vis_off; parent -1 = entry)")
        .def("neighbors",
             [](const FlatGraph& g, int64_t u) {
                 std::vector<int32_t> v(g.nbrs(u), g.nbrs(u) + g.degree(u));
                 return ids_i64(v);
             })
        .def("set_neighbors",
             [](FlatGraph& g, int64_t u, py::array_t<int64_t, py::array::c_style | py::array::forcecast> ids) {
                 std::vector<int32_t> v = to_i32(ids);
                 g.set_neighbors(u, v.data(), (int)v.size());
             })
        .def("copy", &FlatGraph::copy)
        .def(
            "set_tombstones",
            [](FlatGraph& g, py::object dead) {
                if (dead.is_none()) {
                    g.set_tombstones({});
                    return;
                }
                U8Arr a = dead.cast<U8Arr>();
                if ((int64_t)a.size() != g.n()) throw std::runtime_error("set_tombstones: need uint8[n]");
                g.set_tombstones(std::vector<uint8_t>(a.data(), a.data() + a.size()));
            },
            py::arg("dead"), "uint8[n] tombstones (1 = deleted; search expands but never returns them) or None")
        .def("tombstones", [](const FlatGraph& g) { return to_np<uint8_t>(g.tombstones()); })
        .def("to_csr",
             [](const FlatGraph& g) {
                 const int64_t n = g.n();
                 py::array_t<int64_t> indptr(n + 1);
                 int64_t* ip = indptr.mutable_data();
                 ip[0] = 0;
                 for (int64_t u = 0; u < n; ++u) ip[u + 1] = ip[u] + (g.is_present(u) ? g.degree(u) : 0);
                 py::array_t<int32_t> indices(ip[n]);
                 int32_t* ix = indices.mutable_data();
                 for (int64_t u = 0; u < n; ++u)
                     if (g.is_present(u)) std::copy(g.nbrs(u), g.nbrs(u) + g.degree(u), ix + ip[u]);
                 return py::make_tuple(indptr, indices);
             },
             "CSR over all n ids (absent nodes have empty rows): (indptr int64[n+1], indices int32)")
        .def_static(
            "from_csr",
            [](std::shared_ptr<Space> sp, py::array_t<int64_t, py::array::c_style | py::array::forcecast> indptr,
               py::array_t<int32_t, py::array::c_style | py::array::forcecast> indices,
               py::array_t<uint8_t, py::array::c_style | py::array::forcecast> present,
               py::array_t<int64_t, py::array::c_style | py::array::forcecast> entries, int R, float alpha,
               bool keep_pruned) {
                auto g = std::make_unique<FlatGraph>(sp, R, alpha, keep_pruned);
                const int64_t n = g->n();
                if (indptr.size() != n + 1 || present.size() != n) throw std::invalid_argument("from_csr: bad sizes");
                const int64_t* ip = indptr.data();
                const int32_t* ix = indices.data();
                const uint8_t* pr = present.data();
                for (int64_t u = 0; u < n; ++u)
                    if (pr[u]) g->set_neighbors(u, ix + ip[u], (int)(ip[u + 1] - ip[u]));
                g->set_entries(to_i32(entries));
                return g;
            },
            py::arg("space"), py::arg("indptr"), py::arg("indices"), py::arg("present"), py::arg("entries"),
            py::arg("R") = 32, py::arg("alpha") = 1.2f, py::arg("keep_pruned") = false)
        .def(
            "search",
            [](const FlatGraph& g, py::array_t<float, py::array::c_style | py::array::forcecast> q, int ef, py::object k,
               py::object entries) {
                NativeQuery nq;
                const void* qp = native_query(nq, *g.space(), q);
                Entries e = get_entries(entries);
                int kk = k.is_none() ? 0 : k.cast<int>();
                SearchResult r = g.search(qp, ef, kk, e.given ? e.v.data() : nullptr, (int)e.v.size(), false);
                return py::make_tuple(ids_i64(r.ids), to_np<float>(r.dists));
            },
            py::arg("q"), py::arg("ef"), py::arg("k") = py::none(), py::arg("entries") = py::none(),
            "Beam search; returns (ids int64, dists float32) ascending, the top-ef or first k")
        .def(
            "search_visited",
            [](const FlatGraph& g, py::array_t<float, py::array::c_style | py::array::forcecast> q, int ef,
               py::object entries) {
                NativeQuery nq;
                const void* qp = native_query(nq, *g.space(), q);
                Entries e = get_entries(entries);
                SearchResult r = g.search(qp, ef, 0, e.given ? e.v.data() : nullptr, (int)e.v.size(), true);
                return py::make_tuple(ids_i64(r.ids), to_np<float>(r.dists), ids_i64(r.vis_ids), to_np<float>(r.vis_d));
            },
            py::arg("q"), py::arg("ef"), py::arg("entries") = py::none(),
            "Like search(k=None) but also returns every visited (id, dist)")
        .def(
            "search_batch",
            [](const FlatGraph& g, py::array_t<float, py::array::c_style | py::array::forcecast> Q, int ef, int k,
               py::object entries, int threads) {
                if (Q.ndim() != 2 || (size_t)Q.shape(1) != g.space()->d()) throw std::invalid_argument("Q must be (nq, d)");
                const int64_t nq = Q.shape(0);
                Entries e = get_entries(entries);
                const int32_t* ep = e.given ? e.v.data() : nullptr;
                const int ne = (int)e.v.size();
                py::array_t<int64_t> ids({nq, (int64_t)k});
                py::array_t<float> dists({nq, (int64_t)k});
                py::array_t<int64_t> dcs(nq), ns(nq);
                int64_t* idp = ids.mutable_data();
                float* dp = dists.mutable_data();
                int64_t* cp = dcs.mutable_data();
                int64_t* np_ = ns.mutable_data();
                const float* qp = Q.data();
                const size_t d = g.space()->d();
                const Space& sp = *g.space();
                {
                    py::gil_scoped_release rel;
                    if (threads < 1) threads = 1;
#pragma omp parallel num_threads(threads)
                    {
                    NativeQuery nqb;
#pragma omp for schedule(dynamic, 16)
                    for (int64_t i = 0; i < nq; ++i) {
                        int t = omp_get_thread_num();
                        const void* qn = nqb.get(sp, qp + i * d);
                        uint64_t c0 = sp.dcs_thread(t);
                        auto t0 = std::chrono::steady_clock::now();
                        SearchResult r = g.search(qn, ef, k, ep, ne, false);
                        auto t1 = std::chrono::steady_clock::now();
                        cp[i] = (int64_t)(sp.dcs_thread(t) - c0);
                        np_[i] = std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
                        for (int j = 0; j < k; ++j) {
                            idp[i * k + j] = j < (int)r.ids.size() ? r.ids[j] : -1;
                            dp[i * k + j] = j < (int)r.dists.size() ? r.dists[j] : INFINITY;
                        }
                    }
                    }
                }
                return py::make_tuple(ids, dists, dcs, ns);
            },
            py::arg("Q"), py::arg("ef"), py::arg("k"), py::arg("entries") = py::none(), py::arg("threads") = 1,
            "Search every row of Q with max(ef,k) handled by the caller; returns (ids int64[nq,k], dists, dcs int64[nq], ns int64[nq])")
        .def(
            "prune",
            [](const FlatGraph& g, int64_t u, py::array_t<int64_t, py::array::c_style | py::array::forcecast> cids,
               py::array_t<float, py::array::c_style | py::array::forcecast> cds) {
                std::vector<int32_t> c = to_i32(cids);
                if ((size_t)cds.size() != c.size()) throw std::invalid_argument("prune: size mismatch");
                std::vector<IdDist> sel = g.prune(u, c.data(), cds.data(), (int64_t)c.size());
                std::vector<int32_t> ids(sel.size());
                for (size_t i = 0; i < sel.size(); ++i) ids[i] = sel[i].id;
                return ids_i64(ids);
            },
            py::arg("u"), py::arg("cand_ids"), py::arg("cand_d"))
        .def("insert", &FlatGraph::insert, py::arg("u"), py::arg("ef_c"), py::call_guard<py::gil_scoped_release>())
        .def(
            "cross_frac",
            [](const FlatGraph& g, py::array_t<int16_t, py::array::c_style | py::array::forcecast> label) {
                // fraction of out-neighbours whose label differs from the node's label; NaN for absent/deg 0
                const int64_t n = g.n();
                if (label.size() != n) throw std::invalid_argument("label must have size n");
                const int16_t* lb = label.data();
                py::array_t<float> out(n);
                float* o = out.mutable_data();
                for (int64_t u = 0; u < n; ++u) {
                    if (!g.is_present(u) || g.degree(u) == 0) { o[u] = NAN; continue; }
                    int c = 0;
                    for (int i = 0; i < g.degree(u); ++i) c += lb[g.nbrs(u)[i]] != lb[u];
                    o[u] = (float)c / (float)g.degree(u);
                }
                return out;
            },
            py::arg("label"));

    // ---- operators ----
    m.def(
        "consolidate",
        [](FlatGraph& g, U8Arr dead, const std::string& policy, int threads) {
            if ((int64_t)dead.size() != g.n()) throw std::runtime_error("consolidate: need uint8[n]");
            ConsolidateStats st;
            {
                py::gil_scoped_release rel;
                st = consolidate(g, dead.data(), policy, threads);
            }
            py::dict d;
            d["dcs"] = st.dcs;
            d["n_dead"] = st.n_dead;
            d["n_affected"] = st.n_affected;
            d["n_isolated"] = st.n_isolated;
            d["entry_reset"] = st.entry_reset;
            return d;
        },
        py::arg("g"), py::arg("dead"), py::arg("policy") = "fresh", py::arg("threads") = 1,
        "remove dead vertices and repair their in-neighbours in place: 'fresh' (FreshDiskANN Alg. 4) or 'drop'");
    m.def("union_graphs", &union_graphs, py::arg("gA"), py::arg("gB"), "concatenate adjacency, entries = A's + B's");
    m.def(
        "insert_merge",
        [](const FlatGraph& gA, py::array_t<int64_t, py::array::c_style | py::array::forcecast> B_ids, int ef_c,
           uint64_t seed, int threads, int batch) {
            std::vector<int32_t> b = to_i32(B_ids);
            py::gil_scoped_release rel;
            return insert_merge(gA, b, ef_c, seed, threads, batch);
        },
        py::arg("gA"), py::arg("B_ids"), py::arg("ef_c"), py::arg("seed") = 0, py::arg("threads") = 1,
        py::arg("batch") = 1024,
        "copy gA and insert B_ids in a seeded (mt19937_64) permutation; threads>1 = batched parallel insertion "
        "(batches of `batch` points, per-node locks; threads=1 reproduces the sequential result exactly)");
    m.def(
        "insert_merge_inplace",
        [](FlatGraph& gA, py::array_t<int64_t, py::array::c_style | py::array::forcecast> B_ids, int ef_c, uint64_t seed,
           int threads, int batch) {
            std::vector<int32_t> b = to_i32(B_ids);
            py::gil_scoped_release rel;
            insert_merge_inplace(gA, b, ef_c, seed, threads, batch);
        },
        py::arg("gA"), py::arg("B_ids"), py::arg("ef_c"), py::arg("seed") = 0, py::arg("threads") = 1, py::arg("batch") = 1024,
        "insert_merge into gA itself (no copy of the base graph); same result as insert_merge for the same arguments");
    m.def(
        "stitch_by_search",
        [](FlatGraph& g, py::array_t<int64_t, py::array::c_style | py::array::forcecast> nodes, const FlatGraph& other,
           int ef_s, bool reverse) {
            std::vector<int32_t> v = to_i32(nodes);
            py::gil_scoped_release rel;
            stitch_by_search(g, v, other, ef_s, reverse);
        },
        py::arg("g"), py::arg("nodes"), py::arg("other"), py::arg("ef_s"), py::arg("reverse") = true);
    m.def(
        "refill_lists",
        [](FlatGraph& g, py::array_t<int64_t, py::array::c_style | py::array::forcecast> nodes,
           py::array_t<uint8_t, py::array::c_style | py::array::forcecast> keep,
           py::array_t<int32_t, py::array::c_style | py::array::forcecast> cand, py::object cd, py::object target_deg,
           bool prune, int cls, int threads) {
            std::vector<int32_t> v = to_i32(nodes);
            if (cand.ndim() != 2 || cand.shape(0) != (py::ssize_t)v.size()) throw std::invalid_argument("cand must be (m, K)");
            const int K = (int)cand.shape(1);
            py::array_t<float, py::array::c_style | py::array::forcecast> cda;
            const float* cdp = nullptr;
            if (!cd.is_none()) {
                cda = cd.cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
                if (cda.size() != cand.size()) throw std::invalid_argument("cd must match cand");
                cdp = cda.data();
            }
            py::array_t<int32_t, py::array::c_style | py::array::forcecast> tda;
            const int32_t* tdp = nullptr;
            if (!target_deg.is_none()) {
                tda = target_deg.cast<py::array_t<int32_t, py::array::c_style | py::array::forcecast>>();
                if (tda.size() != (py::ssize_t)v.size()) throw std::invalid_argument("target_deg must have m entries");
                tdp = tda.data();
            }
            py::gil_scoped_release rel;
            return refill_lists(g, v, keep.data(), (int64_t)keep.size(), cand.data(), cdp, K, tdp, prune, cls, threads);
        },
        py::arg("g"), py::arg("nodes"), py::arg("keep"), py::arg("cand"), py::arg("cand_d") = py::none(),
        py::arg("target_deg") = py::none(), py::arg("prune") = true, py::arg("cls") = (int)PV_INTERVENTION,
        py::arg("threads") = 1,
        "intervention: keep the slots of each node with keep[csr slot]=1 and refill from cand (m, K): alpha-RNG greedy "
        "over ascending cand_d against all selected (prune=True), or append in order up to target_deg (prune=False). "
        "Returns dcs.");
    m.def(
        "reverse_adjacency",
        [](const FlatGraph& g, int threads) {
            ReverseAdj r;
            {
                py::gil_scoped_release rel;
                r = reverse_adjacency(g, threads);
            }
            return py::make_tuple(to_np<int64_t>(r.indptr), to_np<int32_t>(r.indices));
        },
        py::arg("g"), py::arg("threads") = 1, "CSR of in-neighbours: (indptr int64[n+1], indices int32)");
    auto closure = [](FlatGraph& g, py::array_t<int8_t, py::array::c_style | py::array::forcecast> side_of,
                      py::array_t<int64_t, py::array::c_style | py::array::forcecast> seeds, const FlatGraph& gA,
                      const FlatGraph& gB, int ef_s, int refine_passes, bool verbose, int threads, int prop_beam, int cover) {
        if (side_of.size() != g.n()) throw std::invalid_argument("side_of must have size n");
        std::vector<int32_t> s = to_i32(seeds);
        const int8_t* sp = side_of.data();
        py::gil_scoped_release rel;
        return closure_merge_batched(g, sp, s, gA, gB, ef_s, refine_passes, verbose, threads, prop_beam, cover);
    };
    m.def(
        "closure_merge_batched",
        [closure](FlatGraph& g, py::array_t<int8_t, py::array::c_style | py::array::forcecast> side_of,
                  py::array_t<int64_t, py::array::c_style | py::array::forcecast> seeds, const FlatGraph& gA,
                  const FlatGraph& gB, int ef_s, int refine_passes, bool verbose, int threads) {
            return closure(g, side_of, seeds, gA, gB, ef_s, refine_passes, verbose, threads, 0, 0).dcs;
        },
        py::arg("g"), py::arg("side_of"), py::arg("seeds"), py::arg("gA"), py::arg("gB"), py::arg("ef_s"),
        py::arg("refine_passes") = 0, py::arg("verbose") = false, py::arg("threads") = 1,
        "Seed-and-propagate closure merge of the union graph g (mvi/batch.py). Returns dcs spent. threads > 1: seed "
        "searches, candidate collection, the batched prune, receiver-grouped reverse delivery and the reverse adjacency "
        "run in parallel; the result is identical to threads=1 (same adjacency, same dcs).");
    m.def(
        "closure_merge_batched_stats",
        [closure](FlatGraph& g, py::array_t<int8_t, py::array::c_style | py::array::forcecast> side_of,
                  py::array_t<int64_t, py::array::c_style | py::array::forcecast> seeds, const FlatGraph& gA,
                  const FlatGraph& gB, int ef_s, int refine_passes, bool verbose, int threads, int prop_beam, int cover) {
            ClosureStats st = closure(g, side_of, seeds, gA, gB, ef_s, refine_passes, verbose, threads, prop_beam, cover);
            py::dict d;
            d["dcs"] = st.dcs;
            d["n_seeds"] = st.n_seeds;
            d["n_rounds"] = st.n_rounds;
            d["n_fallback"] = st.n_fallback;
            d["n_cross_after_seeds"] = st.n_cross_after_seeds;
            py::list rl;
            for (auto& x : st.round_log) rl.append(py::make_tuple(x[0], x[1], x[2], x[3]));
            d["round_log"] = rl;   // (round, stitched, dcs, ns) per propagation round
            return d;
        },
        py::arg("g"), py::arg("side_of"), py::arg("seeds"), py::arg("gA"), py::arg("gB"), py::arg("ef_s"),
        py::arg("refine_passes") = 0, py::arg("verbose") = false, py::arg("threads") = 1, py::arg("prop_beam") = 0, py::arg("cover") = 0,
        "Same as closure_merge_batched, returns a dict of stats. prop_beam > 0: closure_search (propagation candidates "
        "from a width-prop_beam search of the other side entered at the closure-hop set)");

    // ---- hnswlib baseline ----
    auto hnsw_out = [](HnswSearchOut& o, int64_t nq, int k, bool ex) -> py::tuple {
        py::array_t<int64_t> ids({nq, (int64_t)k});
        py::array_t<float> dists({nq, (int64_t)k});
        std::copy(o.ids.begin(), o.ids.end(), ids.mutable_data());
        std::copy(o.dists.begin(), o.dists.end(), dists.mutable_data());
        if (!ex) return py::make_tuple(ids, dists, to_np<int64_t>(o.dcs), to_np<int64_t>(o.ns));
        return py::make_tuple(ids, dists, to_np<int64_t>(o.dcs), to_np<int64_t>(o.ns), to_np<int64_t>(o.hops),
                              to_np<int64_t>(o.list_dcs));
    };
    auto hnsw_search = [hnsw_out](const HnswIndex& h, py::array_t<float, py::array::c_style | py::array::forcecast> Q,
                                  int ef, int k, py::object entries, int threads, bool ex) {
        if (Q.ndim() != 2 || (size_t)Q.shape(1) != h.space()->d()) throw std::invalid_argument("Q must be (nq, d)");
        const int64_t nq = Q.shape(0);
        Entries e = get_entries(entries);
        HnswSearchOut o;
        {
            py::gil_scoped_release rel;
            o = h.search_batch(Q.data(), nq, ef, k, e.given ? e.v.data() : nullptr, (int)e.v.size(), threads);
        }
        return hnsw_out(o, nq, k, ex);
    };
    py::class_<HnswIndex>(m, "HnswIndex")
        .def(py::init<std::shared_ptr<Space>, int, int, int64_t, uint64_t, const std::string&, bool>(), py::arg("space"),
             py::arg("M") = 16, py::arg("ef_construction") = 100, py::arg("max_elements") = 0, py::arg("seed") = 100,
             py::arg("kernel") = "hnswlib", py::arg("external_storage") = false,
             "hnswlib HierarchicalNSW over the Space's matrix (labels = global ids); max_elements<=0 -> space.n; "
             "kernel 'hnswlib' (its own L2 kernel, float32 only) or 'mb' (the harness kernel; uint8/int8 Spaces always "
             "use the harness kernel). external_storage=True: hnswlib stores links only and reads vectors from the "
             "Space (8 B/element instead of d*bytes). Distances are counted exactly.")
        .def_static("load", &HnswIndex::load, py::arg("space"), py::arg("path"), py::arg("kernel") = "hnswlib",
                    py::arg("external_storage") = false, "load with the same kernel/external_storage (and Space) as saved")
        .def_property_readonly("external_storage", &HnswIndex::external_storage)
        .def("save", &HnswIndex::save, py::arg("path"))
        .def(
            "add_items",
            [](HnswIndex& h, py::array_t<int64_t, py::array::c_style | py::array::forcecast> ids, int threads,
               bool replace_deleted) {
                std::vector<int32_t> v = to_i32(ids);
                py::gil_scoped_release rel;
                return h.add_items(v, threads, replace_deleted);
            },
            py::arg("ids"), py::arg("threads") = 1, py::arg("replace_deleted") = false,
            "insert global ids (in the given order; parallel with threads>1) into the existing index = the "
            "insert-into-larger merge (Lucene/hnswlib semantics). Returns dcs spent.")
        .def(
            "search_batch",
            [hnsw_search](const HnswIndex& h, py::array_t<float, py::array::c_style | py::array::forcecast> Q, int ef,
                          int k, py::object entries, int threads) { return hnsw_search(h, Q, ef, k, entries, threads, false); },
            py::arg("Q"), py::arg("ef"), py::arg("k"), py::arg("entries") = py::none(), py::arg("threads") = 1,
            "(ids int64[nq,k], dists, dcs int64[nq], ns int64[nq]); entries=None -> hnswlib's hierarchy search, "
            "entries=[label] -> layer-0 search from that node (common-entry policy)")
        .def(
            "search_batch_ex",
            [hnsw_search](const HnswIndex& h, py::array_t<float, py::array::c_style | py::array::forcecast> Q, int ef,
                          int k, py::object entries, int threads) { return hnsw_search(h, Q, ef, k, entries, threads, true); },
            py::arg("Q"), py::arg("ef"), py::arg("k"), py::arg("entries") = py::none(), py::arg("threads") = 1,
            "as search_batch plus hnswlib's own per-query metric_hops and metric_distance_computations "
            "(list sizes scanned); those two are -1 per query when threads > 1 (use metrics() totals)")
        .def_property_readonly("space", &HnswIndex::space)
        .def_property_readonly("M", &HnswIndex::M)
        .def_property_readonly("ef_construction", &HnswIndex::ef_construction)
        .def_property_readonly("n", &HnswIndex::n)
        .def_property_readonly("max_elements", &HnswIndex::max_elements)
        .def("n_nodes", &HnswIndex::n_nodes)
        .def("n_edges", &HnswIndex::n_edges, "layer-0 edges")
        .def("degrees", [](const HnswIndex& h) { return to_np<int32_t>(h.degrees()); }, "layer-0 out-degree int32[n], 0 absent")
        .def("present", [](const HnswIndex& h) { return to_np<uint8_t>(h.present()); })
        .def("levels", [](const HnswIndex& h) { return to_np<int32_t>(h.levels()); }, "element level int32[n], -1 absent")
        .def("max_level", &HnswIndex::max_level)
        .def("entry_point", &HnswIndex::entry_point, "label of hnswlib's entry point (top-level node), -1 if empty")
        .def("neighbors", [](const HnswIndex& h, int64_t u) { return ids_i64(h.neighbors(u)); }, py::arg("u"),
             "layer-0 out-neighbour labels of global id u (empty if absent)")
        .def("in_degrees", [](const HnswIndex& h) {
                 std::vector<int32_t> v;
                 { py::gil_scoped_release rel; v = h.in_degrees(); }
                 return to_np<int32_t>(v);
             }, "int32[n] layer-0 in-degree over global ids (no CSR)")
        .def("to_csr",
             [](const HnswIndex& h) {
                 std::vector<int64_t> ip;
                 std::vector<int32_t> ix;
                 h.to_csr(ip, ix);
                 return py::make_tuple(to_np<int64_t>(ip), to_np<int32_t>(ix));
             },
             "layer-0 CSR over all n ids: (indptr int64[n+1], indices int32)")
        .def("metrics",
             [](const HnswIndex& h) {
                 py::dict d;
                 d["hops"] = h.metric_hops();
                 d["list_dcs"] = h.metric_list_dcs();
                 return d;
             },
             "hnswlib's cumulative metric_hops / metric_distance_computations (per-index atomics)")
        .def("reset_metrics", &HnswIndex::reset_metrics)
        .def("enable_replace_deleted", &HnswIndex::enable_replace_deleted)
        .def(
            "mark_deleted",
            [](HnswIndex& h, py::array_t<int64_t, py::array::c_style | py::array::forcecast> ids) {
                std::vector<int32_t> v = to_i32(ids);
                h.mark_deleted(v);
            },
            py::arg("labels"))
        .def("n_deleted", &HnswIndex::n_deleted)
        .def_static(
            "lucene_merge",
            [](const HnswIndex& base, U8Arr dead, py::array_t<int64_t, py::array::c_style | py::array::forcecast> reinsert,
               int threads, uint64_t seed, double keep_factor, double floor_factor, py::object join, int join_ef,
               double degree_floor) {
                const HnswIndex* jp = join.is_none() ? nullptr : join.cast<const HnswIndex*>();
                std::vector<uint8_t> dv(dead.data(), dead.data() + dead.size());
                std::vector<int32_t> ri = to_i32(reinsert);
                HnswIndex::LuceneStats st;
                std::unique_ptr<HnswIndex> out;
                {
                    py::gil_scoped_release rel;
                    out = HnswIndex::lucene_merge(base, dv, ri, threads, seed, st, keep_factor, floor_factor, jp, join_ef,
                                                  degree_floor);
                }
                py::dict d;
                d["base_live"] = st.base_live;
                d["base_dead"] = st.base_dead;
                d["reinserted"] = st.reinserted;
                py::list fl;
                for (int i = 0; i < 8; ++i) fl.append(st.flagged[i]);
                d["flagged_by_level"] = fl;
                d["isolated"] = st.isolated;
                d["dcs_repair"] = st.dcs_repair;
                d["dcs_reinsert"] = st.dcs_reinsert;
                d["copy_s"] = st.copy_s;
                d["repair_s"] = st.repair_s;
                d["reinsert_s"] = st.reinsert_s;
                d["joined"] = st.joined;
                d["join_set"] = st.join_set;
                d["dcs_join_set"] = st.dcs_join_set;
                d["dcs_join_rest"] = st.dcs_join_rest;
                d["join_s"] = st.join_s;
                d["join_concurrent"] = st.join_concurrent;
                d["join_ef"] = st.join_ef;
                if (degree_floor > 0) {   // E5 keys only when the floor is on (default JSONs unchanged)
                    py::list ffl, fba;
                    for (int i = 0; i < 8; ++i) {
                        ffl.append(st.floor_flagged[i]);
                        fba.append(st.floor_below_after[i]);
                    }
                    d["degree_floor"] = st.degree_floor;
                    d["floor_flagged_by_level"] = ffl;
                    d["floor_below_after_by_level"] = fba;
                    d["floor_isolated"] = st.floor_isolated;
                    d["dcs_floor"] = st.dcs_floor;
                    d["floor_s"] = st.floor_s;
                    d["floor_deg0_before"] = st.floor_deg0_before;
                    d["floor_deg0_after"] = st.floor_deg0_after;
                }
                return py::make_tuple(std::move(out), d);
            },
            py::arg("base"), py::arg("dead"), py::arg("reinsert"), py::arg("threads") = 1, py::arg("seed") = 100,
            py::arg("keep_factor") = 0.85, py::arg("floor_factor") = 0.5, py::arg("join") = py::none(), py::arg("join_ef") = 0,
            py::arg("degree_floor") = 0.0,
            "Lucene's merge rule on hnswlib graphs: copy base minus dead labels, repair flagged nodes, "
            "insert `reinsert`. Returns (index, stats).");
    m.def("hnsw_kernel_ns", &hnsw_kernel_ns, py::arg("index"), py::arg("iters") = 20000000, py::arg("kind") = 0, py::arg("range") = 0,
          py::call_guard<py::gil_scoped_release>(),
          "calibration: ns per distance over random point pairs (from the first `range` points, 0 = all); kind 0 = hnswlib kernel pointer, 1 = counting wrapper, 2 = inline mb::l2sq");
    m.def(
        "search_separate",
        [hnsw_out](py::array_t<float, py::array::c_style | py::array::forcecast> Q, int ef, int k, py::list indexes,
                   int threads) {
            std::vector<const HnswIndex*> idx;
            for (py::handle o : indexes) idx.push_back(o.cast<const HnswIndex*>());
            if (idx.empty()) throw std::invalid_argument("search_separate: no indexes");
            if (Q.ndim() != 2 || (size_t)Q.shape(1) != idx[0]->space()->d()) throw std::invalid_argument("Q must be (nq, d)");
            const int64_t nq = Q.shape(0);
            HnswSearchOut o;
            {
                py::gil_scoped_release rel;
                o = search_separate(Q.data(), nq, ef, k, idx, threads);
            }
            return hnsw_out(o, nq, k, false);
        },
        py::arg("Q"), py::arg("ef"), py::arg("k"), py::arg("indexes"), py::arg("threads") = 1,
        "search every HnswIndex from its own hierarchy and merge the top-k by distance (the "
        "'separate segments, no merge' baseline); dcs = sum over indexes");
    // E4: shared-threshold multi-segment search (hnsw_wrap.h search_separate_shared; semantics in hnsw_wrap.cpp)
    m.attr("has_shared_bound") = true;
    m.def(
        "search_separate_shared",
        [hnsw_out](py::array_t<float, py::array::c_style | py::array::forcecast> Q, int ef, int k, py::list indexes,
                   int threads, int shared_k, double greediness, bool size_desc, const std::string& sync) {
            std::vector<const HnswIndex*> idx;
            for (py::handle o : indexes) idx.push_back(o.cast<const HnswIndex*>());
            if (idx.empty()) throw std::invalid_argument("search_separate_shared: no indexes");
            if (sync != "live" && sync != "lucene") throw std::invalid_argument("search_separate_shared: sync = live | lucene");
            if (Q.ndim() != 2 || (size_t)Q.shape(1) != idx[0]->space()->d()) throw std::invalid_argument("Q must be (nq, d)");
            const int64_t nq = Q.shape(0);
            HnswSearchOut o;
            {
                py::gil_scoped_release rel;
                o = search_separate_shared(Q.data(), nq, ef, k, idx, threads, shared_k, greediness, size_desc, nullptr,
                                           sync == "lucene" ? 1 : 0);
            }
            return hnsw_out(o, nq, k, false);
        },
        py::arg("Q"), py::arg("ef"), py::arg("k"), py::arg("indexes"), py::arg("threads") = 1, py::arg("shared_k") = 0,
        py::arg("greediness") = -1.0, py::arg("size_desc") = true, py::arg("sync") = "live",
        "shared-threshold multi-segment search (E4): indexes searched sequentially (size_desc: largest live count first), "
        "each layer-0 search bounded by one global heap of the best shared_k (0 = ef) results so far; greediness < 0 = "
        "plain shared bound, 0..1 = Lucene MultiLeafKnnCollector formula; sync = 'live' (bound read after every node) or "
        "'lucene' (Lucene 9.10-10.2 periodic synchronisation, needs 0 <= greediness <= 1). Returns (ids, dists, dcs, ns)");
    // E4b: Lucene >= 10.3 optimistic multi-segment search (hnsw_wrap.cpp search_separate_optimistic)
    m.attr("has_optimistic") = true;
    m.def(
        "search_separate_optimistic",
        [hnsw_out](py::array_t<float, py::array::c_style | py::array::forcecast> Q, int ef, int k, py::list indexes,
                   int threads, double lam, bool with_reentries) -> py::tuple {
            std::vector<const HnswIndex*> idx;
            for (py::handle o : indexes) idx.push_back(o.cast<const HnswIndex*>());
            if (idx.empty()) throw std::invalid_argument("search_separate_optimistic: no indexes");
            if (Q.ndim() != 2 || (size_t)Q.shape(1) != idx[0]->space()->d()) throw std::invalid_argument("Q must be (nq, d)");
            const int64_t nq = Q.shape(0);
            HnswSearchOut o;
            std::vector<int64_t> re;
            {
                py::gil_scoped_release rel;
                o = search_separate_optimistic(Q.data(), nq, ef, k, idx, threads, lam, &re);
            }
            py::tuple t = hnsw_out(o, nq, k, false);
            if (!with_reentries) return t;
            return py::make_tuple(t[0], t[1], t[2], t[3], to_np<int64_t>(re));
        },
        py::arg("Q"), py::arg("ef"), py::arg("k"), py::arg("indexes"), py::arg("threads") = 1, py::arg("lam") = 16.0,
        py::arg("with_reentries") = false,
        "Lucene >= 10.3 optimistic search (E4b): per-segment k_i = (int) max(1, ef p + lam sqrt(ef p (1-p))), merge to the "
        "best ef, re-enter (seeded, beam ef) every segment whose k_i-th result is within the ef-th merged distance. Returns "
        "(ids, dists, dcs, ns[, reentries])");
    m.def(
        "shared_search_order",
        [](py::list indexes, bool size_desc) {
            std::vector<const HnswIndex*> idx;
            for (py::handle o : indexes) idx.push_back(o.cast<const HnswIndex*>());
            std::vector<int32_t> order;
            if (!idx.empty()) {
                const int d = (int)idx[0]->space()->d();
                std::vector<float> q(d, 0.f);
                search_separate_shared(q.data(), 0, 10, 10, idx, 1, 0, -1.0, size_desc, &order);
            }
            py::list out;
            for (int32_t s : order) out.append(s);
            return out;
        },
        py::arg("indexes"), py::arg("size_desc") = true, "segment order search_separate_shared uses (indexes into the list)");
}
