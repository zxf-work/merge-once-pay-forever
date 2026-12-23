# bench/ — the mergebench harness

C++17 port of the prototype flat alpha-RNG graph (`mvi/graph.py`) and its merge operators
(`mvi/merge.py`, `mvi/batch.py`), exposed to Python through pybind11 as the module `mergebench`,
plus a Python driver (`bench/driver/`) for datasets, metrics and versioning. The prototype's E5 protocol
runs on top of it in `exp/eab_e5_lifecycle.py`. The lifecycle drivers used for the paper are `bench/driver/lifecycle.py`
(our operators and hnswlib), `lifecycle_del.py` (deletes, JoinPath, Closure variants), `lifecycle_ext.py` (HM, HM-port, FGIM)
and `bench/gpu/cagra_lifecycle.py` (cuVS CAGRA); each documents its options in its module docstring.

```
bench/CMakeLists.txt            cmake project (pybind11 from pip; OpenMP optional)
bench/build.sh                  out-of-tree build into bench/build/, installs the .so into bench/python/mergebench/
bench/cpp/space.h               Space: float32 / float16 / uint8 / int8-affine vectors, squared-L2, per-thread distance counters
bench/cpp/flatgraph.{h,cpp}     FlatGraph: fixed-slot adjacency, beam search, alpha-RNG prune, insert, build
bench/cpp/ops.{h,cpp}           union_graphs, insert_merge, stitch_by_search, closure_merge_batched (+ apply_batch etc.)
bench/cpp/bindings.cpp          pybind11 module mergebench._core
bench/cpp/omp_shim.h            omp_* no-op shims when OpenMP is absent
bench/cpp/rng.h                 portable seeded Fisher-Yates shuffle / sample over mt19937_64
bench/python/mergebench/        the importable package (__init__.py + built _core*.so)
bench/driver/datasets.py        fvecs/ivecs readers, faiss brute-force GT (block-wise for uint8/int8/subsets), load(src, n, nq, data_root, dtype), split
bench/driver/quantize.py        streamwise int8 affine quantisation of a float32 .fbin (-> .i8bin + .tab.npz)
bench/driver/tofp16.py          streamwise float32 .fbin -> float16 .f16bin
bench/driver/metrics.py         eval_curve (recall, dcs, µs per ef), interp_cost_at_recall, costs_at
bench/driver/version.py         harness_version() = sha256 of bench/cpp/*, machine_name()
bench/tests/test_parity.py      parity vs the prototype on siftsmall 10K (cached reference json)
exp/eab_e5_lifecycle.py         E5 protocol on the harness (JSON + optional traces)
```

## Build

Requirements: a C++17 compiler, Python ≥ 3.9 with numpy, and `cmake`, `ninja`, `pybind11` in the
Python environment (`pip install cmake ninja pybind11`; no system cmake needed). faiss is used
for exact ground truth (numpy fallback if absent).

```
# macOS (Apple clang, no libomp -> single-threaded build; `#pragma omp simd` still vectorises via -fopenmp-simd)
pip install cmake ninja pybind11
bench/build.sh

# Linux (gcc 9.4 or newer, OpenMP found automatically, -O3 -march=native)
conda activate mvi            # or any env with numpy, faiss-cpu, pybind11, cmake, ninja
PYTHON=$(which python) bench/build.sh
#   options: bench/build.sh -DMB_NATIVE=OFF   (portable binary)
```

`build.sh` picks `.venv/bin/python` if present (override with `PYTHON=...`), uses the `cmake` next
to that interpreter (override with `CMAKE=...`), configures Release into `bench/build/`, builds,
and installs `_core.cpython-*.so` into `bench/python/mergebench/`. It ends with an import check
that prints `mergebench.has_openmp` (a bool attribute; `mergebench.max_threads()` returns
`omp_get_max_threads()`, 1 without OpenMP, and `set_num_threads(t)` sets it). Rebuild after any change to `bench/cpp/`.

Import: `PYTHONPATH=bench/python python -c "import mergebench"`. The drivers and tests insert
`bench/python` into `sys.path` themselves, so they can be run from the project root without it.

## Parity test (~15 s with the cached reference)

```
python bench/tests/test_parity.py            # uses bench/tests/parity_ref_siftsmall.json
python bench/tests/test_parity.py --regen    # recompute the prototype reference (~3-4 min of pure Python)
```

siftsmall 10K, R=32, alpha=1.2, ef_c=100, 100 queries. The prototype numbers are cached in
`parity_ref_siftsmall.json` (keyed by the parameter dict; regenerated automatically if the
parameters change). Hard checks: edges within 2% and mean degree within 0.5; build dcs within 3%
(mean over seeds 0,1,2 — one seed's insertion order moves the build dcs by ±2.5% in the
prototype itself); dcs at every ef of the sweep 10..300 within 5% (build and merged graph);
union + `closure_merge_batched` on a 5K/5K split with 5% seeds: merge dcs within 10%, edges
within 2%; determinism (same seed twice → identical CSR). Informational (printed, flagged if
> 10%, never failing): the interpolated dcs@0.9/0.95/0.99 — with 100 queries the interpolation
moves by ~5% while every raw curve point is within 1.5%, and when the cheapest ef (10 = k) is
already above the target `interp_cost_at_recall` returns that point (a discontinuity). The test
also prints the sha256 of the seed-0 adjacency (indptr, indices, entries) for cross-machine
comparison: it must be identical on every machine.

## Running E5 on the harness

```
# 20K (fresh reference every round); this is the run behind results/A/cpu/e5_sift1m_n20000_S8_s0.05_r0.json
python exp/eab_e5_lifecycle.py --src sift1m --n 20000 --S 8 --seed_frac 0.05 --refine 0 \
    --data_root $DATA_ROOT --nq 500 --threads 1 --out e5_sift1m_n20000.json

# 1M; fresh references at rounds {S//2-1, S-1} by default (--fresh_every), 3 timing repeats per ef, with traces
python exp/eab_e5_lifecycle.py --src sift1m --n 1000000 --S 8 --seed_frac 0.05 --refine 0 \
    --data_root $DATA_ROOT --nq 500 --threads 16 --repeats 3 \
    --trace traces/e5_sift1m_n1000000_S8 --out e5_sift1m_n1000000.json
```

Small smoke test (sub-minute):
`python exp/eab_e5_lifecycle.py --src siftsmall --n 10000 --S 4 --nq 100 --data_root $DATA_ROOT`.

Options: `--fresh_every all|proto|none|r1,r2,...` (default `all` for n ≤ 100K, else `proto`);
`--trace DIR` writes `DIR/manifest.json` and `DIR/{closure,insert}/round_<r>/{graph.npz,
node_stats.npz, queries.npz, metrics.json}` (CSR adjacency + node_segment/node_round/entries;
degree + cross_frac; per-query dcs/ns/recall10/result ids at `--trace_ef`; the round's metrics
incl. H_r). `--threads` sets the OpenMP thread count and is recorded in the JSON; in this driver every build and
merge is sequential, and search is always single-threaded. `--no_insert` skips the
insertion baseline. Output JSON keeps the prototype keys (`n, S, seed_frac, refine, rounds[],
configs{fresh_full, sequential_closure_final, fresh_at_round<S//2-1>, sequential_insert_final},
segment_build_dcs, fresh_build_dcs`) and adds `wall_s`, per-round `merge_wall_s`, `cost_us`,
`H_r`/`H_r_us` (cost / fresh-build cost at the same live set, in dcs and µs), `insert_rounds`,
`fresh_refs`, `machine`, `threads`, `harness_version`, `args`.

Note: the prototype's `cost` / `H_r` at 20K were produced with sequential Python; wall-clock
fields are only comparable between harness runs on the same machine.

## Data structures

* `Space(X)`: holds a pointer into the numpy float32 (n, d) array (kept alive by the wrapper; a
  copy is made only if the input is not C-contiguous float32). `dist`/`dist_q` are counted in a
  per-thread, cache-line-padded counter array (`MB_MAX_THREADS = 256`); `dcs()` sums, `reset()`
  clears. Distance kernel: plain loop with `#pragma omp simd` (`-O3 -march=native` on Linux).
* `FlatGraph(space, R, alpha, keep_pruned=False)`: `adj int32[n*R]` (-1 padded), `deg int32[n]`,
  `present uint8[n]`, `entries`. Global ids over the whole matrix; `union_graphs` copies rows.
  Per-thread search visit set: one `thread_local` bitset over n plus a touched list (n/8 bytes per
  thread, shared by every graph in the process, cleared in O(visited) after each search), or
  uint32 epoch tags (`mb.set_visit_mode('tags')`, 4n bytes per thread). Striped per-node locks
  (65,536 `std::mutex`, allocated on the first parallel insert) guard neighbour-list reads/writes
  while a parallel build / insert_merge runs.
* `search(q, ef, k, entries)`: the prototype's beam search (min-heap of candidates, max-heap of
  the best ef, stop when the closest candidate is farther than the worst of a full top list;
  neighbours evaluated in a batch skipping visited). `search_visited` also returns the visited
  list; `search_batch(Q, ef, k, entries, threads)` returns ids, dists, per-query dcs and ns
  (used by `metrics.eval_curve`).
* `prune(u, ids, d)`: sort by distance; keep c iff `d(c,u) < alpha*d(c,s)` for every selected s;
  one batched `d(c, sel)` per candidate, all |sel| distances computed and counted (no early
  exit, so counts equal work); stop at R; `keep_pruned` backfills (off by default).
* `insert(u, ef_c)`: search from the current entries, candidates = the top-ef results (not the
  visited set), prune, set, then `add_reverse_edges` (append if degree < R, else re-prune v over
  list ∪ {u} with freshly computed, counted distances).
* `build(ids, ef_c, seed, entry, threads=1, batch=1024)`: `std::mt19937_64(seed)` + portable shuffle, medoid first,
  insertion by `insert_many` (sequential with threads=1, batched parallel otherwise, see "Scale" below), `entries = [first]`.
* Operators: `union_graphs`, `insert_merge(gA, B_ids, ef_c, seed, threads=1, batch=1024)`, `stitch_by_search(g, nodes,
  other, ef_s, reverse)`, `closure_merge_batched(g, side_of, seeds, gA, gB, ef_s, refine_passes,
  verbose)` (returns dcs; `closure_merge_batched_stats` returns a dict with dcs, n_seeds,
  n_rounds, n_fallback, n_cross_after_seeds). `apply_batch` prunes each node once over own ∪
  candidates with distances recomputed once, then delivers pending reverse edges (receiver
  appended if ≤ R else re-pruned); `has_cross` bookkeeping, closure rounds (frontier = out- and
  in-neighbours that have cross edges, candidates = their cross-side out-neighbours, hops=1),
  fallback searches for leftovers and refine passes exactly as `mvi/batch.py`.

## Known deviations from the prototype

1. **RNG.** Build / insert_merge permutations and the medoid sample use `std::mt19937_64(seed)`
   (output fully specified by the standard) with the harness's own Fisher–Yates shuffle and
   partial-shuffle sample (`bench/cpp/rng.h`), bounded integers = `mt19937_64() % n` (plain
   modulo, bias < n/2^64). `std::shuffle`/`std::sample` were dropped because they are
   implementation-defined and gave different graphs on libstdc++ and libc++. Same seed →
   bit-identical graph on every machine, but not the prototype's graph (numpy's
   `default_rng(seed).permutation`). Effects: build dcs of one
   seed differ by up to ±3% from the prototype's seed (that is the prototype's own seed-to-seed
   spread); curves agree within noise. The E5 driver's segment split and seed draws use numpy's
   `default_rng(5)` in the prototype's order, so segments and seeds are identical to the prototype's.
2. **Entry point.** `entry='medoid'` (default) is the point nearest to the mean of *all* ids
   (one O(n·d) pass, not counted). The prototype uses the mean of a 5000-point sample when
   n > 5000 (`entry='medoid_sample'` reproduces that), which at 10K picks the exact medoid only
   half of the time. This matters: on siftsmall 10K the sampled entry the harness drew first
   (5% farther from the mean than the exact medoid) cost +20% dcs at ef=10 and +7% at ef=100
   on the same graph. The prototype's cached 10K/20K numbers happen to use the exact medoid at
   10K (parity therefore passes with the exact medoid) and a sampled one at 20K.
3. **Distance arithmetic.** Direct `sum((a-b)^2)` in float32 instead of the prototype's
   `|a|^2 - 2ab + |b|^2` (float32 expansion); differences are float rounding only. `prune` sorts
   candidates with a stable sort by distance (ties broken by input order, i.e. by id after
   `np.unique`-style deduplication in the batch operators).
4. **Counting.** Identical to the prototype everywhere (verified: on the same adjacency, search
   returns identical ids and identical dcs; prune identical). `search_batch` additionally
   records per-query dcs/ns.
5. **Not ported:** `stitch_by_closure` and query-driven stitching.

## Entry policy for H_r (`--eval_entries {own,medoid,both}`, default both)
Every graph over the live set L_r is also searched from a single common entry, the exact medoid of
L_r (`*_medoid` keys, `H_r_medoid`). Use `H_r_medoid` for lifecycle comparisons: a sampled or
segment-local entry alone moves dcs@recall by 20–35% at 20K.

## Lifecycle driver, histories, hnswlib baselines, trace v2

```
bench/third_party/hnswlib/      hnswlib 0.8.0 headers + LICENSE (Apache-2.0), placed there by third_party/fetch_third_party.sh
                                (not in the repository; not part of harness_version)
bench/cpp/hnsw_wrap.{h,cpp}     HnswIndex over the same Space (labels = global ids), exact dcs counting
bench/driver/histories.py       orders (random/local20/shift4), segments, schedules
bench/driver/traces.py          TraceWriter (trace_version 2) + read_trace; region_of k-means
bench/driver/lifecycle.py       operator x history x dataset runner (CLI: python -m bench.driver.lifecycle)
bench/tests/test_histories.py   final-set identity + event counts for R in {2,5,10,20,40}, all schedules
```

**hnswlib wrapper.** `mb.HnswIndex(space, M=16, ef_construction=100, max_elements=0, seed=100,
kernel='hnswlib'|'mb')`; `add_items(ids, threads)` (parallel insert, grows the index; returns dcs),
`search_batch(Q, ef, k, entries=None, threads=1)` -> `(ids, dists, dcs, ns)` exactly like
`FlatGraph.search_batch` (so `metrics.eval_curve` works unchanged), `search_batch_ex` adds hnswlib's own
per-query `metric_hops` / `metric_distance_computations` (list sizes scanned; collected with
`collect_metrics=true` on layer 0; per query only when `threads==1`, totals via `metrics()`),
`n_edges/degrees/present/levels/to_csr` (layer 0), `entry_point()`, `save/load`. Distances are counted
by wrapping the index's distance function with a thread-local counter, so `dcs` = actual distance
evaluations, comparable to the FlatGraph counts, also with `threads>1`. `entries=None` is hnswlib's
own search (greedy descent through the hierarchy then layer 0); `entries=[label]` is a layer-0 beam
search from that node (the common-entry policy). **Finding:** hnswlib's layer 0 alone is poorly
navigable from a fixed node (siftsmall 10K, ef=100: recall 0.68 from the medoid or even from its own
entry-point label vs 0.998 through the hierarchy; the flat graph gives 1.000 from any entry), so for
HNSW the production number is `H_r` (own entries) and `H_r_medoid` compares layer-0 graphs only.
`mb.search_separate(Q, ef, k, [idx...])` searches several indexes and merges the top-k ("separate
segments, no merge"). Insert-into-larger (Lucene `MergingHnswGraphBuilder` / hnswlib `addItems`)
is just `add_items` on the existing index.

**Histories.** L = R+1 leaf segments (consecutive chunks of the ingestion order); every schedule
produces exactly R two-input merge events and ends with one graph over the whole prefix:
`sequential` (acc + seg_i), `tiered` (fanout-2 binary carry + final smallest-first cascade),
`leveled` (ratio 10: L1 accumulates sequentially, flushed into L2 every 10 segments; identical to
sequential while L <= 10). Each event: `round, inputs [base, incoming], output_id, input_sizes,
output_size, output_leaves, live_leaves`. Evaluation and the fresh reference are over the event's
output id set (for sequential that is the whole live set).

**Lifecycle driver.** `python -m bench.driver.lifecycle --src siftsmall --n 10000 --R 3 --schedule tiered
--operators insert,closure,hnsw_insert --nq 100 --data_root $DATA_ROOT --trace DIR --out STEM` (siftsmall smoke,
~10 s). Operators: `fresh, insert, closure(--seed_frac,--refine), stitch(--stitch_p), hnsw_fresh,
hnsw_insert, hnsw_separate`; labels faithful/reimplementation/proxy in the JSON. `--fresh_every
all|proto|none|r1,r2` (proto = {R//2, R}); `--eval_entries both` as in E5; `--deg` is the FlatGraph
R (JSON key `R`), `--R` the number of merge events (`n_merges`). One JSON per operator (E5 keys +
`history, operator, label, order, schedule, D_R`, per round `inputs, output_id, input_sizes,
merge_cpu_s, peak_rss_mb, D_r`); fresh references and FlatGraph leaves are shared across the
operators of one process (hnsw leaves are rebuilt per operator since `add_items` mutates in place).

**Trace v2** (`bench/driver/traces.py`, written per operator under `DIR/<operator>/round_<r>/`):
`graph.npz` (CSR, node_segment, node_round, entries, present; `--snapshot every|final|none`),
`node_stats.npz` (degree, in_degree, cross_frac, last_repair_round, nbr_dist_mean, nbr_dist_max,
age_rounds), `queries.npz`, `metrics.json`; plus `DIR/manifest.json` (field definitions,
`trace_version: 2`, `region_of` parameters), `DIR/history.json` (events with cost/H_r/D_r) and
`DIR/region_of.npy` (faiss k-means, K = max(10, n//1000), seed 3, niter 20, trained on the full point
set). `last_repair_round` comes from `FlatGraph.stamps()`: `mb.set_change_epoch(r)` is called by the
driver before each operator and every neighbour-list write that actually changes a list stamps the
node (0 = segment build, r = merge round; -1 for hnswlib, which has no hook). `read_trace(DIR)`
reads everything back.

**Calibration.** `bench/tests/calib_hnsw.py --what pip|hnsw|flat` times a 100K
build + ef=100 search per process; `MB_HNSW_NOCOUNT=1` makes `HnswIndex` hand hnswlib its raw kernel
(dcs = 0; calibration only, counting is on by default); `mb.hnsw_kernel_ns(index, iters, kind, range)`
is the kernel micro-benchmark. Result on cpu: the wrapper builds within 0.4% of plain pip hnswlib
(counting costs 1.7%), kernels are equal; hnswlib's ~100 ns/dcs vs the flat build's ~40 ns/dcs is a
composition effect (hnswlib's dcs are nearly all cache-missing search evaluations; ~80% of the flat
build's dcs are cache-hot prune distances). Keep `kernel='hnswlib'`.

## Scale: parallel FlatGraph build, lean vectors, lean traces, memory estimate

The measurements quoted in this and the next section are stored in `results/A/cpu/m25/`.

**Parallel build / insert_merge.** `FlatGraph.build(..., threads=t, batch=1024)` and
`insert_merge(gA, B_ids, ef_c, seed, threads=t, batch=1024)` (`--threads` in the lifecycle driver now
applies to the flat operators too). The seeded permutation is unchanged; it is processed in
batches of `batch` points, each batch an OpenMP `parallel for` (dynamic, 1) over its points, with
hnswlib-style per-node locks: a striped array of 65,536 `std::mutex` keyed by node id guards
`set_neighbors`, the read-modify-write of `add_reverse_edges` (the re-prune of an overflowing
receiver runs under its lock; prune reads only vectors) and the neighbour-list snapshot in the
search while the graph is in concurrent mode. `threads=1` skips the parallel loop and reproduces the
sequential graph bit for bit (parity hash unchanged; the locked code path with
one thread also gives the identical graph). **threads>1 changes the graph slightly, exactly like
hnswlib's parallel `addItems`:** a point inserted concurrently with its near neighbours may not see
them in its search, and reverse edges arrive in scheduling order, so the result depends on the
schedule and is not reproducible run to run. The first point (the medoid) is always inserted alone
so that it is the entry. Per-thread distance counters, change stamps and `n_present` (atomic) stay
exact. 1M SIFT on cpu (20 cores, ~10 of them busy with another job during the measurement; `nq=1000`,
dcs@recall against the sequential graph; `insert_merge` inserts a random half into a 16-thread-built
graph of the other half):

| threads | build 1M (s) | speed-up | build dcs | edges | dcs@0.9 / 0.95 / 0.99 vs seq | insert_merge 500K into 500K (s) | speed-up | dcs@0.9 / 0.95 / 0.99 vs seq |
|---|---|---|---|---|---|---|---|---|
| 1 (sequential) | 516.3 | 1.0× | 12.330 G | 29,124,622 | 839 / 1232 / 2980 (ref) | 270.9 | 1.0× | 832 / 1287 / 2879 (ref) |
| 4 | 135.4 | 3.8× | 12.330 G | 29,124,645 | +0.0% / +0.3% / +1.2% | 71.6 | 3.8× | +0.0% / +0.0% / −0.8% |
| 8 | 71.5 | 7.2× | 12.330 G | 29,124,852 | −0.4% / −0.5% / +0.6% | 36.8 | 7.4× | +0.0% / +0.0% / +0.1% |
| 16 | 52.2 | 9.9× | 12.330 G | 29,124,840 | −0.2% / −0.2% / +2.7% | 28.1 | 9.6× | +0.0% / +0.1% / +0.0% |

(cpu, SIFT1M, R=32, alpha=1.2, ef_c=100, batch=1024; 1-min load from other jobs at the start of each
row: 10.8 (1 thread), 4.2 (4), 6.7 (8), 11.1 (16) on 20 cores, so the 16-thread row had ~9 free cores
and understates the speed-up. A second run limited to 8
threads at load 6.5–10.5: build 558.5 / 152.9 / 74.8 s (1 / 4 / 8 threads = 3.7× / 7.5×), insert_merge
372.6 / 71.1 / 47.3 s (the 1-thread insert row ran at load 13), dcs@recall within 0.9% of sequential. The distance count and edge
count are practically unchanged by the parallel schedule; dcs@recall of the parallel graphs is within
3% of the sequential graph (within noise except +2.7% at dcs@0.99 for 16 threads).)

**uint8 parity at 1M (threads=1):** the uint8 build over `X.astype(np.uint8)` gives the identical
adjacency (same hash, 29,124,622 edges, 12,329,937,768 dcs), identical search ids / distances / dcs and the
same dcs@0.9/0.95/0.99 = 839 / 1232 / 2980 and µs@ = 125 / 189 / 484 as the float32 build. Kernel (cpu,
AVX-512): uint8 42 ns vs float32 57–67 ns per cache-hot distance, 174 vs 316 ns memory-bound; a 200K
build at 16 threads takes 20.0 s (uint8) vs 24.9 s (float32).

**Memory-lean vectors.** `mb.Space(X)` accepts a float32 or a **uint8** matrix (BigANN SIFT1B: 128 B
per vector instead of 512 B); `mb.Space(X_int8, scale, offset)` an **int8 affine** matrix (text
embeddings: 768 B instead of 3 KB). Queries stay float32 and are converted per query
(`Space::to_native`, round + clamp; for uint8 this is exact on integer-valued queries such as
SIFT/BigANN). Kernels: uint8 is `sum((int)a-(int)b)^2` accumulated in int32 (exact; AVX2/AVX-512
integer lanes with `-O3 -march=native`); int8 is `sum_j scale_j^2 * (a_j-b_j)^2` — the per-dimension
difference and its square are exact in int32, the weighted sum accumulates in fp32, i.e. the result is
the fp32 squared L2 of the dequantised vectors up to rounding (`Space::row_f32` dequantises; the medoid
uses it). The table (`mb.Space.quantize_int8_table(X_sample)` -> scale = range/254, offset =
mid-range per dimension, codes in [-127,127]) is fitted on a random 1M-row sample; `mb.Space.encode_int8`
encodes blocks; `python -m bench.driver.quantize base.fbin base.i8bin` does it streamwise (one 1M-row
block at a time) and writes `base.i8bin.tab.npz`. Lifecycle: `--dtype uint8|int8|float32|auto` (auto =
uint8 for `bigann*`), or `--src raw --base X.{fbin,u8bin,i8bin} --queries Q.{fbin,u8bin,fvecs} [--gt
GT.npy|bigann-gt-bin]` which never holds float32 vectors for an `.i8bin` base (GT computed block-wise
from the dequantised codes and cached next to the base when `--gt` is absent). uint8 parity: siftsmall
10K and SIFT 1M builds over the uint8 matrix give the identical adjacency hash, identical search ids,
distances and dcs as the float32 Space.

**hnswlib.** `HnswIndex(space, ..., kernel, external_storage=False)`: a uint8 Space uses a
`SpaceInterface<float>` of our own over `mb::l2sq_u8` (hnswlib has no uint8 space; its own copy of the
data is then 1 B/dim), an int8 Space the affine kernel. `external_storage=True` (`--hnsw_external`):
hnswlib keeps links only; each element's data slot holds its 8-byte label and the distance function
resolves labels into rows of the shared `Space` (a query travels as a sentinel label with the vector in
a thread-local slot). No patch of the hnswlib headers is needed. Results are identical to the copying
mode (same ids and dcs on siftsmall, float32 and uint8); `save`/`load` work in both modes provided the
index is loaded with the same mode (external: and the same Space). `neighbors(label)` and
`in_degrees()` are new (used by the sampled traces).

**Lean traces at scale.** `--snapshot none` writes no `graph.npz`; `--node_stats_sample N` (default:
all nodes up to 2M, a fixed `default_rng(3)` sample of 100K ids above) writes `node_stats.npz` for the
sample only, with `sample_ids int64[N]` and `n`; in that mode no CSR is ever built (in-degrees come from
`in_degrees()`, the sample's neighbour lists from `neighbors(u)`), so a trace round costs 9n bytes
(degrees, in-degrees, presence) plus the sample. `region_of.npy` for n > 2M: faiss k-means trained on a
1M-point sample with K = max(10, min(n//1000, 25000)), every point assigned in 2^20-row blocks
(`manifest.region_of` records it). Per-query files are unchanged. `peak_rss_mb` (ru_maxrss, the
process high-water mark) is logged per round in the JSON and in `history.json` and printed per round
and per fresh build. Driver-side temporaries are block-wise too: the live-set ground truth
(`datasets.knn_blocked`, 2^20-row float32 blocks, keeps a running top-k; also the uint8/int8 path of
`ground_truth`) and the medoid (`blocked_medoid`), so no `X[ids]` copy is made.

**Memory estimate.** `python -m bench.driver.lifecycle --estimate --src S --n N [--d D] --dtype ...
--deg R --threads T --operators ... [--hnsw_external] [--snapshot none] [--node_stats_sample N]` prints
the expected peak RSS by component without loading data: vectors n·d·bytes; FlatGraphs k·n·(4R+9)
with k live graphs = 2 (fresh), 3 (insert: leaves + base + its copy / fresh reference; stitch), 4
(closure: + reverse adjacency); hnswlib k·n·(d·bytes + 8M + 80) (copying) or k·n·(8 + 8M + 80)
(external) with k = 2 (hnsw_fresh, hnsw_separate), 3 (hnsw_insert: leaves + grown base + fresh);
visit sets T·n/8 (bitset) or 4T·n (tags) plus T·2n for hnswlib's visited lists; the GT block; the trace
CSR n·(8+4R) unless `--snapshot none` with sampled node_stats; 0.5 GB baseline. Request ~1.2× in slurm.
Operators `insert,hnsw_insert`, R=32, M=16, 64 threads, `--snapshot none`:

| dataset | n | d | storage | vectors | FlatGraphs (3) | hnswlib (3) copying | **total** copying | hnswlib (3) external | **total** external |
|---|---|---|---|---|---|---|---|---|---|
| SIFT/BigANN | 100M | 128 | uint8 | 11.9 GB | 38.3 GB | 93.9 GB | **158.6 GB** | 60.3 GB | **125.1 GB** |
| SIFT/BigANN | 100M | 128 | float32 | 47.7 GB | 38.3 GB | 201.2 GB | **301.6 GB** | 60.3 GB | **160.8 GB** |
| SIFT/BigANN | 1B | 128 | uint8 | 119.2 GB | 382.8 GB | 938.8 GB | **1576.8 GB** | 603.5 GB | **1241.5 GB** |
| DEEP | 100M | 96 | float32 | 35.8 GB | 38.3 GB | 165.4 GB | **253.8 GB** | 60.3 GB | **148.8 GB** |
| text | 100M | 768 | int8 | 71.5 GB | 38.3 GB | 272.7 GB | **399.5 GB** | 60.3 GB | **187.2 GB** |
| text | 100M | 768 | float32 | 286.1 GB | 38.3 GB | 916.4 GB | **1257.8 GB** | 60.3 GB | **401.7 GB** |
| text | 100M | 1024 | int8 | 95.4 GB | 38.3 GB | 344.2 GB | **495.9 GB** | 60.3 GB | **212.0 GB** |
| text | 100M | 1024 | float32 | 381.5 GB | 38.3 GB | 1202.5 GB | **1640.3 GB** | 60.3 GB | **498.1 GB** |

(totals include ~8 GB of visit sets at 64 threads, the GT block and the baseline.) Consequences:
100M fits a 515 GB node in every storage mode with `--hnsw_external` (and uint8/int8 without it);
1B does not fit with hnswlib at all and fits the flat operators alone only on the 773 GB node
(119 GB uint8 vectors + 3 × 128 GB graphs ≈ 510 GB with the `insert` operator; `fresh` alone needs
2 graphs, ≈ 380 GB). Text 100M needs int8 (or external hnswlib) on 515 GB.

**Visit-set crossover.** Search on the 1M SIFT graph (cpu, single thread, back-to-back, best of two
passes, 1000 queries), bitset vs uint32 epoch tags: ef=10 60 vs 66 µs, ef=100 320 vs 352 µs, ef=400
989 vs 1084 µs — the bitset (125 KB at 1M, L2-resident) is ~10% faster than the 4 MB tag array; on
siftsmall 10K both are equal within noise. No size was found at which the tags are faster, so the
bitset is the default and `--visit tags` / `mb.set_visit_mode('tags')` stays as an option only. At 1B
the bitset costs 125 MB per thread (8 GB at 64 threads) instead of 4 GB (256 GB).

**int8 on GIST1M (960-d), cpu, 8 threads, fp32 ground truth, recall@10 over 1000 queries.** At matched
ef the int8 graph does the same number of distance computations (within 0.5%) and loses 0.4–1.7 points
of recall (quantisation error reorders near-ties in the top-10; GIST has concentrated distances); because
the GIST recall curve is flat, the same loss is a large shift in dcs *at matched recall*:

| n | ef | recall fp32 / int8 | dcs fp32 / int8 | | n | ef | recall fp32 / int8 | dcs fp32 / int8 |
|---|---|---|---|---|---|---|---|---|
| 100K | 10 | 0.603 / 0.595 | 418 / 420 | | 1M | 10 | 0.402 / 0.404 | 517 / 516 |
| 100K | 50 | 0.867 / 0.858 | 1060 / 1062 | | 1M | 50 | 0.682 / 0.675 | 1334 / 1339 |
| 100K | 100 | 0.925 / 0.914 | 1692 / 1694 | | 1M | 100 | 0.769 / 0.758 | 2154 / 2150 |
| 100K | 200 | 0.962 / 0.947 | 2726 / 2726 | | 1M | 200 | 0.839 / 0.823 | 3580 / 3578 |
| 100K | 400 | 0.980 / 0.963 | 4345 / 4345 | | 1M | 400 | 0.890 / 0.872 | 6010 / 6009 |

dcs@0.9 / dcs@0.95 at 100K: 1360 / 2263 (fp32) vs 1485 / 2993 (int8), i.e. +9% / +32% (recall 0.9 is
not reached at 1M within ef ≤ 400 by either). Sequential R=3 `insert` lifecycle at 200K (nq=500, own
entries): H_r(fp32) = 0.990 / 0.998 / 0.934 and H_r(int8) = 0.933 / 0.911 / 0.988 at recall 0.9 (rounds
1–3), 1.001 / 1.063 / 0.968 vs 0.959 / 1.028 / 1.119 at 0.95 — differences up to 0.15, well above the
0.03 target, although both the int8 graph and its int8 fresh reference see the same quantisation. So
on GIST the int8 affine storage preserves the graph (edges and dcs identical to 0.5%) but not the
recall-at-matched-dcs metric: use it for memory, report recall-vs-ef (and consider fp32 re-ranking of
the final top-k from disk) rather than dcs@recall. The affine kernel (per-dimension weight, fp32
accumulate) is also 2–2.5× slower than the fp32 kernel at 960-d (GIST 200K builds: 59 s vs 24 s), unlike
the uint8 kernel; an intrinsics version is future work.

**Old compiled module.** The drivers detect an older `.so` (`hasattr(mb, 'set_visit_mode')`) and fall
back to the older calls (sequential FlatGraph builds, copying hnswlib, float32 only); `--hnsw_external`,
`--dtype uint8|int8` and `--src raw` then exit with a message to rebuild `bench/cpp`.

**Not changed.** `exp/eab_e5_lifecycle.py` and `bench/tests/test_parity.py`: the parity hash of the default
float32 sequential path is the same with and without these additions.

## float16 storage, 1B memory reductions, GIST reachability

**float16.** `mb.Space(X_float16)` (numpy float16, 2 B/dim): IEEE half storage, the kernel converts to
fp32 (`vcvtph2ps`: AVX-512F 16 lanes / F16C+AVX2 8 lanes, scalar bit conversion otherwise) and
accumulates in fp32; queries are float32 and rounded to half per query (round-to-nearest-even, verified
identical to numpy's `astype(float16)` incl. subnormals). hnswlib copying mode stores 2 B/dim, external
mode is unchanged. `--dtype float16` in the lifecycle (in-memory conversion) or `--src raw --base X.f16bin`
from `python -m bench.driver.tofp16 base.fbin base.f16bin` (streamwise, no full float32 copy). On
integer-valued data (SIFT) the fp16 graph is identical to the fp32 one (siftsmall: same hash, same
hnswlib ids/dcs in both modes). The driver guards on `mb.has_fp16`.
GIST1M validation (cpu, 8 threads, fp32 ground truth, 1000 queries, recall@10):

| n | ef | recall fp32 / fp16 (diff) | dcs fp32 / fp16 | µs fp32 / fp16 |
|---|---|---|---|---|
| 100K | 10 | 0.6009 / 0.6008 (−0.0001) | 418 / 418 | 145 / 108 |
| 100K | 50 | 0.8657 / 0.8658 (+0.0001) | 1061 / 1061 | 412 / 313 |
| 100K | 100 | 0.9243 / 0.9240 (−0.0003) | 1693 / 1693 | 681 / 518 |
| 100K | 200 | 0.9613 / 0.9612 (−0.0001) | 2726 / 2727 | 1123 / 870 |
| 100K | 400 | 0.9793 / 0.9789 (−0.0004) | 4345 / 4346 | 1853 / 1437 |

(1M rows: `results/A/cpu/m25/m25_gist_float16_n1000000.json`.)

100K: dcs@0.9 = 1366 (fp32) vs 1364 (fp16) = −0.2%, dcs@0.95 = 2286 vs 2287; fp16 builds in 16 s vs 18 s and
searches ~25% faster (half the bytes per vector). Sequential R=3 `insert` lifecycle at 200K (nq=500, 8 threads, own entries): H_r(fp32) = 0.990 / 0.998 /
0.934 and H_r(fp16) = 0.991 / 0.990 / 0.944 at recall 0.9 (|Δ| ≤ 0.010), 1.001 / 1.063 / 0.968 vs 1.010 /
1.036 / 0.998 at 0.95 (|Δ| ≤ 0.030; both are different 8-thread schedules, whose own run-to-run spread at
dcs@recall is of that order). fp16 is therefore the storage for the 100M text tier.

**1B memory.** `--free_leaves` (default; `--no_free_leaves` = the earlier behaviour) drops every leaf graph once a
merge consumed it (the shared flat-leaf cache is rebuilt per operator, so with threads>1 the leaves of a
second flat operator in the same process are a different parallel schedule), and `mb.insert_merge_inplace
(gA, B_ids, ef_c, seed, threads, batch)` inserts into the base itself; the driver uses it whenever the base is
not needed again (an intermediate output, or a leaf under `--free_leaves`); the JSON row carries
`inplace`. Results are identical to the copying path (siftsmall: same hash with threads 1 and 4; 1M SIFT
threads=1: `results/A/cpu/m25/m25b_inplace1m.json`). `--estimate` now counts 2 live graphs for `insert` (base + fresh reference),
3 for closure, 2 for stitch: 1B BigANN uint8 `insert` = 119 GB vectors + 255 GB graphs + 8 GB visit sets
(64 threads) + GT block + baseline = **391 GB** (fits a 773 GB node; `--no_free_leaves` gives 519 GB).

**GIST reachability (100K, fp32, 8 threads, 1000 queries, search from the single medoid entry).**
Directed BFS from the medoid over the fresh flat graph and recall@10 vs ef:

| build | edges | mean / min degree | unreachable from medoid | BFS depth | recall ef=100 / 400 / 800 / 1500 / 3000 | dcs ef=400 / 3000 |
|---|---|---|---|---|---|---|
| (a) default R=32, ef_c=100 | 2,048,471 | 20.5 / 1 | 4.62% (4622) | 12 | 0.925 / 0.979 / 0.988 / 0.992 / 0.995 | 4345 / 15367 |
| (b) keep_pruned backfill | 3,200,000 | 32.0 / 32 | 1.61% (1614) | 11 | 0.931 / 0.982 / 0.991 / 0.995 / 0.996 | 4549 / 16406 |
| (c) R=48, ef_c=100 | 2,644,942 | 26.4 / 1 | 1.31% (1311) | 10 | 0.968 / 0.994 / 0.997 / 0.998 / 0.999 | 5759 / 19372 |
| (d) R=32, ef_c=200 | 2,424,833 | 24.2 / 1 | 4.07% (4074) | 12 | 0.940 / 0.985 / 0.991 / 0.995 / 0.996 | 4528 / 15719 |

Build cost (dcs): (a) 0.83 G, (b) 1.80 G, (c) 1.34 G, (d) 1.32 G. The alpha-RNG prune leaves ~4.6% of GIST
vertices with no path from the medoid at R=32 (minimum out-degree 1); R=48 removes most of it (1.3%)
and lifts the whole recall curve (0.994 at ef=400 vs 0.979), ef_c=200 barely helps reachability, and
keep_pruned fills degrees but only to 1.6% at a 2.2× build cost. For a flat reference on GIST use R=48
(or R=48 + keep_pruned if the last 1% matters).

## Diagnosis family D: phase timers, hardware counters, provenance, path anatomy, interventions

```
bench/cpp/phase.h          per-thread RAII phase timers + per-phase dcs (compile switch MB_PHASES; runtime phases_enable)
bench/cpp/perfctr.h        perf_event_open counter groups (cycles, instructions, L1D read miss, LLC read miss or the generic
                           cache-miss event where the core PMU has no LL event (AMD Zen), dTLB load miss); no-op elsewhere
bench/tools/perfwrap.c     exec wrapper: the same counters on a child (enable_on_exec, inherit=1), one JSON line
bench/driver/diag.py       counters / search anatomy / successful-path provenance / interventions on saved graphs;
                           snapshot provenance of external layer-0 CSRs (classify_snapshot)
runs/diag_cluster.sbatch         1M validation job (instrumented + control lifecycle, diag, external wrappers)
```

**Builds.** `bench/build.sh` is unchanged (timers compiled out; the parity hash is the same as before). The instrumented variant goes
to its own package dir and is selected with `MB_PYDIR` (honoured by lifecycle.py, lifecycle_ext.py, diag.py, test_parity.py):
```
mkdir -p bench/python_phases/mergebench && cp bench/python/mergebench/__init__.py bench/python_phases/mergebench/
BUILD_DIR=$PWD/bench/build_phases bench/build.sh -DMB_PHASES=ON -DMB_INSTALL_DIR=$PWD/bench/python_phases/mergebench
gcc -O2 -o bench/tools/perfwrap bench/tools/perfwrap.c
MB_PYDIR=bench/python_phases python -m bench.driver.lifecycle ... --phases --perf --provenance --save_graph DIR
```
**Phases** (exclusive accounting per thread: nested scopes are subtracted, so a thread's phases sum to its instrumented
time and every dcs is charged once; dcs read from the Space's per-thread counter). Insertion (build, insert_merge, hence
the fresh rebuild): `ins_search`, `ins_prune`, `ins_set`, `ins_reverse` (duplicate check + append), `reverse_reprune`
(re-prune of an overflowing receiver, also used by stitch), `lock_wait` (try_lock failed: blocked time + `spins`).
Closure: `union`, `cl_seed_search`, `cl_seed_prune` / `cl_seed_reverse` (the seed batch), `cl_revadj` (reverse adjacency
rebuild + todo scan + has_cross marking, per propagation round), `cl_prop_collect`, `cl_prop_prune`, `cl_prop_reverse`,
`cl_fallback`, `cl_refine`; `closure_merge_batched_stats` also returns `round_log` = (round, stitched, dcs, ns) per
propagation round. Stitch: `st_search`, `st_prune`, `st_reverse`. Python: `mb.phases_compiled`, `phases_enable(True)`,
`phases_reset()`, `phases_get()` -> `{phase: {ns, dcs, calls, spins, threads, max_thread_ns}}` (`ns` summed over threads =
thread-seconds; `threads` = threads that charged it: 1 means it ran serially). Not separated: allocation (vector growth)
is inside the phase that allocates. lifecycle.py `--phases` writes `rounds[].phases` (the merge) and
`rounds[].phases_rebuild` (the fresh reference build of that round), and `rounds[].closure_round_log`.
**Counters**: `mb.perf_available()`, `mb.perf_begin(threads)` (one group per OpenMP thread of a `threads`-wide team;
the pool's OS threads persist, so later parallel loops are covered), `mb.perf_end()` -> dict (scaled by
enabled/running, summed over groups). lifecycle.py `--perf`: `rounds[].perf` (merge), `rounds[].perf_search` (one
single-threaded batch of all queries at `--perf_ef` from the medoid, with `per_dcs`), the same in `fresh_refs`.
Works on cluster (paranoid 2, user-space counting); cpu (paranoid 3) and macOS give `ok: False` and no keys.
On the EPYC 7513 nodes the LL-cache event does not exist in the core PMU, so `cache_misses_generic` is reported in its
place (L3 misses are only in the uncore L3 PMU, which needs system-wide counting).
**Provenance** (`mb.set_provenance(True)` before graphs are created; `--provenance`): per slot class byte (low 3 bits:
0 build, 1 merge-time search (closure seeds / fallback / stitch / insert_merge beam), 2 closure propagation / refine,
3 reverse edge, 4 intervention, 5 random backfill; bit 3 = survived a merge-time re-prune of its list) and the creation
round (change epoch). Kept ids keep their class/round on every list rewrite; reverse edges created inside a segment
build count as build. `g.provenance_csr()` (aligned with `to_csr()`), `g.set_provenance_csr()` (after `from_csr`);
graph.npz snapshots and `--save_graph` files carry `prov`/`born`; JSON rows carry `provenance` (class counts, survivors,
creation rounds). External outputs: `diag.classify_snapshot(inputs, out)` (kept-from-input / new cross / new intra).
**Search anatomy**: `g.search_trace_batch(Q, ef, k, entries, radii)` = the same search (identical ids and dcs, checked)
with the distances of one expansion computed in a block before the heap updates; returns per query hops, dcs, the
navigation split (first hop after which the best distance <= radii[i]), time split kernel/queue/visited/other, and the
ragged hop_dcs, expanded and (visited, parent) arrays. Tracing costs ≈10–15% per query; it is used on a sample only.
**Interventions**: `mb.refill_lists(g, nodes, keep, cand, cand_d, target_deg, prune, cls, threads)` (keep mask over CSR
slots, alpha-RNG greedy refill or plain append), used by `diag.py` for (a) cross-leaf edges -> exact K-NN outside the
leaf (faiss), (b) one provenance class -> exact K-NN, (c) random backfill to the fresh per-vertex degree, (d)
`stitch_by_search(g, nodes, g, ef_c)` on the last merged leaf vs an equal sample of the oldest leaf.
**External tools**: `hm_merge.cpp` / `fgim_chain.cpp` capture the authors' own timers from the merge call (HNSW-Merger
printf: new layer / forward search sum0 / backward connect sum1; ES: join set / insert join / insert non-join; FGIM logger:
cross query / iterative update / pruning / reverse edges / reconstruct) and add wrapper load / merge / save / export
times -> `"phases"` in their JSON line -> `rounds[].phases` in lifecycle_ext.py. Their merge internals are single
functions (HNSWMerger) or private members (MGraph::CrossQuery/Refinement/ReconstructHGraph), so nothing finer is separable
from outside. `lifecycle_ext.py --perfwrap bench/tools/perfwrap` runs every child under counters (`perf_child`; whole
child process incl. load and export).
**Old binaries**: every driver path is behind `hasattr(mb, 'has_diag')`; with an older `.so` the flags print a note and
are ignored.

## Parallel closure (`closure_merge_batched(..., threads=T)`)

`threads > 1` parallelises every closure step without locks, and the output equals the serial one **bit for bit**
(same adjacency, same dcs; checked by `test_parity.py` at 2 and 4 threads and per round by lifecycle.py): seed and
fallback searches (independent, per-thread visit sets); `collect_by_closure` over vertices (read-only graph, per-thread
bitset marks, per-block outputs concatenated in input order); `apply_batch` in two phases — per-vertex prune of
own ∪ candidates in parallel (each vertex writes only its own list), then reverse deliveries grouped by receiver
(counting sort, sources in batch order = the serial stable sort) and processed in parallel over receivers (each list
touched by one thread); `reverse_adjacency` (atomic count, parallel prefix sum, atomic fill, per-row sort); has_cross
marking and the todo scan. Because every write depends only on the written vertex's own list and on vectors, nothing
depends on scheduling (not even tie order). threads = 1 runs the unchanged serial code (parity hashes unchanged).
Phase rows stay per phase: worker threads open the caller's phase id inside each parallel region; `phases_get()` also
reports `t0_ns` = thread 0's share = the wall time of each closure phase (its parallel regions are opened by thread 0).
Python: `mb.has_closure_threads`, `closure_merge_batched[_stats](..., threads=T)`, `reverse_adjacency(g, threads=T)`.
lifecycle.py: closure uses `--threads` (older .so: serial, with a note); `--closure_threads 1,8,16` keeps the first
value's graph for the history and re-runs the same merge at the other counts on their own unions (timed, phase table,
`lists_differ[_set][_frac]` and `dcs_equal` vs the kept graph, H evaluated only if the lists differ) under
`rounds[].closure_threads`; `rounds[].closure_wall_s` = closure without the union copy.
Jobs: `runs/big_submit.sh --exclude NODES`; env `CODE_DIR` (the checkout the job runs from).
