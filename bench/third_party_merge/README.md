# bench/third_party_merge — our glue for the published merge codes

The published merge codes are not redistributed. `third_party/fetch_third_party.sh` clones them at the commits we ran
(`COMMITS.txt`) and applies our patches; this directory holds only our own files: patches and the wrapper and export tools.

| Code | Repository | Commit | Licence | Used as |
|---|---|---|---|---|
| HNSW-Merger | https://github.com/Kimchuls/HNSWMerger | `88f6b7179f651cf5f284bd4e52249a4b1323b5af` | Apache-2.0 | HM (`hm_merge`), HM-port (`hm_es`, their Lucene/Elasticsearch-style port) |
| FGIM | https://github.com/Mingle-2012/pg-fast-merging | `ac608609c77055c7cf258674a7cefac23ba464ff` | MIT | FGIM (`fgim_mgraph`) |
| RNSM (hnsw-merge) | https://github.com/JingLiuchang/hnsw-merge | `854e68eb8065b2fc70dbade3384030fcf5808476` | Apache-2.0 | RNSM (`rnsm`, their method RGTM) and the CM baseline shipped with it (`rnsm_ngm`, method NGM) |

## Fetch, build, run

From the package root (Linux, g++ with OpenMP, `cmake` on PATH, e.g. from `pip install cmake`):

```bash
third_party/fetch_third_party.sh                           # -> third_party/src/{HNSWMerger,HNSWMerger_beam,pg-fast-merging,hnsw-merge}
bench/third_party_merge/tools/build_third_party.sh         # -> third_party/build/{hm,hm_beam,fgim,rnsm}  (about 3 min)
# optional: build_third_party.sh SRC OUT, then export MVI_EXT_BUILD=OUT so the drivers find the binaries
python bench/driver/lifecycle_ext.py --src sift1m --n 20000 --nq 200 --R 2 --threads 4 \
  --operators hm_merge,hm_es,fgim_mgraph --data_root $DATA_ROOT --run_dir $WORK/ext_smoke --out $OUT/ext_smoke
# (siftsmall is too small: HNSW-Merger's two_merge aborts with "cand error" in its second merge at 10K)
```

`build_third_party.sh` produces:

| Binary | Source | Flags | Called by |
|---|---|---|---|
| `hm/builds_faithful` | their `build_index.cpp` | their Makefile: `-O3 -fopenmp`, no `-march=native` | `lifecycle_ext.py`, `oneshot.py` (default when present; what the `cpu` runs used) |
| `hm/builds` | their `build_index.cpp` | `-O3 -march=native -fopenmp` | what the `cluster` runs used (`--hm_builds .../hm/builds`) |
| `hm/exps` | their `experiment.cpp` (+ patch 0001) | `-O3 -march=native -fopenmp` | their own driver; not used by our drivers |
| `hm/hm_merge` | `tools/hm_merge.cpp` on the faithful tree | `-O3 -march=native -fopenmp` | `lifecycle_ext.py`, `oneshot.py` (HM and HM-port) |
| `hm/hm_export` | `tools/hm_export.cpp` | `-O3 -march=native -std=c++14 -fopenmp` | `diag2.py` |
| `hm_beam/hm_merge` | `tools/hm_merge.cpp` on the beam tree (patch 0002) | as `hm/hm_merge` | Section 5 HM-port beam sweep: `--hm_merge third_party/build/hm_beam/hm_merge` with `MB_ES_BEAM0=48` |
| `fgim/src/libfgim.a` | their CMake as shipped | `-std=c++17 -Ofast -march=native -msse4.2 -mavx2 -mfma -fopenmp`, no `CMAKE_BUILD_TYPE` (a Release build appends `-O3` and drops their fast-math) | linked by the two tools below |
| `fgim/fgim_bench` | `tools/fgim_bench.cpp` | their flags | `oneshot.py` |
| `fgim/fgim_chain` | `tools/fgim_chain.cpp` | their flags | `lifecycle_ext.py` (`fgim_mgraph` and FGIM's own fresh reference) |
| `rnsm/rnsm_merge` | `tools/rnsm_merge.cpp` on their headers (`hnswlib/mergealg.h`) | `-O3 -march=native -fopenmp -std=c++17` | `lifecycle_ext.py` (`rnsm`, `rnsm_ngm`: leaf builds and merges), `tools/leaf_control.py` |
| `rnsm/theirs/test_*` | their CMake examples (+ patch `rnsm_0001`) | their CMake flags + Release `-O3 -DNDEBUG` | their own drivers; not used by our drivers |

The drivers look for the binaries in `$MVI_EXT_BUILD` (default `<package>/third_party/build`); each binary can also be
given explicitly (`--hm_builds`, `--hm_merge`, `--fgim_chain`, `--fgim_bench`, `--hm_export`). Every result JSON
records the tool paths it used under `tools`.

## Patches (`patches/`, applied by `fetch_third_party.sh`)

- `hnswmerger_0001_insert_save_and_evaluate.patch` (`experiment.cpp` only): the shipped INSERT path returned before
  saving or evaluating the index and reopened the base index without growing `max_elements`; the patch saves the
  index, falls through to the search and passes `cfg.max_elements` to `loadIndex`. Merge code is unchanged. Our
  drivers do not use `experiment.cpp`; the patch is applied so their own driver works for INSERT.
- `hnswmerger_0002_es_beam0_env.patch` (`extension.h`): makes the layer-0 primary beam of `ExtendSearchBaseLayer`
  (used by the ES port's seeded insertion) overridable by the environment variable `MB_ES_BEAM0`. Unset gives the
  authors' value (`maxM_*2/3`, bit-identical). Applied only to the separate copy `third_party/src/HNSWMerger_beam`,
  never to the faithful tree.
- `fgim_0001_restore_crossquery_aggregate_and_add_pool.patch`: (a) `fgim.h` `start_iter_{1}` back to `{0}`; at the
  pinned commit the value 1 makes `Combine` skip `CrossQuery()` entirely, so the merged graph would be empty;
  (b) `dataset.cpp` `Dataset::aggregate` compared a dataset with itself and always threw "Cannot merge datasets that
  are subsets of each other"; (c) `hnsw.cpp` `HNSW::add` grew the dataset but not the visited-list pool (crash when
  inserting into a built index). Algorithm code is unchanged.

- `rnsm_0001_rgtm_driver_load_data.patch` (`examples/cpp/test_RGTM_merge.cpp` only): the shipped RGTM example driver
  has its `load_data` call commented out, so `dim` and `max_elements` are uninitialised and `mgraph_merge` returns
  at once ("total number of elements ... does not match"); the patch restores the call, as in their NGM driver. Merge
  code is unchanged; our wrapper does not use their drivers.

RNSM notes (details in the header of `tools/rnsm_merge.cpp`): their merge writes layer 0 only (the merged graph is
flat, with the entry point of the input with the highest top level); it is directional (the nodes of the
searched-from graph G1 search the other graph, whose nodes get reverse edges only; `--rnsm_direction`); it maps
label l of input g to `globalid_offset[g] + l`, which assumes label == internal id, so the wrapper relabels the inputs
to internal ids, checks the merged labels and writes the global ids back. `tbb::parallel_sort` is referenced only by
a block-construction variant that RGTM and NGM do not call; `tools/shim/` replaces the oneTBB header. Their
`metric_distance_computations` counts only the upper-level descent of the global search during a merge, so the
wrapper counts every distance call itself (`merge_dcs`; theirs is kept as `merge_dcs_theirs`). With one thread the
wrapper's merged file is byte-identical to the one written by their example drivers (RGTM and NGM, SIFT 100K halves).

## Files

```
patches/       the patches above
tools/
  build_third_party.sh  the build above
  hm_merge.cpp          HM / HM-port wrapper: their merge on their index files, merge-only timing, distance counter, phases
  hm_export.cpp         HNSW-Merger index file -> stock hnswlib file + layer-0 CSR (.l0csr)
  fgim_bench.cpp        FGIM one-shot driver: mgraph | fgim | rebuild | insert (oneshot.py)
  fgim_chain.cpp        FGIM repeated-merge driver: chain | rebuild (lifecycle_ext.py)
  rnsm_merge.cpp        RNSM wrapper: build (their hnswlib leaves) | merge (mgraph_merge RGTM / NGM, id map, distance counter)
  leaf_control.py       builder control: one unmerged leaf built by HM / FGIM / RNSM-code builders vs stock hnswlib, H at matched recall
  shim/tbb/             stand-in for <tbb/parallel_sort.h> (RNSM headers only)
  f2time_summary.py     summary of the published-code re-timing runs (results/A/cluster/f2time/)
```

The launch scripts of the published-code runs are in `runs/` (`f1_*.sh`, `f2ext_cpu.sh`, `run_beam*_cpu.sh`,
`f2time_cluster.sbatch`); `runs/RUN_MAP.md` maps them to the paper.

Export layout `.l0csr`: int64 n, int64 indptr[n+1], int32 indices (global ids), int64 entry label (-1 = none), int32
levels[n] (-1 = absent). `.hnswlib` is a stock hnswlib 0.8.0 `saveIndex` file (labels = global ids, vectors included)
for `mergebench.HnswIndex.load(space, path)`.

Machines: the `cpu` runs used `builds_faithful` and the cpu gcc 9.4; the `cluster` runs built everything with
`-march=native` on a node of the cluster (AMD EPYC Zen3, gcc 11.5; see the hardware table in the top README).
The 10M one-shot run (`results/A/cluster/f1/`) used `bench/driver/oneshot.py` inside `runs/big_cluster.sbatch`.
