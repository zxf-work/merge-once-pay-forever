# Supplementary details

Method and result details that complement the paper. Each item names the result files it comes from (paths under
`results/A/`) or the `runs/RUN_MAP.md` row that lists them. Job names (`job02`, ...) are the aliases used in the result
directory names. Operator names in file names: `insert` = Ins-flat, `hnsw_insert` = Ins-hnsw, `closure` = Closure,
`lucene_rule` = JoinPath, `hm_merge` = HM, `hm_es` = HM-port, `fgim_mgraph` = FGIM, `rnsm` = RNSM, `hnsw_separate` =
unmerged segments.
Words in file names and below: `beam` = the paper's merge width b (the search width for an incoming vertex); order
seed = the paper's input order (seed 11 is the base file, 12 and 13 the repeats); round = merge; medoid = the entry
vertex nearest the centroid of the live vectors.

## Methodology (paper Section 3)

- **Interpolation.** The cost at a target recall is interpolated linearly between the two measured ef points that
  bracket it (median 1.36x apart); log-cost interpolation moves it by at most 3.2%. A graph already above the target at
  ef = k = 10 is charged that point (an upper limit); among the reported values this happens for unmerged search
  over many segments, for cuVS on SIFT1M at recall 0.9, and at two points of the build-parameter grid (SIFT1M, M = 48,
  ef_c = 200 and 400, flat graphs). At those grid points the fresh flat graph is at this limit in some merges where
  Closure's graph is not, so Closure's H there is a lower limit.
- **Tail.** H of the hardest 10% of queries (hardness = cost to reach 9/10 on the other order seed's rebuild)
  divided by the all-query H, at matched mean recall 0.9. Range over two order seeds and 5/10 merges; JoinPath over
  beams 16–96 (GIST1M: 5 merges, beams 24–96). The all-query H of these runs spans 0.96–2.20.

  | Operator | SIFT1M | GIST1M | DEEP1M |
  |---|---|---|---|
  | Ins-flat | 0.99–1.01 | 1.00 | 0.98–1.01 |
  | Ins-hnsw | 1.00–1.03 | 1.00 | 0.99–1.02 |
  | Closure | 0.99–1.00 | 0.99–1.00 | 0.98–1.02 |
  | HM | 0.99–1.01 | 1.00–1.01 | – |
  | HM-port | 1.01–1.02 | 1.01 | – |
  | JoinPath | 0.98–1.02 | 1.01–1.03 | – |

  Sources: `cpu/tail/tail_decile_cpu.json`, `gpu/tail/tail_decile_gpu.json`, `bench/driver/tail_erosion.py`.
- **Per-computation time.** Single-thread search: 138 vs 144 ns per distance computation, merged vs fresh flat graph
  on SIFT1M; on GIST1M merged HNSW-family graphs 284–300 vs fresh 375–408 ns, so time-based H is lower there (HM-port
  1.33 vs 1.82 in distance computations). Sources: `cluster/diag/`, `cluster/numa_val/`.
- **Degree-matched and better-connected references** (`cpu/del/gist_R10_*`, `*/sweep/`; RUN_MAP rows "§5 coverage and
  candidate source" and "§6 build-parameter grid").
  - GIST1M, ten merges, Closure and Closure-search (b = 8, every incoming vertex), against flat references of degree
    32, 48 and 64 (ef_c 100/200), with directed reachability from the medoid. Degree 32 strands 6.5–11% of vertices,
    degree 48 strands 1.7–3.0%, degree 64 with ef_c 200 strands 0.66–1.31%.
  - Against the degree-32 reference Closure's H fell from 1.01 to 0.78 (an artefact of the reference); against degree
    48 it was flat at 1.01–1.14 with 36 vs 26 out-edges; degree-matched it rises 1.12 → 1.32 (base reference) and
    1.13 → 1.35 (degree 64), and does not grow against the degree-48, ef_c 200 reference (1.11 → 1.10), which strands
    up to 3.8%; covered Closure-search ends at 0.99–1.01 against three of the four references. File suffixes: `d32r` degree 32, `d48` degree
    48, `dm` degree-matched.
  - Degree matching: merged graphs are re-pruned (α = 1.2) and truncated or topped up to the reference's mean
    out-degree. In the build-parameter grid, Closure on GIST1M is 11–17% above the reference degree at M16/e64,
    M32/e100 and M48/e200; truncation raises H at M16 (1.08 → 1.28 at e64, 1.05 → 1.15 at e100) and changes it by
    at most 0.05 elsewhere.
- **Cost ratios at 100M use the rebuild of the same job** (`cluster/big/`, `cluster/f2ext/`,
  `cluster/big_bigann100m_*lucene_rule*`, `cluster/pc*_closure.json`; RUN_MAP "§7 merge cost axes"). The 64-thread
  rebuild of the final BigANN-100M index took 1,656 s (hnswlib) and 1,765 s (flat) in the job of Ins-hnsw, Ins-flat
  and serial Closure, 1,762 s (flat) in the job of the 64-thread Closure, 1,705 s in the job of HM and HM-port, and
  1,159 s and 1,452 s in the JoinPath jobs (widths 48 and 96); over all jobs the hnswlib rebuild of this index took
  864–1,903 s. Table 8 (`repro/tables/tab_cost.py`) therefore divides every merge by the own-family rebuild of its
  own job, and distance computations are the stable axis across jobs.
- **Fresh-reference cost** (`fresh_refs` in `cluster/big/` and `cluster/msmarco100m/`): a fresh flat 100M build takes
  up to about 1.5 h (92 min on MS MARCO).
- **Entry vertex.** At 20K vectors an entry 3% farther from the data mean costs 35% more
  (`cpu/entry_check_sift1m_n20000.json`); at 100M Closure's H after two merges is 1.26 from its own entry vs 1.16
  from the shared medoid (`cluster/msmarco100m/`, against the mean of the two flat rebuilds; 1.25 vs 1.15 against
  its own job's rebuild).
- **Insertion order.** The input order of a run is a random permutation of the data cut into segments. Within a
  segment, an insertion merge or a rebuild, `lifecycle.py` and `lifecycle_ext.py` (Ins-hnsw, HM, HM-port, the FGIM
  segments and their hnswlib reference) insert in ascending dataset id; `lifecycle_del.py` (JoinPath, the delete and
  capped studies) inserts in a seeded shuffle; the flat builder shuffles its input itself. An operator and its
  reference therefore use the same order. `repro/refcheck/` rebuilds the hnswlib reference of the five-merge SIFT1M
  and GIST1M histories in sorted, shuffled and segment-by-segment order (`cpu/controls/refcheck_{sift1m,gist1m}.json`):
  sorted over shuffled is +1.5% to +2.2% (SIFT1M) and −2.0% to +0.9% (GIST1M) in search cost at recall 0.9 and 0.95
  after merges 4 and 5; repeated builds differ by up to 2%. The segment-by-segment order costs 3.6–6.6% more than
  shuffled on GIST1M.
- **MS MARCO is the exception.** Its consecutive ids are similar passages, and a dataset-order hnswlib rebuild costs
  more to search than a shuffled one: 11–13% at 1M (`cpu/controls/refcheck_msmarco.json`) and, at 100M, 11% after
  merge 2 and 9% after merge 5 on the mean of the builds (single builds: 1–19%;
  `cluster/msmarco100m/ref_shuffled_msmarco100m_r{2,5}.json`, which also hold one more dataset-order rebuild). The
  paper therefore divides Ins-hnsw and the unmerged segments on MS MARCO-100M by the mean of two shuffled rebuilds:
  Ins-hnsw 0.97 after two merges and 0.94 (0.92–0.97) after five, unmerged 2.8 and 5.3; against the dataset-order
  rebuild of their own jobs, as stored in the run files (`H_r`), they are 0.89 and 0.93, and 2.45 and 5.0. The three
  dataset-order builds of the final index differ by 17% in search cost at recall 0.9, the two shuffled ones by 6%.
  The hnswlib-family values in `cluster/msmarco10m_diag/` are against dataset-order references and were not
  re-measured. `cluster/rebase/rebased_refs.json` (`repro/refcheck/rebase_refs.py`) re-computes every 10M and 100M H
  against the mean of all reference builds of its live set: no BigANN or DEEP value moves by more than 2.7% at
  recall 0.9.

## Repeated compaction (paper Section 4)

- **RNSM** (`cpu/rnsm/`, `cpu/rnsm_rerun/`; results note: `cpu/rnsm/README.md`): the vertices of the growing index
  search in every merge (`direction: acc_first`), 30–33% of them as pivots. One merge costs 0.18–0.27 of a rebuild of
  its output on SIFT1M and 0.48–0.69 on GIST1M, in distance computations, rising along the history. The paper's
  values are the common-entry ones (`H_r_flat`); from RNSM's exported entry vertex the same graphs cost 7% more on
  average (1–12% per checkpoint, SIFT1M). The note also covers the runs that the paper does not report: the incoming
  segment searching instead, L = 5 and 30, the authors' build settings, and the full-search baseline `rnsm_ngm`.
- **RNSM at BigANN-100M** (`cluster/rnsm100m/`, with a results note): one run per method, one input order, five
  merges, one reference at merge 5. The paper's H is the merged graph's cost over the mean of the fourteen
  dataset-order hnswlib rebuilds of the 100M vectors (`pools.json`; they span 4%): RNSM 1.10 (1.09–1.13 over the
  fourteen), CM 1.03 (1.01–1.05). On layer 0 from the common entry vertex against the run's shuffled rebuild
  (`H_r_flat`, the convention of the 1M runs) the values are 1.10 and 1.01; against each run's own hnswlib rebuild
  1.14 and 1.05. After two merges, against the three rebuilds of the 50M live set: 1.23 and 1.08. Merge work over
  the five merges: 0.75 and 1.19 of a rebuild's distance computations (0.81 and 1.24 of its CPU). Layer-0 degree
  after merge 5: 18.5 and 19.7, against 21.8 for every rebuild (15% and 10% fewer edges). The equal-edge comparison
  of the 1M runs is not repeated at 100M.
- **Equal-edge comparison** (`cpu/controls/matched_ref_{sift1m,gist1m,deep1m}.json`, `repro/refcheck/matched_ref.py`):
  each merged graph's cost over that of a rebuild with as many edges per vertex (`H_deg`), interpolated in
  `ef_construction` sweeps of the reference. GIST1M after the last merge, recall 0.9: RNSM 1.12–1.19 (H 0.92–1.00,
  25–30% more edges); HM 1.79 (H 1.37, 46% more edges); JoinPath at widths 48 and 96: 0.94–1.01 (H 1.08–1.33, 15–26%
  fewer edges).

- **Ingestion order** (`cluster/diag/diagD_sift1m_seqR5_local20_*`, `cluster/diag/diagD_sift1m_seqR5_flat_closure.json`):
  Closure's H at recall 0.95 after five merges is 1.315 with the clustered `local20` order vs 1.89 with random order.
- **Insertion per-merge cost at 100M** (`cluster/big/`): 0.16 (Ins-hnsw) and 0.17 (Ins-flat) of the wall-clock of the
  same job's 64-thread rebuild. Tiered insertion after ten merges at SIFT1M costs 1.55 rebuilds' worth of distance computations, against
  0.93 for the sequential history (`cpu/f2_sift1m_tiered_R10_*`, `cpu/f2_sift1m_sequential_R10_*`).
- **MS MARCO** (`cluster/msmarco100m/big_msmarco100m_sequential_R5_{insert,closure}.json`): Ins-flat is 1–4 recall
  points below the rebuild at low ef with matched degrees. Closure's mean out-degree is 29.8 vs 26.2 for the
  reference, so its H would rise further with degree matching.
- **HM slope**: about +0.10 per merge on SIFT1M (`cpu/f2ext/f2ext_sift1m_sequential_R*_hm_merge.json`, field `H_slope`).
- **GPU** (`gpu/cagra/`): H at recall 0.9 after five merges is 1.18 (SIFT1M), 1.40 (GIST1M) and 1.18 (BigANN-5M);
  the GPU-time H at recall 0.95 is 1.11 / 1.34 / 1.25. REBUILD stays at a rebuild's quality and cost. The fourth
  FASTENER merge of a 10M history runs out of memory (3.93 GB over 24 GB).
- **Tombstones per seed** (20% clustered deletes, after five merges): SIFT1M 35.6 / 47.3 / 57.4x; GIST1M
  51.4 / 36.8 / 36.1x (`cpu/del/`, `gpu/del/`, `cpu/e1b/`, `gpu/e1b/`).

## Mechanism (paper Section 5)

- **Where the extra work goes** (`cluster/diag/`, 100 traced queries after five Closure merges on SIFT1M): each graph
  is taken at the smallest tested ef above recall 0.95 (ef 150 merged, 75 fresh; both reach 0.972). Reaching the
  answer region costs 211 vs 205 distance computations, collecting the neighbours 3,047 vs 1,476. At the same ef of
  75 the second phase costs 1,659 vs 1,476 and the merged graph stops at recall 0.922. Cache misses per computation
  are 17.7 vs 17.1.
- **Seeding mode** (`gpu/del/beam_sift1m_R10_b{10,48}_serial.json` vs `..._b{10,48}.json`): at beam 48 serial and
  concurrent seeding give the same result; at beam 10 serial seeding lowers D_R from +0.30 to +0.22 and still erodes.
- **Below-M heuristic** (`gpu/del/beam_sift1m_R{5,10}_b*.json`, final layer-0 degree): beam 10 links more edges than
  beam 16 (16.96 vs 12.69) because hnswlib keeps every candidate while a list is below M.
- **Closure beam at default coverage** (`cpu/del/cs_sift1m_R10_sf0.20_b{4,8,16}.json`): D_R +0.30 / +0.25 / +0.23 for
  beams 4 / 8 / 16 (ten merges).
- **Smallest passing width per input order** (criterion D_R ≤ 0.05 at recall 0.9). SIFT1M, M = 16, ef_c = 100: 32 in
  one input order (24 fails) and 48 in the other two (32 fails) for five merges, 48 for ten (all three); ef_c = 200:
  48 (five merges); M in {8, 16, 32, 48} at ef_c = 200: 64, 48, 48, 64. Widths tested: 5–96 (ef_c = 100), 8–96
  (ef_c = 200).
- **Cost across operator families** (`cpu/del/cov1_*`, `cpu/del/cov2_*`, `gpu/del/beam_sift1m_R10_b32.json`): over
  ten merges, covered Closure-search (b = 8) uses 0.70 of the distance computations of one flat rebuild of the final
  index; JoinPath at beam 32 uses 0.48 of one hnswlib rebuild at D_R +0.06. The references differ (a flat build
  needs about six times the distance computations of an hnswlib build on SIFT1M), so these are not one cost axis.
- **Closure's cross-to-intra found ratio** (`cluster/diag/gist_rerun/`, `cluster/diag/diagD_sift1m_*`): 0.16 (GIST1M),
  0.17 (SIFT1M). For HM-port on GIST1M each edge class recovers about half.

## Build parameters (paper Section 6)

- Ins-flat over ten merges on SIFT1M uses 0.93 of the distance computations of one rebuild of the final index
  (`cpu/f2_sift1m_sequential_R10_*`).
- **Grid ranking** (`*/sweep/`): Closure's one exception on SIFT1M is M8/e64, where HM-port is worse (+0.54 vs
  +0.50). At M16/e64 on GIST1M HM-port is the worst operator (H 1.58); it ties with HM at e400 on GIST1M and at
  M16/e400 on SIFT1M. Closure against JoinPath and against HM-port flips with M on GIST1M. BigANN-10M order:
  Closure > HM > HM-port > JoinPath > Ins-hnsw ≈ Ins-flat; no operator with an overhead at 1M loses it at 10M (four
  points, one run each).

## Costs (paper Section 7)

- **Serial Closure** (`cluster/big/big_bigann100m_sequential_R5_closure.json`; not a row of Table 8): on one thread
  the fifth merge at BigANN-100M takes 2.77 of the wall-clock of the 64-thread rebuild of the same job for 0.044 of
  its CPU and 0.060 of its distance computations; H after five merges is 1.73, as for the 64-thread run.

- **Whole-history cost on dedicated nodes** (`cluster/f2time/`, summarised by
  `bench/third_party_merge/tools/f2time_summary.py`): the published merges with a search overhead cost 0.10–0.47 of one
  rebuild's CPU over 5 (GIST1M) or 10 (SIFT1M) merges, the ones without 0.84–2.3; HM: 1.7× on 64 threads at SIFT1M (wall-clock ratio
  0.19–0.37 vs CPU 0.10–0.13). At equal parallelism on the `cpu` machine Closure merges in 0.2–0.5 of
  insertion's wall-clock and pays 1.7–2.0× in search (`cpu/pc/`).
- **Parallel Closure at 100M** (`cluster/pc_bigann100m_sequential_R2_closure.json`,
  `cluster/pc64_bigann100m_sequential_R5_closure.json`, `cluster/job_job28/phases.json`): on the five-merge history
  the merges take 100, 144, 185, 247 and 287 s (17–21× faster than serial for 2.5–3.5× its CPU-seconds), 964 s for
  the whole history against 17,548 s serially. The fifth merge is 0.16 of the flat rebuild of the same job (1,762 s).
- **Break-even** (`results/derived/A_c5_breakeven_{0.9,0.95}.md`, written by `bench/driver/c5_breakeven.py`; the
  model and the row statuses are described at the top of that script, and `bench/tests/test_breakeven.py` checks it).
  Each history is normalised by its mean leaf size, n/(merges+1). A row gives a value only when every merge event has
  a cost for both operators at the target; otherwise it is `incomplete` (GloVe-100 at recall 0.95). Tiered rows compare
  each event's output, which holds only part of the arrived vectors, so they are not workload thresholds.
  Distance-count model, Closure vs Ins-flat at recall 0.9: 9.9 and 6.1 (BigANN-100M, five and ten merges), 8.3
  (DEEP-100M), 30 (MS MARCO-100M), 12–24 at 1M with five merges (84 on GIST1M), 3.0–5.6 at twenty; at forty merges
  0.12 on GloVe-100, while on DEEP1M and GIST1M insertion's merges cost less than Closure's. Unmerged vs Ins-hnsw: 1.1–1.4 at 100M with five merges, 0.85
  with ten, 0.24–0.41 at 1M with forty (DEEP1M at the smallest search width), 0.11–0.75 under 20–30% clustered
  deletes. GPU at recall 0.95: 46–66 and 2.0–3.3. With deletes, Closure vs insertion: 13–30 (BigANN-10M), 16–48
  (SIFT1M), 7.5–31 (GIST1M).
  CPU-time model (merge CPU-seconds against search distance computations times the measured time per computation):
  Closure vs Ins-flat 3.6 and 2.4 (BigANN-100M, five and ten merges), 4.1 (DEEP-100M), 18 (MS MARCO-100M), 3.0–7.0 at
  1M with five merges (41 on GIST1M); these are below the distance-count values because a merge distance computation costs less CPU
  than a search one (about 70 vs 204 ns at BigANN-100M). For unmerged vs Ins-hnsw at 100M with five merges the time model gives the higher
  value (1.6 vs 1.4 on BigANN, 2.1 vs 1.3 on DEEP, 1.1 vs 1.1 on MS MARCO), so the direction of the difference
  depends on the pair. In this model JoinPath dominates hnswlib's delete path on
  BigANN-10M; on GIST1M it costs more merge CPU but less search work and pays off above 4–11 queries per inserted
  vector. The break-even also falls merge by merge (the last merge's value is about half the cumulative one).

## Platform

`cluster`: 2× AMD EPYC 7513 (64 cores, no SMT), 515 GB. `cpu`: Intel Xeon W-2255 (10 cores / 20 threads), 188 GB.
`gpu`: 2× Xeon Silver 4210 with a Quadro RTX 6000 24 GB (CPU timings there are indicative only). Every result JSON
records its machine in the `platform` or `machine` field.

## Software versions

| Component | Version we ran |
|---|---|
| Python environment | Python 3.11, numpy 2.4.6, faiss-cpu 1.15.1, pybind11 3.1.0, cmake 4.4, ninja, h5py, matplotlib 3.11 |
| OS and compiler | Ubuntu 20.04 (`cpu`, `gpu`), gcc 9.4 (`cpu`); RHEL 9.4, gcc 11.5 (`cluster`) |
| hnswlib (Ins-hnsw, rebuild references) | 0.8.0 (PyPI sdist, headers checked against `third_party/hnswlib-0.8.0.sha256`) |
| HNSW-Merger (HM, HM-port) | commit `88f6b7179f651cf5f284bd4e52249a4b1323b5af` + our patches |
| FGIM (pg-fast-merging) | commit `ac608609c77055c7cf258674a7cefac23ba464ff` + our patch |
| RNSM (hnsw-merge) | commit `854e68eb8065b2fc70dbade3384030fcf5808476`; merge code unpatched |
| NVIDIA cuVS (CAGRA) | 26.10.00 (`cuvs-cu12` / `libcuvs-cu12` 26.10.0 wheels; recorded in every CAGRA JSON as `cuvs`) |
| Lucene (JoinPath model) | re-implemented from apache/lucene `main` at commit f794ff5 (2026-11-06). The merge code (`IncrementalHnswGraphMerger`) last changed there in pull request #16794 (commit c50bc95, merged 2026-10-26 for the unreleased 11.0 line), after #16739 (0ff1bf1) and #16627 (d8468fd). No Lucene code is used; the JSON field `hnsw.version` is a fixed label. |

Lucene changes relevant to graph merging (CHANGES.txt entries): GITHUB#14226 (10.3.0), #15003 (10.4.0), #16400
(10.5.1), #16552 (10.5.2), #16618 and #16739 (10.6.0), #16794 (11.0.0, unreleased).

The patches to HNSW-Merger and FGIM and the build flags of each binary are described in
`bench/third_party_merge/README.md`; the harness build behind each result file is listed in `HARNESS_VERSIONS.md`.

## Layout notes

- Figure script numbers (`plots/fig1_…` to `fig6_…`) do not follow the paper's figure numbers; `plots/README.md` gives
  the map.
- Published-code results (`f2ext_*`) are under `results/A/{cpu,cluster}/f2ext/`, with one `*_logs/` directory per run.
- The launch scripts in `runs/` are the ones we ran. They use our directory layout (`~/mvi*` checkouts, a conda
  environment named `mvi`, `${SHARED_ROOT}` on the cluster); `runs/COMMANDS.tsv` gives each command in a form that runs
  from the repository root.
