# RNSM as a repeated-merge operator (SIFT1M, GIST1M)

## What we evaluate and why
RNSM (repository hnsw-merge, pinned in `bench/third_party_merge/COMMITS.txt`) is a recent HNSW merge with two
methods: RGTM, which searches the other graph only for a subset of "pivot" vertices and attaches the rest (followers)
without a search, and CM (their NGM baseline), which searches for every vertex. Its own evaluation merges once. We
run both methods as repeated-merge operators, under the same protocol as the other published merges (HM, HM-port,
FGIM), to see whether skipping most searches leaves a graph that searches as cheaply as a rebuild after many merges.

## How
- `runs/rnsm_cpu.sh`: `bench/driver/lifecycle_ext.py --operators rnsm,rnsm_ngm`, SIFT1M and GIST1M, sequential
  schedule, R = 5 and 10, input orders 11, 12, 13 (24 runs); M = 16, ef_construction = 100, 1000 queries, 8 threads; a
  fresh hnswlib reference at every checkpoint. RNSM's parameters are the driver defaults (see the header of
  `bench/third_party_merge/tools/rnsm_merge.cpp`).
- Extras on SIFT1M R = 5 (`runs/rnsm_cpu.sh`, `runs/rnsm_cpu_extra.sh`): local ef L = 5 and 30, the leaf-first
  direction, and the authors' build settings (M = 25, ef_construction = 200, R = 5 and 10).
- RNSM writes layer 0 only. Each JSON therefore carries two values per checkpoint: `H_r` (merged graph searched from
  its exported entry, reference searched hierarchically) and `H_r_flat` (both searched on layer 0 from the vertex
  nearest the centroid; flat reference built in shuffled order, seed 12345).
- Query-bootstrap intervals: `ci_rnsm_1m.json` (`bench/driver/ci.py`, B = 200). Every interval was recomputed from the
  per-query data and matches the JSON at all 180 checkpoints.
- Density lens: `cpu/controls/matched_ref_{sift1m,gist1m}.json` divide the same merged costs by a rebuild of equal
  layer-0 degree (`H_deg`) and by a rebuild that did the same build work (`H_dcs`), interpolated in
  `ef_construction` sweeps of the reference (`cpu/controls/raw/`).
- Costs are in distance computations. CPU time on this machine varies by 15–20% between identical runs
  (`CPU_NOISE.md`), so CPU ratios are given as ranges.

## Results (recall 0.9 unless marked; ranges over the three input orders)

| | D_R | D_R_flat | Merge work / rebuild (dcs), R5 / R10 | Layer-0 degree (rebuild) |
|---|---|---|---|---|
| SIFT1M RGTM, R5 / R10 | 0.16 / 0.13 | 0.07 / 0.05 | 0.79 / 1.51 | 15.7–15.8 (19.2) |
| SIFT1M CM, R5 / R10 | 0.09 / 0.08 | 0.00 / −0.01 | 1.27 / 2.40 | 17.3–17.6 (19.2) |
| GIST1M RGTM, R5 / R10 | 0.05 / 0.01 | 0.05 / 0.01 | 2.06 / 3.80 | 12.3–12.7 (9.8) |
| GIST1M CM, R5 / R10 | −0.20 / −0.20 | −0.20 / −0.19 | 3.82 / 7.08 | 13.9–14.9 (9.8) |

D_R varies by at most 0.03 between input orders in every cell. RGTM searches for 30–33% of the inserted vertices.

Density lens, GIST1M, after the last merge (0.9):

| | H | H_deg | H_dcs |
|---|---|---|---|
| CM, R5 / R10 | 0.72–0.77 / 0.73–0.74 | 0.94–0.98 / 0.97–0.98 | 1.00–1.04 / 1.03–1.05 |
| RGTM, R5 / R10 | 0.98–1.00 / 0.92–0.95 | 1.17–1.19 / 1.12–1.16 | 1.22–1.24 / 1.24–1.29 |

On SIFT1M, H_deg is within 0.07 of H for both methods: search cost barely depends on density there.

## What we learned
1. **On GIST1M, RNSM's low H is bought density, not better edges.** Both methods leave graphs with 25–52% more edges
   than the rebuild, and their merge work exceeds a rebuild's at every R (2.1–7.1×). Against a rebuild of the same
   density CM is on par (0.94–0.98), and against a rebuild that did the same work it is no better (1.00–1.05).
2. **RGTM's H of about 1 on GIST1M hides erosion.** At equal density it costs 12–19% more to search than a rebuild,
   and 22–29% more per unit of build work; its extra edges compensate for weaker ones.
3. **Skipping searches costs quality where density cannot compensate.** On SIFT1M, CM's full search reaches
   rebuild quality on layer 0 (D_R_flat ≈ 0) while RGTM, searching for a third of the vertices, keeps D_R_flat at
   0.05–0.07. RGTM is the cheaper merge there (0.79× a rebuild at R5), but by R10 its cumulative work (1.51×) already
   exceeds a rebuild.
4. **What RNSM loses by dropping the upper layers is a good entry point.** On SIFT1M, the gap between H and H_flat
   (0.08–0.09 in D_R) comes from the entry vertex: RNSM's exported entry costs 1–12% more to start from than the
   centroid vertex per checkpoint, about 7% on average, while the hierarchy of the reference is worth −2% to +5% at
   1M. On GIST1M both are noise (D_R and D_R_flat agree within 0.01).

The same two methods at BigANN-100M (sequential, R = 5): `../../cluster/rnsm100m/`.
