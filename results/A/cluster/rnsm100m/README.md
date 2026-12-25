# RNSM at BigANN-100M (sequential schedule, R = 5)

## What we evaluate and why
At 1M (`../../cpu/rnsm/`), RNSM's results depend on the dataset: on SIFT1M, RGTM erodes moderately and CM stays
near a rebuild, while on GIST1M both buy their low H with extra edges. This run asks whether the SIFT-like picture
holds at the scale of our core 100M runs, where HM erodes most (H = 1.80 against its own rebuild).

## How
- `bench/driver/lifecycle_ext.py --src bigann100m --n 100000000 --R 5 --nq 1000 --threads 64 --merge_threads 64
  --operators <rnsm|rnsm_ngm> --fresh_every 5 --per_query <dir>`. One job per operator, one 64-core node each,
  input order 11, M = 16, ef_construction = 100, RNSM parameters at the driver defaults (as at 1M).
- One fresh hnswlib reference, at merge 5 only. H is also divided by two pools of earlier dataset-order rebuilds
  (`pools.json`, sources under `results/A/cluster/big/`): 14 rebuilds of all 100M vectors (merge 5), and 3 rebuilds of
  the 50M live set at merge 2.
- `val100.py RUN_JSON PQ_DIR pools.json OUT_JSON` recomputes every cost from the per-query npz (1000 queries) and
  checks it against the JSON: merged graph from its own entry and on layer 0 from the centroid vertex (`flat`) at every
  merge, the reference pair, and H / H_flat at merge 5. Outputs: `val_bigann100m_rnsm{,_ngm}.json`, both `all_ok`.
- Per-query traces: `per_query_traces_rnsm100m.zip` (unzip at the repository root; files land in
  `results/A/cluster/rnsm100m/pq/`).
- RGTM's own merge-5 reference traces were overwritten by the CM run; its own-reference curve is kept in the JSON;
  the pooled H does not depend on them. (Both jobs wrote the reference under the same file name; the driver now adds
  the operator list to reference trace names. `val100.py` falls back to the JSON curve when the traces on disk do not
  match it, and says so in `checks.ref_source`. The RGTM validation output here was produced before the overwrite.)

## Results (recall 0.9 unless marked; single run, one input order)

| | RGTM | CM |
|---|---|---|
| H, merge 5, against the 14-rebuild pool: mean [range] | 1.102 [1.085, 1.128] | 1.030 [1.014, 1.054] |
| H, merge 5, against its own rebuild | 1.138 | 1.045 |
| H_flat, merge 5 (layer 0, from the centroid vertex) | 1.102 | 1.009 |
| H, merge 2, against the 3 rebuilds of the 50M live set | 1.232 [1.227, 1.236] | 1.083 [1.078, 1.086] |
| Cumulative merge work / one rebuild: dcs, CPU | 0.752, 0.811 | 1.194, 1.239 |
| Layer-0 degree after merge 5 (every rebuild: 21.8) | 18.49 | 19.67 |
| Entry factor (flat / from-entry cost, same graph), merges 1–5 | 0.99–1.01 | 0.95–1.01 |
| Wall time, peak RSS | 3 h 20 min, 188 GB | 3 h 30 min, 188 GB |

At recall 0.95 the merge-5 pooled H is 1.153 (RGTM) and 1.017 (CM). At 0.99 both curves are within two ef steps
of their recall ceiling (0.995), where linear interpolation is coarse; CM's H there (0.94) is not informative.

## What we learned
1. **At 100M, RNSM behaves as on SIFT1M, not as on GIST1M.** Both methods leave graphs sparser than every rebuild
   (10–15% fewer layer-0 edges), so unlike HM (denser than the rebuild) their H is not bought with extra edges.
2. **Merge quality follows merge work.** CM searches for every vertex, spends 1.19 rebuilds over five merges and ends
   3% above the pooled rebuild; RGTM searches for a third of them, spends 0.75 and ends 10% above. Neither reaches
   rebuild quality for well under a rebuild's work, and both erode far less than HM at the same scale.
3. **The missing hierarchy costs little at this scale.** From the merged graph's own entry or from the centroid vertex,
   cost differs by at most 5% at any merge, and by about 1% at merges 4–5, against 1–12% per checkpoint on SIFT1M.
4. **Single-rebuild noise is about 2–3% here.** The two runs' own rebuilds (same live set and order, different
   thread schedules) differ by 1.7%, and the 14-rebuild pool spans 4%; this is why H is reported against the pool.
