# Table regeneration

Stdlib-only Python 3. Each script takes the results root as its first argument (default: `results/A` under the
package root) and prints the table as aligned text. Run from the package root:

```
python3 repro/tables/tab_datasets_lid.py results/A
python3 repro/tables/tab_gpu.py results/A
python3 repro/tables/tab_capped.py results/A
python3 repro/tables/tab_interventions.py results/A
python3 repro/tables/tab_cost.py results/A          # --latex prints the table as LaTeX
python3 repro/tables/check_tables.py results/A   # compares every cell with the paper (138 cells), prints OK/MISMATCH/MISSING
```

All H values are recomputed from the stored recall/cost curves with the matched-recall interpolation of
`bench/driver/metrics.py::interp_cost_at_recall` (reimplemented in `_common.py`). If a recomputed value differs from
the value stored in the JSON, a `NOTE` line goes to stderr. `_common.py` holds the shared helpers.

Script -> paper table: `tab_datasets_lid.py` = Table 3, `tab_capped.py` = Table 4, `tab_gpu.py` = Table 5,
`tab_interventions.py` = Table 6, `tab_cost.py` = Table 8 (`tab:cost`). Table 7 (coverage and candidate source) has
four D_R values and four cost ratios; they are plotted in Figure 2(c) and checked by `repro/check_figures.py`.
The paper's source is not in this repository; `check_tables.py` holds the values printed in the paper.

## tab_datasets_lid.py: paper Table 3, `tab:datasets` (d and LID columns)
- Inputs: `datasets/{sift1m_n1000000, gist1m_n1000000, deep1m_n1000000_lid, glove100_n1183514_lid,
  bigann10m_n10000000_lid, bigann100m_n100000000_lid, deep100m_n100000000_lid, msmarco21_cohere1024_n200000}.json`.
- LID = `lid_mle_k20`, one decimal. d = `dim` (`d` in the MS MARCO file).
- n, Type and Metric are dataset facts and are not stored in these files. They are printed as text and not checked.

## tab_gpu.py: paper Table 5, `tab:gpu` (cuVS CAGRA, R=5, degree 64)
- Inputs: `gpu/cagra/cagra_sift1m_n1000000_R5_deg64.json`, `cagra_gist1m_n1000000_R5_deg64.json`,
  `cagra_bigann10m_n5000000_R5_deg64.json`.
- H r1 / r5 (FASTENER) and H r5 (REBUILD) are taken at recall 0.9: `eval[r][chain].cpu_curve` against
  `eval[r].fresh.cpu_curve`, in CPU dcs. The stored value is `eval[r][chain].H_r["0.9"]`.
- H_gpu r5 is taken at recall 0.95: `eval[5].fastener.gpu_curve` against `eval[5].fresh.gpu_curve`, in seconds per
  10K-query batch. The stored value is `H_r_gpu["0.95"]`.
- cost = `chains[chain].lines[round].merge_s` / `chains.fresh.lines[round].build_s`, printed as min--max over
  rounds 1..5.

## tab_capped.py: paper Table 4, `tab:capped` (BigANN-100M, capped tiered)
- Inputs: `cluster/e8/e8_bigann100m_tc{10m,20m}_L40_hnsw_insert.json` (Ins-hnsw),
  `cluster/e8/e8_bigann100m_tc{10m,20m}_L40_lucene_rule_b48.json` (JoinPath) and
  `cluster/e8/f2ext/e8_bigann100m_tc{10m,20m}_L40_hm_merge.json` (HM).
- Block `final_live_set`. It is top-level in the hnsw_insert and hm_merge files and under
  `operators.lucene_rule.final_live_set` in the lucene_rule files.
- H_tot = `merged.separate.curve` / `fresh_full.ev.curve`.
- H_seg = `fresh_segs.separate.curve` / `fresh_full.ev.curve`.
- H_ero (the paper's H_mrg) = `merged.separate.curve` / `fresh_segs.separate.curve`.
- All three are computed at recall 0.9 and at 0.99. They are cross-checked against
  `final_live_set.H.{H_total,H_segments,H_erosion}`.

## tab_interventions.py: paper Table 6, `tab:interventions` (repairs after five merges)
- recovery = (H0 - H_after) / (H0 - 1).
- Closure SIFT1M: `cluster/diag/diag_sift1m_seqR5_closure_r5.json`. H0 = `merged.curve` / `fresh.curve`. The
  repairs are `interventions.{a, c, d_last, d_oldest}.curve`.
- HM SIFT1M is `cluster/diag/diagD_sift1m_seqR5_ext_hm_merge.json`. HM-port SIFT1M is `..._ext_hm_es.json`.
- HM GIST1M and HM-port GIST1M are `cluster/diag/gist_rerun/diagD_gist1m_seqR5_ext_{hm_merge,hm_es}.json`.
- For all four HM columns, round 5 is `per_round["5"]`. H0 = `merged.curve` / `fresh.curve`. The repairs are
  `interventions.{"a=", "b:merge_cross", c, d_last, d_oldest}.curve`.
- Every column at recall 0.9, as the caption states. The SIFT1M runs were set up with recall 0.95 as their primary
  target (their stored `recovery` values are at both targets); the script also prints the SIFT1M columns at 0.95 as a
  diagnostic.
- Rows map to interventions as follows:
  - Exact cross-segment neighbours: `a` for Closure, `a=` for the HM columns.
  - Replace only merge-made cross edges: `b:merge_cross`.
  - Random edges: `c`.
  - Re-insert newest segment: `d_last`.
  - Re-insert oldest segment: `d_oldest`.
