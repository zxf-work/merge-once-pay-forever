# Result-to-paper map

Every result file under `results/A/` records the command that wrote it; `runs/COMMANDS.tsv` lists them all (820 files,
regenerate with `python3 repro/list_commands.py results/A`). The scripts in `runs/` are the launchers we used: they
call those commands in sequence with the thread counts and machine roles of the paper. They are kept as run, so they
use our directory layout (`~/mvi*` checkouts, a conda environment `mvi`, `${SHARED_ROOT}` on the cluster); to re-run
an experiment, take its command from `COMMANDS.tsv`, where `$DATA_ROOT`, `$WORK` and `$OUT` stand for local directories. Machine directories:
`cpu/` = CPU workstation (Intel Xeon W-2255, 10 cores / 20 threads, 188 GB), `gpu/` = GPU server (2x Xeon Silver 4210, Quadro RTX 6000 24 GB; its CPU side for some CPU runs), `cluster/` = Slurm nodes (2x AMD EPYC 7513,
64 cores; every ≥100M run). `jobNN` in a path is an anonymised Slurm job.

## Figures and tables

| Paper | Regenerate | Inputs (under `results/A/`) | Produced by (`runs/`) |
|---|---|---|---|
| Figure 1 (trajectories at 100M) | `plots/fig1_trajectories.py` | `cluster/big/big_{bigann100m,deep100m}_*`, `cluster/msmarco100m/`, `cluster/f2ext/f2ext_bigann100m_*`, `cluster/big_bigann100m_sequential_R5_lucene_rule*.json`, seeds 12/13: `cluster/r1/` | `big_submit.sh` + `big_cluster.sbatch` (+ `stage_lib.sh`, see `README_staging.md`) |
| Figure 2 (merge width; width by dataset and size; coverage) | `plots/fig3_beam_coverage.py` | `gpu/del/beam_sift1m_R{5,10}_b*.json` + seeds `gpu/r1/e1/`, `cpu/beam/`, `gpu/sweep/gist1m_M16_e200_lucene_b*.json` + seeds `gpu/e1b/`, `gpu/sweep/bigann10m_M16_e100_del.json` + seeds `gpu/e1b/`, `cluster/big_*_lucene_rule*.json` + seeds `cluster/r1/`, `cpu/del/{beam_closure,cs,cov1}_*` | `beam_gpu.sh`, `e1_gpu.sh`, `e1b_gpu.sh`, `run_beam_cpu.sh`, `closure_search_cpu.sh`, `cover_cpu.sh`, `big_cluster.sbatch` |
| Figure 3 (build-parameter grid) | `plots/fig4_param_grid.py .` | `*/sweep/*.json` | `sweep_cluster.sbatch`, `sweep_del.sh`, `sweep_ext.sh`, `sweep_lists.sh` |
| Figure 4 (deletes) | `plots/fig6_deletes.py` | `cpu/del/del_sift1m_*`, `cpu/del10m/`, `gpu/del/del_gist1m_*`, seeds `cpu/e1b/del_*`, `gpu/e1b/del_*` | `del_cpu.sh`, `c6_queue.sh`, `gpu_chain_1112.sh`, `gpu_chain_1113.sh` |
| Figure 5 (HM lambda and RNSM: D_R against cumulative merge CPU) | `plots/fig2_cost_frontier.py` | `cluster/e3/f2ext/`, `cluster/f2ext/`, seeds `cluster/r1/`, `cpu/r1/e3/`, `cpu/r1/dl/` (published rule), `cpu/f2ext/*_hm_merge.json`, `cpu/r1/e1/f2ext_*_hm_merge.json`, `cpu/rnsm/*_rnsm.json`, `cpu/rnsm_rerun/*_rnsm.json` | `big_cluster.sbatch`, `f2time_cluster.sbatch`, `r1_cluster_submit.sh`, `dl_cpu.sh`, `rnsm_cpu.sh`, `rnsm_rerun_cpu.sh` |
| Figure 6 (break-even) | `bench/driver/c5_breakeven.py` then `plots/fig5_breakeven.py` | lifecycle JSONs of Figures 1, 4 and the 1M matrix; `gpu/cagra/` | (analysis only) |
| Table 1 (published statements vs this study) | — | summarises numbers of §4–§7 (rows below) | — |
| Table 2 (operators) | — | no measured values | — |
| Table 3 (datasets, LID) | `repro/tables/tab_datasets_lid.py` | `datasets/*.json` | `bench/driver/dataset_stats.py` |
| Table 4 (capped histories) | `repro/tables/tab_capped.py` | `cluster/e8/` | `r1_cluster_submit.sh` (E8 entries) |
| Table 5 (cuVS CAGRA) | `repro/tables/tab_gpu.py` | `gpu/cagra/` | `gpu_chain_1112.sh`, `gpu_chain_1113.sh` (`bench/gpu/cagra_lifecycle.py`) |
| Table 6 (repairs) | `repro/tables/tab_interventions.py` | `cluster/diag/`, `cluster/diag/gist_rerun/` | `diag_cluster.sbatch`, `diagD_cluster.sbatch` |
| Table 7 (coverage and candidate source) | values of Figure 2(c) (`plots/fig3_beam_coverage.py`) | `cpu/del/beam_closure_sift1m_R10_sf0.20.json`, `cpu/del/cs_sift1m_R10_sf0.20_b8.json`, `cpu/del/cov1_sift1m_R10_{closure,cs_b8}.json` | `closure_search_cpu.sh`, `cover_cpu.sh` |
| Table 8 (one merge at BigANN-100M) | `repro/tables/tab_cost.py` | `cluster/big/big_bigann100m_sequential_R5_{insert,hnsw_insert,closure}.json`, `cluster/pc64_bigann100m_sequential_R5_closure.json`, `cluster/big_bigann100m_sequential_R5_lucene_rule{,_b96}.json`, `cluster/f2ext/f2ext_bigann100m_sequential_R5_{hm_merge,hm_es}.json` | `big_cluster.sbatch`, `f2time_cluster.sbatch` |

`bash repro/make_figures.sh` regenerates all six figures; `python3 repro/tables/check_tables.py results/A` recomputes
Tables 3–6 and 8 and compares every cell with the paper (138/138 cells).

## Text results by section

| Section / result | Inputs (under `results/A/`) | Produced by (`runs/` or driver) |
|---|---|---|
| §3 entry-vertex confound (20K) | `cpu/entry_check_sift1m_n20000.json` | `exp/eab_entry_check.py` |
| §3 interpolation and tail checks | per-query traces (release asset, see README step 5); `cpu/tail/`, `gpu/tail/` | `bench/driver/tail_erosion.py` |
| §3 tail check: per-query cost-to-reach | per-query traces (release asset); outputs `local_mac/tail/tail_reach.{json,txt}` | `bench/driver/tail_reach.py` |
| §3 noise, own vs common entry vertex (MS MARCO-100M) | `cluster/msmarco100m/` | `big_cluster.sbatch` |
| §3.3 reference insertion order (sorted vs shuffled vs leaf-blocked ids; hnswlib references; MS MARCO shard s00 1M) | `cpu/controls/refcheck_{sift1m,gist1m,msmarco}.json`, `cpu/controls/refcheck_msmarco_inshnsw.json` (Ins-hnsw vs sorted and shuffled references) | `repro/refcheck/refcheck_build.py` then `repro/refcheck/refcheck_export.py`; `repro/refcheck/refcheck_inshnsw.py` after `bench/driver/lifecycle.py` hnsw_insert (SIFT/GIST hnswlib builds by an earlier copy of the same build logic) |
| §3.3 MS MARCO-100M references in shuffled order (merges 2 and 5; one extra dataset-order rebuild at merge 5) | `cluster/msmarco100m/ref_shuffled_msmarco100m_r{2,5}.json` | `runs/msm100_refs.sh` in `big_cluster.sbatch`, then `repro/refcheck/make_ref_shuffled.py` |
| §3.3 density-matched references (H against a rebuild of equal layer-0 degree or equal build work; SIFT1M, GIST1M, DEEP1M) | `cpu/controls/matched_ref_{sift1m,gist1m,deep1m}.json`; raw `ef_construction` sweeps in `cpu/controls/raw/` | `repro/refcheck/refcheck_build.py --M --efc` (sweeps), then `repro/refcheck/matched_ref_all.sh` (`matched_ref.py`) |
| §3 reference spread at 10M and 100M: every H re-based on the mean of all reference builds of its live set, family and insertion order (robustness check) | `cluster/rebase/rebased_refs.json` | `python3 repro/refcheck/rebase_refs.py results/A results/A/cluster/rebase/rebased_refs.json` |
| §3 dcs vs time, per-computation cost | `cluster/diag/`, `cluster/numa_val/` | `diag_cluster.sbatch`, `numa_validate_cluster.sbatch`, `readback_probe_cluster.sbatch` |
| §3 / §4 spread over input orders and query-bootstrap intervals (E1/E2) | `cluster/r1/`, `cpu/r1/`, `gpu/r1/`, `cpu/e1b/`, `gpu/e1b/` (`ci_*.json`) | `r1_cluster_submit.sh`, `e1_cpu.sh`, `e1_gpu.sh`, `e1b_cpu.sh`, `e1b_gpu.sh`; `bench/driver/ci.py` |
| §4 1M operator matrix (sequential / tiered / leveled, R up to 40) | `cluster/f2_*`, `cpu/f2_sift1m_*`, `summary/f2_rounds.csv` | `f2_cluster_submit.sh` + `f2_cluster.sbatch`, `f2_cpu_matrix.sh`; `bench/driver/collect.py` |
| §4 100M histories (BigANN, DEEP, MS MARCO) | `cluster/big/`, `cluster/msmarco100m/`, `cluster/msmarco10m_diag/` | `big_submit.sh`, `big_cluster.sbatch` |
| §4 published merges (HM, HM-port, FGIM, RNSM) | `cpu/rnsm/` (RNSM: RGTM `rnsm`, CM `rnsm_ngm`; `ci_rnsm_1m.json`), `cpu/rnsm_rerun/` (identical reruns, CPU-time noise control, `cpu/rnsm/CPU_NOISE.md`), `cpu/f2ext/`, `cluster/f2ext/`, `cluster/f2time/`, `cpu/f1/`, `cluster/f1/` | `f2ext_cpu.sh`, `f2time_cluster.sbatch`, `f1_build_and_100k.sh`, `f1_chain2.sh`, `f1_lowload.sh`, `f1_export.sh`, `big_cluster.sbatch` (100M, 10M); drivers `bench/driver/lifecycle_ext.py`, `bench/driver/oneshot.py` |
| §4 HM λ schedules (E3) | `cluster/e3/`, `cpu/r1/e3/` | `r1_cluster_submit.sh` (e3), `e1_cpu.sh` |
| §4 HM published dynamic λ (1M, three input orders) | `cpu/r1/dl/` (`ci_dl.json`) | `dl_cpu.sh`; `bench/driver/ci.py` |
| §4 unmerged search, shared bound (E4; not used in the paper's text) | `cpu/e4/` | `e4_cpu.sh` |
| §4 capped histories (E8) | `cluster/e8/` | `r1_cluster_submit.sh` |
| §4 GPU merging | `gpu/cagra/` | `gpu_chain_1112.sh`, `gpu_chain_1113.sh` |
| §5 where the extra work goes, repairs | `cluster/diag/` | `diag_cluster.sbatch`, `diagD_cluster.sbatch`; `bench/driver/diagD_summary.py` |
| §5 / §6 merge width (`beam` sweeps, HM-port width) | `gpu/del/beam_*`, `cpu/beam/`, `gpu/e1b/` (GIST1M seeds) | `beam_gpu.sh`, `e1_gpu.sh`, `e1b_gpu.sh`, `run_beam_cpu.sh`, `run_beam_gist_cpu.sh` (HM-port beam; its source tree: `third_party/fetch_third_party.sh`) |
| §5 coverage and candidate source | `cpu/del/{cs,cov1,cov2,gist_R10}_*` | `closure_search_cpu.sh`, `cover_cpu.sh`, `gist_pair_cpu.sh`, `gist_reach_cpu.sh`, `gist_degmatch_cpu.sh` |
| §7 parallel Closure | `cpu/pc/`, `cluster/pc*_closure.json`, `cluster/job*/phases.json` | `big_cluster.sbatch` (pc runs) |
| §6 build-parameter grid | `*/sweep/` | `sweep_*`; `bench/driver/sweep_table.py` |
| §7 merge cost axes | `cluster/big/`, `cluster/f2time/`, `cluster/pc*` | `f2time_cluster.sbatch`, `big_cluster.sbatch` |
| §6 deletes, updates, tombstones | `cpu/del/`, `cpu/del10m/`, `gpu/del/`, `cpu/e1b/`, `gpu/e1b/` | `del_cpu.sh`, `c6_queue.sh`, `gpu_chain_111{2,3}.sh`, `e1b_*`; `bench/driver/del_summary.py` |
| §7 break-even | `results/derived/A_c5_breakeven_{0.9,0.95}.md` | `bench/driver/c5_breakeven.py` |

## Harness checks (not paper results)

| What | Files (under `results/A/`) | Produced by |
|---|---|---|
| E5 protocol on the first harness build; the 20K file is the reference of the build-equivalence check in `docs/HARNESS_VERSIONS.md` | `cpu/e5_sift1m_*`, `cpu/logs/` | `cpu_e5_sift1m.sh` (`exp/eab_e5_lifecycle.py`) |
| Storage and scaling checks quoted in `bench/README.md` (uint8 / int8 / float16 storage, thread scaling, in-place insertion, GIST reachability) | `cpu/m25/` | harness calls described in `bench/README.md` |
| GPU index integrity check (dataset rows of the cuVS index after build and merge) | `gpu/cagra/*_verify.*`, `gpu/cagra/verify/` | `bench/gpu/verify_after.sh` |
| Run logs | `cluster/logs/`, `*/…/*.log`, `job*/slurm.out` | the launchers above |
