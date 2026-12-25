# Merge Once, Pay Forever?

A benchmark that follows a vector graph index through many merges and measures, at checkpoints along the merge history, how much more
search work it needs than a fresh rebuild of the same data.

This repository holds the code, run commands and result files of the paper

> **Merge Once, Pay Forever? An Experimental Study of Repeated Graph-Index Merging** [Experiment, Analysis & Benchmark]
> Xiaofei Zhang, University of Memphis.

## Key findings

Vector databases such as Lucene and Elasticsearch merge per-segment graph indexes during compaction, so a live index
is the result of a chain of merges. Published merge algorithms are judged on a single merge or on the final graph,
but queries are served by every graph along the way. We ran nine merge operators (including HNSW-Merger, FGIM, RNSM and
cuVS CAGRA's fast merge) over histories of up to 40 merges at 1M vectors and up to 10 merges at 100M (BigANN, DEEP,
1024-d MS MARCO). At every checkpoint we compared the merged graph with a fresh index of the same vectors at equal recall.

- **Judge the whole history, not the final graph.** In one ten-merge SIFT1M history RNSM ends only **1%** above a
  fresh index, yet averages **5.8%** extra search work over the ten merges, above our 5% tolerance
  (`results/A/cpu/rnsm/README.md`). In one BigANN-100M input order, HNSW-Merger with its released settings needs
  **44%** more search work than a fresh index after two merges and **80%** more after five.
- **The extra work comes from missing edges between segments.** In five tests, replacing cross-segment edges with
  links to the exact nearest neighbours removes **51–95%** of the excess; adding random edges makes it worse. A
  cheaper fix is to spend the same merge work differently: giving every incoming vertex a short search of its own cut
  mean overhead from **37% to about 5%** in one SIFT1M history, at the same cumulative merge cost.
- **Choose the operator and the compaction schedule together.** On BigANN-100M at recall 0.9, a merge that shares
  candidate neighbours among vertices (Closure) beats one-at-a-time insertion only below **9.9** queries per inserted
  vector over five merges, and below **6.1** over ten. At eight queries per vector it uses fewer distance
  computations over five merges but more over ten.

Other results:

- **Insertion stays close to a fresh index but costs nearly a full build.** Both insertion methods keep the search
  cost ratio between 0.93 and 1.06 on BigANN-100M and DEEP-100M. On MS MARCO-100M hnswlib insertion ends at 0.94 but
  flat-graph insertion at 1.16. Five merges use 77–86% of one rebuild's distance computations.
- **Not merging is worse.** Searching six unmerged segments independently costs **2.6–5.3×** a rebuild's search work.
- **Cheaper merges can work, at a price that depends on the data.** Our reimplementation of Lucene's merge path
  (JoinPath) averages 2–4% overhead over ten SIFT1M merges for 0.60 of a build (insertion: 0.96). On BigANN-100M
  Lucene's default width of 48 leaves 6–11% overhead; width 96 removes it but costs 0.84 of a build (insertion: 0.86).
  In one BigANN-100M run RNSM ends 10% above a fresh index for 0.75 of a build; its full-search control CM ends 3%
  above for 1.19 (`results/A/cluster/rnsm100m/README.md`).
- **One configuration is not enough to rank merges.** Across 27 build settings insertion stays within about ±2.4% of
  a fresh index and HNSW-Merger always needs 19–59% extra search work, but the operators in between change order.

Two terms are used throughout:

- **H_r**: the merged graph's search cost after merge *r* divided by the rebuild's, at the same recall. 1 means no loss.
- **D_R**: the mean of H_r − 1 over the measured checkpoints of a history of R merges. 0 means no loss.

Cumulative merge costs are the sum over the merges of a history divided by one rebuild of the final index.

## Repository layout

```
bench/          the benchmark harness
  cpp/            C++17 core: flat graph, merge operators, hnswlib wrapper, counters (Python module `mergebench`)
  driver/         Python drivers (lifecycle*.py), histories, metrics, dataset loaders, summaries
  gpu/            cuVS CAGRA driver
  third_party_merge/  patches and wrappers for HNSW-Merger, FGIM and RNSM (their code is fetched, not included)
  tests/          parity test against the Python prototype in mvi/, break-even regression test
exp/            two small protocols on the harness (E5 lifecycle, entry-vertex check)
mvi/            the pure-Python prototype the harness is checked against
data/           dataset download script and checksums (no data)
third_party/    fetch script for hnswlib, HNSW-Merger, FGIM and RNSM
runs/           launch scripts as run, RUN_MAP.md (paper result -> files) and COMMANDS.tsv (command per result file)
results/A/      result JSONs and logs behind every number in the paper, by machine (cpu/, gpu/, cluster/)
plots/          one script per paper figure
repro/          make_figures.sh, check_figures.py, tables/ (one script per table + check_tables.py)
docs/           DETAILS.md (supplementary details, pinned versions), HARNESS_VERSIONS.md (harness build per result)
```

## Quick start

All commands run from the repository root.

### 1. Check the paper's figures and tables from the shipped results (minutes)

```bash
python3 repro/tables/check_tables.py results/A     # Python 3 standard library only
```

This recomputes every cell of the numeric tables from the result JSONs and compares it with the paper. Expected last
line: `133/133 cells OK, 0 not OK`.

```bash
pip install numpy matplotlib
bash repro/make_figures.sh figures
```

This redraws Figures 1–6 into `figures/`, prints every plotted value and checks each one against the result JSONs.
Expected last line: `check_figures: 595 passed, 0 failed`.

To trace one number, open `runs/RUN_MAP.md`: it maps every figure, table and text result to its result files.

### 2. Set up the environment and build

Linux with gcc ≥ 9.4 (OpenMP) is needed for everything beyond step 1.

```bash
conda create -n mvi python=3.11 && conda activate mvi
pip install numpy==2.4.6 faiss-cpu==1.15.1 pybind11==3.1.0 cmake ninja h5py matplotlib
third_party/fetch_third_party.sh                       # hnswlib headers, HNSW-Merger, FGIM and RNSM at the commits we ran
PYTHON=$(which python) bench/build.sh                  # the harness module `mergebench`
bench/third_party_merge/tools/build_third_party.sh     # HNSW-Merger, FGIM and RNSM binaries (about 3 min)
```

The last line is only needed for the published merge codes (HM, HM-port, FGIM, RNSM). For the GPU runs see `bench/gpu/`:
`pip install cuvs-cu12==26.10.0 libcuvs-cu12==26.10.0`, then `bench/gpu/build_gpu.sh`.

### 3. Smoke run on SIFT1M (about 15 minutes)

```bash
export DATA_ROOT=/path/to/data
data/download_datasets.sh $DATA_ROOT sift                       # SIFT1M and siftsmall
python bench/tests/test_parity.py --data_root $DATA_ROOT        # harness vs prototype on siftsmall, about 15 s
```

Five sequential merges, insertion with hnswlib against unmerged segments (about 10 minutes on 8 threads):

```bash
python bench/driver/lifecycle.py --src sift1m --n 1000000 --nq 1000 --data_root $DATA_ROOT --order random \
  --schedule sequential --R 5 --operators hnsw_insert,hnsw_separate --fresh_every all --eval_entries both \
  --threads 8 --out smoke/f2_sift1m_sequential_R5 --machine local
```

The same history with the Lucene-style merge (JoinPath) at beam 48 (about 5 minutes):

```bash
python bench/driver/lifecycle_del.py --src sift1m --n 1000000 --R 5 --nq 1000 --threads 8 --del_frac 0 \
  --data_root $DATA_ROOT --operators lucene_rule --lucene_join_ef 48 --out smoke/joinpath_b48.json --machine local
```

What to expect: insertion has H within a few percent of 1.0 after every merge, the unmerged segments are well above 1,
and JoinPath has D_R between about 0 and +0.03. Multi-threaded builds are not deterministic, so values move by about
±0.01 between runs.

Published merge codes, two merges on a 20K prefix (under a minute; needs `build_third_party.sh`):

```bash
python bench/driver/lifecycle_ext.py --src sift1m --n 20000 --nq 200 --R 2 --threads 4 \
  --operators hm_merge,hm_es,fgim_mgraph --data_root $DATA_ROOT --run_dir smoke/ext_run --out smoke/ext_sift20k_R2
```

It writes one JSON per operator (`smoke/ext_sift20k_R2_{hm_merge,hm_es,fgim_mgraph}.json`). The driver keeps going
when one operator fails and prints `FAILED` for it, so check that every JSON has both merges. Do not go below 20K
vectors here: HNSW-Merger aborts in its second merge at 10K.

### 4. Re-run a paper experiment

`runs/COMMANDS.tsv` holds the exact command recorded in each of the 786 result files, with `$DATA_ROOT`, `$WORK` and
`$OUT` standing for local directories. `runs/RUN_MAP.md` tells you which result files a figure or table uses.

Worked example, the JoinPath point at beam 48 over ten merges on SIFT1M (Figure 2a; about 10 minutes on 16 threads):

```bash
awk -F'\t' '$1 == "results/A/gpu/del/beam_sift1m_R10_b48.json" {print $2}' runs/COMMANDS.tsv     # the recorded command

python bench/driver/lifecycle_del.py --nq 1000 --threads 16 --machine local --del_frac 0 --operators lucene_rule \
  --src sift1m --n 1000000 --R 10 --lucene_join_ef 48 --data_root $DATA_ROOT --out rerun/beam_sift1m_R10_b48.json

python3 - <<'EOF'                                    # D_R at recall 0.9: shipped run vs yours
import json
for f in ('results/A/gpu/del/beam_sift1m_R10_b48.json', 'rerun/beam_sift1m_R10_b48.json'):
    print(f, round(json.load(open(f))['operators']['lucene_rule']['D_R_0.9'], 3))
EOF
```

The shipped value is +0.016; three order seeds give +0.02 to +0.04 in the paper.

Operator names in commands and file names: `insert` = Ins-flat, `hnsw_insert` = Ins-hnsw, `closure` = Closure,
`lucene_rule` = JoinPath, `hm_merge` = HM, `hm_es` = HM-port, `fgim_mgraph` = FGIM, `rnsm` = RNSM (`rnsm_ngm`: its
baseline CM, where every vertex searches; in the paper at BigANN-100M only), `hnsw_separate` = unmerged segments.
The scripts in `runs/` are the launchers we used, kept as run; they show thread counts and job sizes but use our
directory layout. For the 100M runs start from `runs/README_staging.md`.

### 5. Per-query traces

The per-query files behind the bootstrap intervals and the tail analysis (1,876 `.npz` files, 124 MB) are a release
asset, not part of the repository:

```bash
curl -L -O https://github.com/zxf-work/merge-once-pay-forever/releases/download/traces-v1/per_query_traces.zip
unzip per_query_traces.zip        # run at the repository root; files land in results/A/.../pq/
curl -L -O https://github.com/zxf-work/merge-once-pay-forever/releases/download/traces-v1/per_query_traces_rnsm.zip
unzip per_query_traces_rnsm.zip   # RNSM runs (700 files, 47 MB): results/A/cpu/rnsm{,_rerun}/pq/
curl -L -O https://github.com/zxf-work/merge-once-pay-forever/releases/download/traces-v1/per_query_traces_rnsm100m.zip
unzip per_query_traces_rnsm100m.zip   # RNSM at BigANN-100M (22 files, 0.8 MB): results/A/cluster/rnsm100m/pq/
python bench/driver/ci.py results/A/gpu/r1/e1/beam_sift1m_R10_b48_s12.json \
  results/A/gpu/r1/e1/beam_sift1m_R10_b48_s13.json --pq_dir results/A/gpu/r1/e1/pq
```

`ci.py` prints the 95% query-bootstrap intervals of H and D_R and the spread over order seeds; `--pq_dir` names the
directory that holds the runs' `.npz` files. New runs write their own traces with `--per_query DIR`.

## Data

All datasets are public and none is included. `data/download_datasets.sh DATA_ROOT [sift gist glove deep10m openai]`
fetches the 1M–10M sets. The 100M sets (BigANN and DEEP prefixes, MS MARCO v2.1 Cohere embeddings) are staged inside
the cluster jobs by `runs/stage_lib.sh`, which downloads, converts and computes ground truth; `runs/README_staging.md`
describes it. `data/SHA256SUMS` lists checksums of the files we ran on.

## Hardware and runtimes

| Label in `results/A/` | Machine | Used for |
|---|---|---|
| `cpu` | Intel Xeon W-2255 (10 cores / 20 threads), 188 GB | runs up to 10M; every time-based result |
| `gpu` | 2× Intel Xeon Silver 4210, 93 GB, NVIDIA Quadro RTX 6000 24 GB | cuVS CAGRA; some 1M CPU runs |
| `cluster` | Slurm nodes, 2× AMD EPYC 7513 (64 cores), 515 GB | all 100M runs, the 1M operator matrix, diagnosis |

Distance computations do not depend on the machine; wall-clock numbers do and are reported per machine. `results/A/local_mac/`
holds one analysis output computed on a laptop from the per-query traces; `datasets/` and `summary/` hold dataset
statistics and the 1M matrix summary.

| Experiment | Runtime |
|---|---|
| SIFT1M, five merges, Ins-hnsw + unmerged (step 3) | about 10 min on 8 threads |
| SIFT1M, five merges, adding Ins-flat and Closure | about 1 h on 8 threads |
| BigANN-100M, tiered, five merges, four operators | 7.1 h on one 64-core node |
| DEEP-100M, tiered, five merges | 10.0 h |
| BigANN-100M, sequential, ten merges | 14.7 h |
| MS MARCO-100M (1024-d), five merges, one operator | 6.2–8.9 h |

Every result JSON records its own wall times, so the runtime of any other run can be read there.

## More documentation

- `runs/RUN_MAP.md`: paper figure, table or text result → result files and launch script.
- `docs/DETAILS.md`: supplementary method and result details, pinned software versions.
- `docs/HARNESS_VERSIONS.md`: which harness build produced which result file, and the checks between builds.
- `bench/README.md`: harness internals. `bench/third_party_merge/README.md`: patches and build flags of the published
  codes. `plots/README.md` and `repro/tables/README.md`: figure and table scripts.

Not in the repository: datasets, third-party code (both fetched by scripts), saved graphs (regenerate with
`--save_graph`), and the per-query traces (step 5).

## Third-party components

Fetched by `third_party/fetch_third_party.sh` and used under their own licences; none is redistributed here.

| Component | Version | Licence |
|---|---|---|
| [hnswlib](https://github.com/nmslib/hnswlib) | 0.8.0 | Apache-2.0 |
| [HNSW-Merger](https://github.com/Kimchuls/HNSWMerger) | commit `88f6b71` | Apache-2.0 |
| [FGIM](https://github.com/Mingle-2012/pg-fast-merging) (pg-fast-merging) | commit `ac60860` | MIT |
| [RNSM](https://github.com/JingLiuchang/hnsw-merge) (hnsw-merge) | commit `854e68e` | Apache-2.0 |
| [NVIDIA cuVS](https://github.com/rapidsai/cuvs) | 26.10.0 wheels | Apache-2.0 |

Our patches to HNSW-Merger and FGIM fix three crashes and add one environment switch; their algorithms are unchanged,
and RNSM's merge code runs unpatched
(`bench/third_party_merge/README.md`). Full commit hashes are in `docs/DETAILS.md`.

## Licence

Apache-2.0 (`LICENSE`, `NOTICE`). © 2026 Xiaofei Zhang, University of Memphis.
