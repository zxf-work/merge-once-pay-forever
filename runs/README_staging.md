# Staging for the 100M cluster jobs

Files: `stage_lib.sh` (sourced helpers), `big_cluster.sbatch` (template), `big_submit.sh` (builds/prints/submits).
These are the scripts behind every 100M run in the paper. They are written for our Slurm cluster (node-local `/tmp`,
a shared results directory `${SHARED_ROOT}`, a checkout in `~/mvi`); adapt the paths and the `#SBATCH` lines to your site.

```
bash runs/big_submit.sh --dataset deep100m --schedule sequential --R 5 \
     --operators insert,closure,hnsw_insert,hnsw_separate [--node node01] [--fp32-control] \
     [--cmd '...'] [--cache cluster:${SCRATCH}/mvi_cache] [--cache-push] [--dry-run]
```
`--dry-run` prints the sbatch line, the CMD and every staging command. Parameters travel in the inherited environment
(`--export=ALL`), so commas in `CMD`/`--operators` are safe. `sift1b` and `--fp32-control` add `--nodelist=node01`.

## What a job does
1. **Preflight**: `df -h /tmp /shared`; needs >= 400 GB free on node-local `/tmp` (500 GB for msmarco100m, 750 with `--fp32-control`);
   test write to `${SHARED_ROOT}/results`; `WORK=/tmp/mvi_$SLURM_JOB_ID`; an EXIT/TERM trap always copies results back, then removes WORK.
2. **Stage** into `$WORK/data/<name>/`: public hosts, sizes checked exactly. Prefixes (bigann100m/10m, deep100m) use 2 GiB HTTP-range
   chunks, 4 in parallel, resumed per chunk by byte offset (curl cannot combine `-C -` with `-r`; HTTP 206 is required), then concatenated.
   Whole files (queries, GT, sift1b base, MS MARCO shards) use `curl -L --retry 5 -C -`. MS MARCO: see the section below.
   For bigann* a loader-layout symlink dir `data/bigann/` (`bigann_base.100M.u8bin`, ...) is created.
3. **Gate**: deep100m and bigann100m run `verify_prefix_gt.py` (32 threads) and abort unless `VERDICT PASS`. verify_prefix_gt.py reads float32
   only, so the bigann u8 prefix is first widened to a temporary 51 GB fbin (deleted afterwards); its distance check assumes squared-L2 GT
   distances, so a FAIL on bigann100m should be looked at before trusting it. Other datasets: header + size checks only.
4. **Run**: `bash -c "$CMD"` with `DATA_ROOT=$WORK/data`, `OUT=$WORK/out`. Default CMD is a `bench.driver.lifecycle` line
   (`--snapshot none --threads 64 --machine cluster`); deep100m/sift1b/msmarco use `--src raw` with the staged files; msmarco uses the in-job GT.
5. **Copy-back**: `$WORK/out` -> `${SHARED_ROOT}/results/A/cluster/` if < 5 GB (else JSON + logs only, no traces), always `rsync -a` to
   `cpu-server:~/mvi/results/A/cluster/` (size and time printed). `job_<id>/phases.json` records per-phase seconds, `du` of data/out/results and /tmp free.

## Measured rates (2026-11-06) and expected staging time
node->HF 73 MB/s, node->fbaipublicfiles 57 MB/s, node->login /scratch (cache) 67 MB/s, cpu->cluster 10 MB/s, cluster->cpu ~10 MB/s.

| dataset | bytes | download | extra | total (fresh) | from cache |
|---|---|---|---|---|---|
| bigann10m | 1.3 GB | <1 min | - | ~1 min | - |
| bigann100m | 12.8 GB | ~4 min | gate: widen + brute force ~10-20 min (est.) | ~20 min | ~3 min + gate |
| deep100m | 38.4 GB | ~9 min | gate ~10-20 min (est.) | ~25 min | ~10 min + gate |
| sift1b | 128 GB | ~40 min | headers | ~40 min | ~32 min |
| msmarco10m | 23 GB fp16 | ~5 min | convert ~1 min + GT ~1 min | ~8 min | ~6 min (20.5 GB) |
| msmarco100m | 207 GB fp16 | ~47-50 min | convert ~10 min (16 threads) + GT ~5-10 min (64 threads), both est. | ~65-75 min | ~51 min (205 GB, GT cached too) |

Copy-back to cpu at 10 MB/s: 1 GB = ~2 min; keep traces lean.

## MS MARCO (msmarco10m, msmarco100m): fp16 route + in-job GT
Source: HF `Cohere/msmarco-v2.1-embed-english-v3` (embeddings Apache-2.0), `passages_npy/msmarco_v2.1_doc_segmented_NN.npy`,
fp16 (n_i, 1024). msmarco10m = shards 00-05 (11.38M rows), first 10M base rows; msmarco100m = shards 00-52 (101.27M rows), first 100M.
1. **Download** into `$WORK/raw/<ds>/`: 8 shards in parallel (`MARCO_STREAMS`), `curl -C -` into `.part`, size must equal the
   HTTP Content-Length (a shard without a Content-Length fails), then `marco_check` (fp16, d=1024, bytes == header, rows >= n+10K).
2. **Convert** (`convert_text_embeddings.py --normalize --dtype float16 --workers 16`): rows L2-normalised in fp32, cast to fp16 ->
   `base.f16bin` (int32 n, int32 d, fp16 rows; 100M = 204.8 GB); 10K seeded held-out queries (seed 0, from the first n+10K rows,
   removed from the base) -> `query.fbin` (fp32); `base.f16bin.meta.json` (rows per shard, seed, licence, normalisation) and
   `.qidx.npy`. Shards are memory-mapped, at most 16 chunks of 131072 rows in flight. Raw shards are deleted afterwards
   (peak /tmp = 207 + 205 GB).
3. **GT** (`text_gt.py --nq $NQ --k 100 --block 2000000 --threads 64`): exact squared-L2 top-100 of the first NQ (=1000) queries,
   fp16 blocks converted to fp32, `faiss.knn`, running top-116, then exact float64 re-score of the 116 candidates
   -> `gt.q1000.k100.ibin` (big-ann: int32 nq, int32 k, uint32 ids, float32 dists) + `.json` (timings).
   meta + GT json are copied to `$WORK/out/staging_<ds>/`.
4. **Run**: `--src raw --base base.f16bin --queries query.fbin --gt gt.q1000.k100.ibin --dtype float16 --hnsw_external`. The job log
   prints `CMD --estimate --d 1024` first: 100M, four operators, 64 threads = **307 GB** (vectors 191, FlatGraphs 38, hnswlib links
   60, visited lists 12, GT block 4); without `--hnsw_external` it would be 877 GB.
5. `--fp32-control` (node01): same steps with `--dtype float32` -> `base.fbin` (409.6 GB) and GT over it; CMD `--dtype float32`.
Checked on the `cpu` machine: shard 00 -> 1.75M-row f16bin is bit-identical to normalise+cast of the source rows; text_gt on a
200K slice equals a float64 brute force (all 200 x 100 ids, dists within 6e-8); a 200K `--dtype float16 --hnsw_external` lifecycle
smoke ran (260 s, 8 threads).

## Cache policy
Optional and off unless `CACHE=cluster:${SCRATCH}/mvi_cache` (login-node local disk).
Layout `<cache>/<dataset>/<file>`. A job pulls with `scp` (67 MB/s) only if every artefact exists and size checks pass, else downloads.
`CACHE_PUSH=1` (`--cache-push`) pushes the staged artefacts after a *fresh* download+conversion (msmarco: `base.f16bin`,
`query.fbin`, `gt.q<NQ>.k100.ibin`; the fp32 file is never cached). Cache failures are warnings; the gate still runs on cached data.
`/shared` receives only results (quota ~200 GB, ~36 GB headroom).
