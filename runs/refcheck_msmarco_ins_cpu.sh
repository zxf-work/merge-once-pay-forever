#!/bin/bash
# Ins-hnsw (lifecycle.py hnsw_insert, the driver of the paper's MS MARCO Ins-hnsw numbers) on MS MARCO shard s00,
# first N rows (default 1M), queries s00_q10k.fbin[:1000], R=5 sequential, order random, default seeds (seed 11), paper
# settings (M16 efc100, --dtype float16 --hnsw_external, --eval_entries both); fresh reference every round. Then
# refcheck_inshnsw.py rebuilds the reference sorted (1 extra build at round 5) and shuffled (seed 12345; rounds 1-4
# once, round 5 twice) and reports H_r / D_R of Ins-hnsw against each.
# Usage: nohup bash ~/mvi_rnsm/stage4_msmarco_ins.sh <PID to wait for | 0> [N] [threads] > ~/mvi_rnsm/refcheck/msmarco_ins/stage4.out 2>&1 &
set -uo pipefail
WAIT=${1:?PID or 0}; N=${2:-1000000}; T=${3:-8}
OUT=$HOME/mvi_rnsm/refcheck/msmarco_ins; CT=$HOME/mvi_rnsm/artifact/results/A/cpu/controls
P=$HOME/mvi/data/msmarco21_cohere1024/f16
log() { echo "$(date '+%F %T') $*"; }
mkdir -p $OUT
if [[ $WAIT != 0 ]]; then log "waiting for PID $WAIT"; while kill -0 "$WAIT" 2>/dev/null; do sleep 600; done; fi
log "start N=$N threads=$T load=$(cut -d' ' -f1-3 /proc/loadavg)"
cd ~/mvi_rnsm/artifact || exit 1
source ~/miniconda3/bin/activate mvi
export OMP_NUM_THREADS=$T
GT=$OUT/gt_s00_n${N}_q1000_k10.npy
if [[ ! -s $GT ]]; then
  python - "$P/s00.f16bin" "$P/s00_q10k.fbin" "$N" "$GT" <<'PY'
import sys, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'bench/python')
from bench.driver import datasets
b, q, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
X = datasets.read_bin_prefix(b, n, np.float16, keep_dtype=True)
Q = np.ascontiguousarray(datasets.read_bin_prefix(q, 1000, np.float32)[:1000], dtype=np.float32)
np.save(out, datasets.knn_blocked(X, Q, 10)[0])
PY
  log "gt rc=$?"
fi
STEM=$OUT/ms_s00_n${N}_sequential_R5
if [[ ! -s ${STEM}_hnsw_insert.json ]]; then
  python bench/driver/lifecycle.py --src raw --base $P/s00.f16bin --queries $P/s00_q10k.fbin --gt $GT --dtype float16 \
    --hnsw_external --n $N --nq 1000 --order random --schedule sequential --R 5 --operators hnsw_insert --fresh_every all \
    --eval_entries both --repeats 1 --snapshot none --threads $T --machine cpu --out $STEM > $STEM.log 2>&1
  log "lifecycle hnsw_insert rc=$?"
fi
DEST=$OUT/refcheck_msmarco_inshnsw_n$N.json
python repro/refcheck/refcheck_inshnsw.py --run ${STEM}_hnsw_insert.json --base $P/s00.f16bin --queries $P/s00_q10k.fbin \
  --threads $T --raw $OUT/inshnsw_raw_n$N.json --out $DEST > $OUT/inshnsw_n$N.log 2>&1
log "refcheck_inshnsw rc=$?"
if [[ $N == 1000000 ]]; then cp $DEST $CT/refcheck_msmarco_inshnsw.json; log "release file written"; fi
log "stage4 done"
