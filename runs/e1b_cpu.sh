#!/bin/bash
# E1b on cpu: seeds 12/13 for
#   1. SIFT1M deletes: R5 p20 uniform, R5 p20 clustered, R10 p20 uniform (seed 11: results/A/cpu/del/del_sift1m_*.json)
#   2. DEEP1M lifecycle R5/R10, flat + hnswlib operators (seed 11 ran on cluster: results/A/cluster/f2_deep1m_*);
#      data = md5-checked copy of cluster ${SHARED_ROOT}/data/deep1b in ~/mvi_r1/ddata (the ~/mvi copy is truncated)
#   3. BigANN-10M deletes R5 p20 uniform (seed 11: results/A/cpu/del10m/del_bigann10m_R5_p20_uniform.json)
# Same arguments as seed 11 plus --order_seed/--seed_all S and per-query output (+ time curve for lifecycle.py).
# Code ~/mvi_r1/new (validated harness ce0e549). One process at a time; skips existing outputs.
# cpu was shared with other jobs during these runs: time-H from them is checked against load before use.
set -uo pipefail
cd ~/mvi_r1/new || exit 1
source ~/miniconda3/bin/activate mvi
export OMP_NUM_THREADS=16
D=$HOME/mvi/data; DD=$HOME/mvi_r1/ddata; O=$HOME/mvi_r1/res/e1b; PQ=$O/pq
mkdir -p $O $PQ
log() { echo "$(date '+%F %T') $*"; }
del() {  # stem args...
  local stem=$1; shift
  [[ -s $O/$stem.json ]] && { log "skip $stem"; return; }
  log "start $stem"
  python bench/driver/lifecycle_del.py --nq 1000 --threads 16 --machine cpu --per_query $PQ --out $O/$stem.json "$@" \
    > $O/$stem.log 2>&1
  log "done $stem rc=$?"
}
lc() {  # dataset R seed
  local ds=$1 R=$2 S=$3 FE=all; (( R > 5 )) && FE=proto
  local stem=f2_${ds}_sequential_R${R}_s$S
  [[ -s $O/${stem}_closure.json ]] && { log "skip $stem"; return; }
  log "start $stem"
  python -m bench.driver.lifecycle --src $ds --n 1000000 --nq 1000 --data_root $DD --order random --schedule sequential \
    --R $R --operators insert,closure,hnsw_insert,hnsw_separate --seed_frac 0.05 --refine 0 --fresh_every $FE \
    --eval_entries both --repeats 3 --threads 16 --order_seed $S --seed_all $S --per_query $PQ --time_curve \
    --out $O/$stem --machine cpu > $O/$stem.log 2>&1
  log "done $stem rc=$?"
}
for S in 12 13; do
  del del_sift1m_R5_p20_uniform_s$S --src sift1m --n 1000000 --data_root $D --R 5 --del_frac 0.20 --pattern uniform \
    --operators insert,closure,hnsw_insert,hnsw_separate,lucene_rule --order_seed $S --seed_all $S
  del del_sift1m_R5_p20_clustered_s$S --src sift1m --n 1000000 --data_root $D --R 5 --del_frac 0.20 --pattern clustered \
    --operators insert,closure,hnsw_insert,hnsw_separate,lucene_rule --order_seed $S --seed_all $S
  del del_sift1m_R10_p20_uniform_s$S --src sift1m --n 1000000 --data_root $D --R 10 --del_frac 0.20 --pattern uniform \
    --operators insert,closure,hnsw_insert,hnsw_separate,lucene_rule --order_seed $S --seed_all $S
done
# DEEP1M only after the copy matches cluster's md5
F=$DD/deep1b/deep-image-96-angular.hdf5
for i in $(seq 1 60); do [[ -s $DD/deep1b/remote.md5 ]] && break; sleep 60; done
if [[ -s $DD/deep1b/remote.md5 && $(cut -d' ' -f1 $DD/deep1b/local.md5) == $(cut -d' ' -f1 $DD/deep1b/remote.md5) ]]; then
  log "deep1b md5 ok $(cut -d' ' -f1 $DD/deep1b/local.md5)"
  for S in 12 13; do for R in 5 10; do lc deep1m $R $S; done; done
else
  log "SKIP DEEP1M: copy not verified"
fi
for S in 12 13; do
  del del_bigann10m_R5_p20_uniform_s$S --src bigann10m --n 10000000 --dtype uint8 --data_root $D --R 5 --del_frac 0.20 \
    --pattern uniform --operators insert,closure,hnsw_insert,hnsw_separate,lucene_rule --order_seed $S --seed_all $S
done
log "e1b_cpu queue done"
