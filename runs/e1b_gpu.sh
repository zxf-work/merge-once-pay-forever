#!/bin/bash
# E1b on gpu (CPU side): seeds 12/13 for
#   1. GIST1M JoinPath beam sweep, M16 ef_c 200, beams 24/32/48/64/96, R=5 (seed 11: results/A/gpu/sweep/gist1m_M16_e200_lucene_b*.json)
#   2. BigANN-10M build-parameter grid, R=5, insert/closure/hnsw_insert/lucene_rule (seed 11: results/A/gpu/sweep/bigann10m_M*_e*_del.json)
#   3. GIST1M deletes, R=5, 20% uniform and 20% clustered (seed 11: results/A/gpu/del/del_gist1m_R5_p20_*.json)
# Same arguments as seed 11 plus --order_seed/--seed_all S and per-query output. 16 threads (gpu is shared).
# Code ~/mvi_r1. One process at a time; skips outputs that exist. nohup bash e1b_gpu.sh > ~/mvi_r1/res/e1b_gpu.out 2>&1 &
set -uo pipefail
cd ~/mvi_r1 || exit 1
source ~/miniconda3/bin/activate mvi
export OMP_NUM_THREADS=16
D=$HOME/mvi_sweep/data; O=$HOME/mvi_r1/res/e1b; PQ=$O/pq
mkdir -p $O $PQ
log() { echo "$(date '+%F %T') $*"; }
run() {  # stem args...
  local stem=$1; shift
  [[ -s $O/$stem.json ]] && { log "skip $stem"; return; }
  log "start $stem"
  python bench/driver/lifecycle_del.py --nq 1000 --threads 16 --machine gpu --data_root $D --per_query $PQ \
    --out $O/$stem.json "$@" > $O/$stem.log 2>&1
  log "done $stem rc=$?"
}
for S in 12 13; do
  for b in 24 32 48 64 96; do
    run gist1m_M16_e200_lucene_b${b}_s$S --R 5 --del_frac 0 --src gist1m --n 1000000 --dtype float32 --deg 32 --ef_c 200 \
      --hnsw_M 16 --hnsw_efc 200 --operators lucene_rule --lucene_join_ef $b --tag_suffix _b${b}_s$S --order_seed $S --seed_all $S
  done
done
for S in 12 13; do
  for p in "16 100" "16 200" "32 100"; do set -- $p
    run bigann10m_M$1_e$2_del_s$S --R 5 --del_frac 0 --src bigann10m --n 10000000 --dtype uint8 --deg 32 --ef_c $2 \
      --hnsw_M $1 --hnsw_efc $2 --operators insert,closure,hnsw_insert,lucene_rule --reach --match_deg --order_seed $S --seed_all $S
  done
done
for S in 12 13; do
  for pat in uniform clustered; do
    run del_gist1m_R5_p20_${pat}_s$S --src gist1m --n 1000000 --dtype float32 --R 5 --del_frac 0.20 --pattern $pat \
      --operators insert,closure,hnsw_insert,hnsw_separate,lucene_rule --order_seed $S --seed_all $S
  done
done
log "e1b_gpu queue done"
