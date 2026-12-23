#!/bin/bash
# E1 on gpu (CPU side): GIST1M operator matrix seeds 12/13 and the JoinPath beam sweep seeds 12/13.
# Code: ~/mvi_r1 (drivers validated 2026-11-14 on cpu; .so from ~/mvi_sweep). One process at a time; skips existing outputs.
set -uo pipefail
cd ~/mvi_r1 || exit 1
source ~/miniconda3/bin/activate mvi
export OMP_NUM_THREADS=16
D=$HOME/mvi_sweep/data; O=$HOME/mvi_r1/res/e1; PQ=$O/pq
mkdir -p $O $PQ
log() { echo "$(date '+%F %T') $*"; }
lc() {
  local ds=$1 R=$2 S=$3 FE=all; (( R > 5 )) && FE=proto
  local stem=f2_${ds}_sequential_R${R}_s$S
  [[ -s $O/${stem}_closure.json ]] && { log "skip $stem"; return; }
  log "start $stem"
  python -m bench.driver.lifecycle --src $ds --n 1000000 --nq 1000 --data_root $D --order random --schedule sequential \
    --R $R --operators insert,closure,hnsw_insert,hnsw_separate --seed_frac 0.05 --refine 0 --fresh_every $FE \
    --eval_entries both --repeats 3 --threads 16 --order_seed $S --seed_all $S --per_query $PQ --time_curve \
    --out $O/$stem --machine gpu > $O/$stem.log 2>&1
  log "done $stem rc=$?"
}
beam() {  # R beam seed
  local R=$1 b=$2 S=$3 t=sift1m_R${1}_b${2}_s${3}
  [[ -s $O/beam_$t.json ]] && { log "skip beam $t"; return; }
  log "start beam $t"
  python bench/driver/lifecycle_del.py --nq 1000 --threads 16 --machine gpu --del_frac 0 --operators lucene_rule \
    --tag_suffix _$t --out $O/beam_$t.json --src sift1m --n 1000000 --R $R --lucene_join_ef $b --data_root $D \
    --order_seed $S --seed_all $S --per_query $PQ --time_curve > $O/beam_$t.log 2>&1
  log "done beam $t rc=$?"
}
for S in 12 13; do for R in 5 10; do for b in 16 24 32 48 96; do beam $R $b $S; done; done; done
for S in 12 13; do for R in 5 10; do lc gist1m $R $S; done; done
log "e1_gpu queue done"
