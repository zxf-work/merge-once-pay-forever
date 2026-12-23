#!/bin/bash
# E1 (seed repeats, per-query output, time curves) + E3 (HM lambda) on cpu.
# Code: ~/mvi_r1/new (validated 2026-11-14). Outputs: ~/mvi_r1/res/e1 and ~/mvi_r1/res/e3. One process at a time.
# Skips any output whose JSON exists. Usage: nohup bash e1_cpu.sh > ~/mvi_r1/res/e1_cpu.out 2>&1 &
set -uo pipefail
cd ~/mvi_r1/new || exit 1
source ~/miniconda3/bin/activate mvi
export OMP_NUM_THREADS=8
D=$HOME/mvi/data; O=$HOME/mvi_r1/res/e1; E3=$HOME/mvi_r1/res/e3; PQ=$O/pq; RD=$HOME/mvi_r1/runs
mkdir -p $O $E3 $PQ $RD
log() { echo "$(date '+%F %T') $*"; }
lc() {  # dataset R seed
  local ds=$1 R=$2 S=$3 FE=all; (( R > 5 )) && FE=proto
  local stem=f2_${ds}_sequential_R${R}_s$S
  [[ -s $O/${stem}_closure.json ]] && { log "skip $stem"; return; }
  log "start $stem"
  python -m bench.driver.lifecycle --src $ds --n 1000000 --nq 1000 --data_root $D --order random --schedule sequential \
    --R $R --operators insert,closure,hnsw_insert,hnsw_separate --seed_frac 0.05 --refine 0 --fresh_every $FE \
    --eval_entries both --repeats 3 --threads 8 --order_seed $S --seed_all $S --per_query $PQ --time_curve \
    --out $O/$stem --machine cpu > $O/$stem.log 2>&1
  log "done $stem rc=$?"
}
ext() {  # dataset R seed [extra args...] -- HM and HM-port
  local ds=$1 R=$2 S=$3; shift 3
  local stem=f2ext_${ds}_sequential_R${R}_s$S
  [[ -s $O/${stem}_hm_es.json ]] && { log "skip $stem"; return; }
  log "start $stem"
  python bench/driver/lifecycle_ext.py --src $ds --n 1000000 --nq 1000 --R $R --operators hm_merge,hm_es --threads 8 \
    --data_root $D --order_seed $S --seed_all $S --per_query $PQ --time_curve \
    --run_dir $RD/ext_${ds}_R${R}_s$S --out $O/$stem --machine cpu > $O/$stem.log 2>&1
  log "done $stem rc=$?"
}
e3() {  # dataset R variant(l8|l20|size) -- seed 11, HM only
  local ds=$1 R=$2 v=$3 args
  case $v in l8) args="--hm_lambda 8";; l20) args="--hm_lambda 20";; size) args="--hm_lambda_schedule size";; esac
  local stem=e3_${ds}_sequential_R${R}_$v
  [[ -s $E3/${stem}_hm_merge.json ]] && { log "skip $stem"; return; }
  log "start $stem"
  python bench/driver/lifecycle_ext.py --src $ds --n 1000000 --nq 1000 --R $R --operators hm_merge --threads 8 \
    --data_root $D $args --per_query $E3/pq --time_curve \
    --run_dir $RD/e3_${ds}_R$R --out $E3/$stem --machine cpu > $E3/$stem.log 2>&1
  log "done $stem rc=$?"
}
mkdir -p $E3/pq
for S in 12 13; do for R in 5 10; do lc sift1m $R $S; ext sift1m $R $S; done; done
for R in 5 10; do for v in size l8 l20; do e3 sift1m $R $v; done; done
for S in 12 13; do for R in 5 10; do ext gist1m $R $S; done; done
for R in 5 10; do for v in size l8 l20; do e3 gist1m $R $v; done; done
# DEEP1M: ~/mvi/data/deep1b/deep-image-96-angular.hdf5 on cpu is truncated (713,916,263 of 3,848,008,288 bytes);
# the DEEP1M seeds run in e1b_cpu.sh on a complete copy, not here.
log "e1_cpu queue done"
