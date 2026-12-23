#!/bin/bash
# HM with the PUBLISHED adaptive lambda (HM paper Sec. 7, pp. 31:15-16) at 1M on cpu: 12 runs, one at a time.
# Code: this package (bench/driver/lifecycle_ext.py --hm_lambda_schedule published; regression vs fixed/size runs: identical).
# Same flags as the E1 (seeds 12/13: --order_seed S --seed_all S) and E3 (seed 11: default seeds) HM runs:
# M=16, ef_c=100, --threads 8, --nq 1000, --per_query, --time_curve.
# Outputs: ~/mvi_dl/res/dl/. Skips any output whose JSON exists. Usage: nohup bash dl_cpu.sh > ~/mvi_dl/res/dl_cpu.out 2>&1 &
set -uo pipefail
cd ~/mvi_dl/code || exit 1
source ~/miniconda3/bin/activate mvi
export OMP_NUM_THREADS=8
D=$HOME/mvi/data; O=$HOME/mvi_dl/res/dl; PQ=$O/pq; RD=$HOME/mvi_dl/runs
mkdir -p $O $PQ $RD
log() { echo "$(date '+%F %T') $*"; }
dl() {  # dataset R seed
  local ds=$1 R=$2 S=$3 seeds=""
  (( S != 11 )) && seeds="--order_seed $S --seed_all $S"   # seed 11 = default seeds, as in the E3 size/l8/l20 runs
  local stem=dl_${ds}_sequential_R${R}_s$S
  [[ -s $O/${stem}_hm_merge.json ]] && { log "skip $stem"; return; }
  log "start $stem"
  python bench/driver/lifecycle_ext.py --src $ds --n 1000000 --nq 1000 --R $R --operators hm_merge --threads 8 \
    --data_root $D $seeds --hm_lambda_schedule published --per_query $PQ --time_curve \
    --run_dir $RD/dl_${ds}_R${R}_s$S --out $O/$stem --machine cpu > $O/$stem.log 2>&1
  local rc=$?
  log "done $stem rc=$rc"
}
for ds in sift1m gist1m; do for R in 5 10; do for S in 11 12 13; do dl $ds $R $S; done; done; done
log "dl_cpu queue done"
