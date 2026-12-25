#!/bin/bash
# Reruns of two SIFT1M R=5 runs (seeds 11, 12) whose merge CPU overlapped a short smoke run. Same command as rnsm_cpu.sh,
# outputs to res/rnsm_rerun/ (the originals stay in res/rnsm/ for comparison). Optionally waits for a PID to exit.
set -uo pipefail
WAIT=${1:-}
[[ -n $WAIT ]] && while kill -0 $WAIT 2>/dev/null; do sleep 600; done
cd ~/mvi_rnsm/artifact || exit 1
source ~/miniconda3/bin/activate mvi
export OMP_NUM_THREADS=8 MVI_EXT_BUILD=$HOME/mvi_rnsm/build
D=$HOME/mvi/data; O=$HOME/mvi_rnsm/res/rnsm_rerun; PQ=$O/pq; RD=$HOME/mvi_rnsm/runs; W=$MVI_EXT_BUILD/rnsm/rnsm_merge
mkdir -p $O $PQ
log() { echo "$(date "+%F %T") $*"; }
for S in 11 12; do
  seeds=""; sx=""
  (( S != 11 )) && { seeds="--order_seed $S --seed_all $S"; sx="_s$S"; }
  stem=f2ext_sift1m_sequential_R5${sx}
  log "start $stem load=$(cut -d" " -f1-3 /proc/loadavg)"
  python bench/driver/lifecycle_ext.py --src sift1m --n 1000000 --nq 1000 --R 5 --operators rnsm,rnsm_ngm --threads 8 \
    --data_root $D $seeds --rnsm_merge $W --per_query $PQ --time_curve \
    --run_dir $RD/sift1m_R5_s$S --out $O/$stem --machine cpu > $O/$stem.log 2>&1
  log "done $stem rc=$?"
done
log "stage5 done"
