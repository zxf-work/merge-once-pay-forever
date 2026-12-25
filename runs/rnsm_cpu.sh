#!/bin/bash
# RNSM (rnsm) and its CM baseline (rnsm_ngm) as repeated-merge operators at 1M on the CPU workstation: one run at a time.
# Code: ~/mvi_rnsm/artifact (artifact copy + rnsm patch; md5s in ~/mvi_rnsm/PINNED.md5), binary ~/mvi_rnsm/build/rnsm/rnsm_merge
# (hnsw-merge @ 854e68e). Same flags as the HM 1M runs: M=16, ef_c=100, --threads 8, --nq 1000, --per_query, --time_curve,
# fresh reference every round (auto at n <= 2M); seed 11 = default seeds, seeds 12/13 = --order_seed S --seed_all S.
# RNSM parameters: driver defaults (G = 40 sift / 200 gist, L = 10, S = 3, ET 0, ratio 1.0, direction acc_first).
# Main: {sift1m, gist1m} x R {5, 10} x seeds {11, 12, 13}, both operators in one process (shared references).
# Extras (sift1m R5 s11, same run dir so leaves and references are reused): L = 5 and L = 30 (rnsm), direction
# leaf_first (both operators); all with the flat-protocol fields (H_r_flat). The builder controls and the
# authors'-settings runs are in rnsm_cpu_extra.sh, which starts when this queue has finished.
# Outputs: ~/mvi_rnsm/res/rnsm/. Skips any output whose JSON exists. Usage: nohup bash ~/mvi_rnsm/rnsm_cpu.sh > ~/mvi_rnsm/res/rnsm_cpu.out 2>&1 &
set -uo pipefail
cd ~/mvi_rnsm/artifact || exit 1
source ~/miniconda3/bin/activate mvi
export OMP_NUM_THREADS=8 MVI_EXT_BUILD=$HOME/mvi_rnsm/build
D=$HOME/mvi/data; O=$HOME/mvi_rnsm/res/rnsm; PQ=$O/pq; RD=$HOME/mvi_rnsm/runs; W=$MVI_EXT_BUILD/rnsm/rnsm_merge
mkdir -p $O $PQ $RD
log() { echo "$(date '+%F %T') $*"; }
run() {  # dataset R seed stem_suffix operators [extra driver args]
  local ds=$1 R=$2 S=$3 suf=$4 ops=$5; shift 5
  local seeds="" sx=""
  (( S != 11 )) && { seeds="--order_seed $S --seed_all $S"; sx="_s$S"; }
  local stem=f2ext_${ds}_sequential_R${R}${sx}${suf} done=1
  for op in ${ops//,/ }; do [[ -s $O/${stem}_$op.json ]] || done=0; done
  (( done )) && { log "skip $stem ($ops)"; return; }
  log "start $stem ($ops) load=$(cut -d' ' -f1-3 /proc/loadavg)"
  python bench/driver/lifecycle_ext.py --src $ds --n 1000000 --nq 1000 --R $R --operators $ops --threads 8 \
    --data_root $D $seeds --rnsm_merge $W --per_query $PQ --time_curve \
    --run_dir $RD/${ds}_R${R}_s$S --out $O/$stem --machine cpu "$@" > $O/$stem.log 2>&1
  log "done $stem rc=$?"
}
for ds in sift1m gist1m; do
  for R in 5 10; do for S in 11 12 13; do
    run $ds $R $S "" rnsm,rnsm_ngm
  done; done
  if [[ $ds == sift1m ]]; then
    run sift1m 5 11 _L5 rnsm --rnsm_local_ef 5
    run sift1m 5 11 _L30 rnsm --rnsm_local_ef 30
    run sift1m 5 11 _leaffirst rnsm,rnsm_ngm --rnsm_direction leaf_first
  fi
done
log "rnsm_cpu queue done"
