#!/bin/bash
# Density-matched reference sweeps for repro/refcheck/matched_ref.py (one job at a time on the CPU workstation):
# full live set (R=5 sequential, merge 5), hnswlib M16, a range of ef_construction values; dataset order for GIST1M and
# SIFT1M, shuffled order (the order family of the JoinPath references) for both. Then repro/refcheck/matched_ref_all.sh.
set -uo pipefail
log() { echo "$(date "+%F %T") $*"; }
cd ~/mvi_rnsm/artifact || exit 1
source ~/miniconda3/bin/activate mvi
export OMP_NUM_THREADS=8
RC=$HOME/mvi_rnsm/refcheck
sweep() {  # dataset order efc-list out-stem
  log "start $1 $2 efc $3 load=$(cut -d" " -f1-3 /proc/loadavg)"
  python repro/refcheck/refcheck_build.py hnsw --src $1 --R 5 --rounds 5 --orders $2 --reps 1 --efc $3 \
    --threads 8 --data_root $HOME/mvi/data --out $RC/$4.json > $RC/$4.log 2>&1
  log "done $4 rc=$?"
}
sweep gist1m sorted 100,200,400,800,1600 gist1m_efc_sweep
sweep sift1m sorted 24,32,48,800 sift1m_efc_sweep
sweep gist1m shuffled 24,32,48,64,100,200 gist1m_efc_sweep_shuffled
sweep sift1m shuffled 16,24,32,48,200 sift1m_efc_sweep_shuffled
