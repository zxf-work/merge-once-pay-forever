#!/bin/bash
# E4 at 1M: unmerged search with a shared top-K bound vs independent per-segment search, same leaf graphs.
# Code ~/mvi_e4/new (regression vs pre-change build: 0 differences for every existing operator, SIFT 100K R=5).
# Waits for the e1b_cpu queue to finish (one heavy job per machine). Seeds 11/12/13; plain bound and Lucene-style g=0.9.
set -uo pipefail
while pgrep -f "bash e1b_cpu.sh" > /dev/null; do sleep 300; done
cd ~/mvi_e4/new || exit 1
source ~/miniconda3/bin/activate mvi
export OMP_NUM_THREADS=8
D=$HOME/mvi/data; O=$HOME/mvi_e4/res1m; mkdir -p $O/pq
log() { echo "$(date '+%F %T') $*"; }
lc() {  # src R seed tag extra...
  local src=$1 R=$2 S=$3 tag=$4; shift 4; local FE=all; (( R > 5 )) && FE=proto
  local stem=${tag}_${src}_R${R}_s$S
  [[ -s $O/$stem.done ]] && { log "skip $stem"; return; }
  log "start $stem"
  python -m bench.driver.lifecycle --src $src --n 1000000 --nq 1000 --data_root $D --order random --schedule sequential \
    --R $R --operators hnsw_separate,hnsw_separate_shared --fresh_every $FE --eval_entries own --repeats 3 --threads 8 \
    --order_seed $S --seed_all $S --per_query $O/pq --time_curve --out $O/$stem --machine cpu "$@" > $O/$stem.log 2>&1
  local rc=$?; log "done $stem rc=$rc"; [[ $rc == 0 ]] && touch $O/$stem.done
}
for S in 11 12 13; do
  lc sift1m 5 $S e4g --shared_greediness 0.9
  lc sift1m 5 $S e4
done
for S in 11 12 13; do lc gist1m 5 $S e4g --shared_greediness 0.9; done
lc sift1m 10 11 e4g --shared_greediness 0.9
python -m bench.driver.lifecycle_del --src sift1m --n 1000000 --nq 1000 --data_root $D --R 5 --del_frac 0.2 --pattern uniform \
  --operators hnsw_separate,hnsw_separate_shared,hnsw_insert --tomb_policy rebuild --shared_greediness 0.9 --threads 8 \
  --order_seed 11 --seed_all 11 --per_query $O/pq --out $O/del_sift1m_R5_p20_tomb20_g09.json --machine cpu > $O/e4_del.log 2>&1
log "e4 queue done rc=$?"
