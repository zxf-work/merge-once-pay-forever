#!/usr/bin/env bash
# Build-parameter sweep, lifecycle_ext.py part (hm_merge = HNSW-Merger, hm_es = the authors' Lucene-style
# port, serial by design). Usage: bash runs/sweep_ext.sh <machine> <threads> <data_root> <out_dir> <run_root> <ds>:<M>:<efc>...
# Fresh hnswlib references at every round (--fresh_every all). Run dirs are removed after a finished cell (refs JSON kept).
# Seeds (unset = today's runs and names): SEED=S -> --order_seed S and file names <ds>_M<M>_e<E>_s<S>_ext*;
# SEED_ALL=1 also passes --seed_all S; EXTRA="..." is appended verbatim (e.g. "--per_query DIR --time_curve").
M_=$1; T=$2; DR=$3; O=$4; RR=$5; shift 5
SARGS=(); STAG=""
if [ -n "${SEED:-}" ]; then SARGS=(--order_seed $SEED); STAG=_s$SEED; [ "${SEED_ALL:-0}" = 1 ] && SARGS+=(--seed_all $SEED); fi
mkdir -p "$O" "$RR"; L=$O/sweep.log
n_of() { case $1 in sift1m|gist1m) echo 1000000;; bigann10m) echo 10000000;; esac; }
for j in "$@"; do IFS=: read -r ds M E <<< "$j"; t=${ds}_M${M}_e${E}${STAG}_ext
  if [ -s ${O}/${t}_hm_es.json ] && grep -q '"finished"' ${O}/${t}_hm_es.json && grep -q '"finished"' ${O}/${t}_hm_merge.json; then
    echo "=== $(date "+%F %T") $t skip (finished)" >> $L; continue; fi
  echo "=== $(date "+%F %T") $t" >> $L
  python bench/driver/lifecycle_ext.py --src $ds --n $(n_of $ds) --nq 1000 --R 5 --operators hm_merge,hm_es \
    --hnsw_M $M --hnsw_efc $E --threads $T --merge_threads $T --ref_threads $T --fresh_every all \
    --data_root $DR --run_dir $RR/$t --out $O/$t --machine $M_ "${SARGS[@]}" ${EXTRA:-} > $O/$t.log 2>&1
  rc=$?; echo "=== $(date "+%F %T") $t exit=$rc" >> $L
  if [ $rc -eq 0 ]; then mkdir -p $O/${t}_refs; cp $RR/$t/refs_*.json $O/${t}_refs/ 2>/dev/null; rm -rf $RR/$t; fi
done
echo "=== $(date "+%F %T") sweep_ext batch done" >> $L
