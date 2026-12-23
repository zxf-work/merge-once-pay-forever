#!/usr/bin/env bash
# Deletes/updates runs on cpu (one process at a time; skips finished outputs).
# Usage: nohup runs/del_cpu.sh sift1m 1000000 > results/A/cpu/del/campaign_sift1m.log 2>&1 &
set -u
SRC=${1:-sift1m}; N=${2:-1000000}; TH=${TH:-16}
cd "$(dirname "$0")/../.."
source ~/miniconda3/bin/activate mvi
OUT=results/A/cpu/del; mkdir -p $OUT
run() {   # tag, args...
  local tag=$1; shift
  local f=$OUT/del_${SRC}_${tag}.json
  if [ -f "$f" ] && grep -q '"finished"' "$f"; then echo "skip $tag"; return; fi
  echo "=== $(date '+%F %T') $tag"
  python bench/driver/lifecycle_del.py --src $SRC --n $N --nq 1000 --threads $TH --machine cpu --out "$f" "$@" \
    > $OUT/del_${SRC}_${tag}.log 2>&1
  rc=$?   # capture first: a $(date) in the echo would reset $?
  echo "=== $(date '+%F %T') $tag exit=$rc $(tail -1 $OUT/del_${SRC}_${tag}.log)"
}
ALL=insert,closure,hnsw_insert,hnsw_separate,lucene_rule
run R5_p0_control --R 5 --del_frac 0 --operators insert,closure,hnsw_insert,lucene_rule
for p in 10 20 30; do for pat in uniform clustered; do
  run R5_p${p}_${pat} --R 5 --del_frac 0.$p --pattern $pat --operators $ALL
done; done
for up in same perturbed; do for pat in uniform clustered; do
  run R5_p20_${pat}_upd_${up} --R 5 --del_frac 0.2 --pattern $pat --update $up --operators $ALL
done; done
for pat in uniform clustered; do
  run R5_p20_${pat}_drop --R 5 --del_frac 0.2 --pattern $pat --consolidate drop --operators insert,closure
done
for p in 10 20 30; do for pat in uniform clustered; do
  run R10_p${p}_${pat} --R 10 --del_frac 0.$p --pattern $pat --operators $ALL
done; done
echo "=== $(date '+%F %T') campaign done"
