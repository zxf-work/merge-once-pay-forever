#!/usr/bin/env bash
# Delete/update runs (C6 items) for any dataset, one process at a time; skips finished outputs.
# Usage (from the checkout root):
#   nohup bash runs/c6_queue.sh <src> <n> <dtype> <threads> <machine> <data_root> <out_dir> <item>... > LOG 2>&1 &
# item = R<r>_p<pp>_<uniform|clustered>[_upd_<same|perturbed>|_drop]   e.g. R5_p20_uniform R5_p20_clustered_upd_perturbed
# Operators: all five, except _drop items (insert, closure), as in del_cpu.sh. Defaults of lifecycle_del.py otherwise
# (deg 32, ef_c 100, hnsw M16 / ef_c 100, seed_frac 0.05, nq 1000).
set -u
SRC=$1 N=$2 DT=$3 TH=$4 MACH=$5 DR=$6 OUT=$7; shift 7
cd "$(dirname "$0")/../.."
source ~/miniconda3/bin/activate mvi
mkdir -p "$OUT"
ALL=insert,closure,hnsw_insert,hnsw_separate,lucene_rule
for item in "$@"; do
  f=$OUT/del_${SRC}_${item}.json
  if [ -f "$f" ] && grep -q '"finished"' "$f"; then echo "skip $item"; continue; fi
  [[ $item =~ ^R([0-9]+)_p([0-9]+)_(uniform|clustered)(_upd_(same|perturbed)|_drop)?$ ]] || { echo "bad item $item"; continue; }
  R=${BASH_REMATCH[1]} P=${BASH_REMATCH[2]} PAT=${BASH_REMATCH[3]} UPD=${BASH_REMATCH[5]} SFX=${BASH_REMATCH[4]}
  args=(--R "$R" --del_frac "0.$P" --pattern "$PAT" --operators "$ALL")
  [[ -n $UPD ]] && args+=(--update "$UPD")
  [[ $SFX == _drop ]] && args=(--R "$R" --del_frac "0.$P" --pattern "$PAT" --consolidate drop --operators insert,closure)
  echo "=== $(date '+%F %T') $item"
  python bench/driver/lifecycle_del.py --src "$SRC" --n "$N" --dtype "$DT" --nq 1000 --threads "$TH" --machine "$MACH" \
    --data_root "$DR" --out "$f" "${args[@]}" > "${f%.json}.log" 2>&1
  rc=$?   # capture first: a $(date) in the echo would reset $?
  echo "=== $(date '+%F %T') $item exit=$rc $(tail -1 "${f%.json}.log")"
done
echo "=== $(date '+%F %T') queue done"
