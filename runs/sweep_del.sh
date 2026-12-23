#!/usr/bin/env bash
# Build-parameter sweep, lifecycle_del.py part (closure, insert, hnsw_insert, lucene_rule).
# Usage (from the checkout root): bash runs/sweep_del.sh <machine> <threads> <data_root> <out_dir> <job>...
#   job = cell:<ds>:<M>:<efc>        all four operators, flat deg 2M / L efc, hnswlib M / efc, --reach --match_deg
#       | beam:<ds>:<M>:<efc>:<b>    lucene_rule only, --lucene_join_ef b
# Skips outputs that already carry "finished". Sequential R=5, p=0, seed 7, sf 0.05.
# Seeds (unset = today's runs and names): SEED=S -> --order_seed S and names <ds>_M<M>_e<E>_s<S>_<kind>;
# SEED_ALL=1 also passes --seed_all S; EXTRA="..." is appended verbatim (e.g. "--per_query DIR --time_curve").
M_=$1; T=$2; DR=$3; O=$4; shift 4
SARGS=(); STAG=""
if [ -n "${SEED:-}" ]; then SARGS=(--order_seed $SEED); STAG=_s$SEED; [ "${SEED_ALL:-0}" = 1 ] && SARGS+=(--seed_all $SEED); fi
mkdir -p "$O"; L=$O/sweep.log
n_of() { case $1 in sift1m|gist1m) echo 1000000;; bigann10m) echo 10000000;; *) echo "unknown ds $1" >&2; exit 2;; esac; }
dt_of() { case $1 in bigann10m) echo uint8;; *) echo float32;; esac; }
run() { t=$1; shift
  if [ -s $O/$t.json ] && grep -q '"finished"' $O/$t.json; then echo "=== $(date "+%F %T") $t skip (finished)" >> $L; return; fi
  echo "=== $(date "+%F %T") $t" >> $L
  python bench/driver/lifecycle_del.py --nq 1000 --R 5 --del_frac 0 --threads $T --machine $M_ --data_root $DR --out $O/$t.json "$@" "${SARGS[@]}" ${EXTRA:-} > $O/$t.log 2>&1
  rc=$?; echo "=== $(date "+%F %T") $t exit=$rc" >> $L; }
for j in "$@"; do IFS=: read -r kind ds M E B <<< "$j"; N=$(n_of $ds); DT=$(dt_of $ds)
  P=(--src $ds --n $N --dtype $DT --deg $((2*M)) --ef_c $E --hnsw_M $M --hnsw_efc $E)
  case $kind in
    cell) run ${ds}_M${M}_e${E}${STAG}_del "${P[@]}" --operators insert,closure,hnsw_insert,lucene_rule --reach --match_deg ;;
    beam) run ${ds}_M${M}_e${E}${STAG}_lucene_b${B} "${P[@]}" --operators lucene_rule --lucene_join_ef $B --tag_suffix _b$B ;;
  esac
done
echo "=== $(date "+%F %T") sweep_del batch done ($*)" >> $L
