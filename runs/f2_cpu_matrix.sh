#!/bin/bash
# F2 centrepiece at SIFT1M on cpu: schedules x R x operators.
# Run from anywhere; it cd's to ~/mvi. One job at a time. Usage:
#   nohup bash runs/f2_cpu_matrix.sh > logs/f2_matrix.out 2>&1 &
#   bash runs/f2_cpu_matrix.sh --dry-run
# Env: THREADS (build threads, default 8), N (default 1000000), NQ (1000), REPEATS (3),
#      RS, SCHEDULES, OPERATORS, LEVELED_MIN_LEAVES (leveled skipped when R+1 <= this, default 10)
#      (override the matrix: space/comma separated).
# One lifecycle process per (schedule, R) runs all missing operators (fresh references and FlatGraph
# leaves are shared inside a process); one JSON per operator is written as
# results/A/cpu/f2_sift1m_<schedule>_R<R>_<operator>.json. Traces: results/A/traces/f2_sift1m_<schedule>_R<R>/<operator>/.
# Runs whose JSON exists are skipped (operator by operator).
set -uo pipefail
DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1
if [[ $DRY == 0 ]]; then
  cd ~/mvi || exit 1
  source ~/miniconda3/bin/activate mvi
fi
N=${N:-1000000}; NQ=${NQ:-1000}; REPEATS=${REPEATS:-3}; THREADS=${THREADS:-8}
RS=${RS:-"5 10 20 2 40"}                      # cheapest / most informative first
SCHEDULES=${SCHEDULES:-"sequential tiered leveled"}
OPERATORS=${OPERATORS:-"insert closure hnsw_insert hnsw_separate"}
OPERATORS=${OPERATORS//,/ }
export OMP_NUM_THREADS=$THREADS
OUTDIR=results/A/cpu; TRDIR=results/A/traces
[[ $DRY == 0 ]] && mkdir -p $OUTDIR $TRDIR logs
fail=0
for R in $RS; do
  if (( R <= 5 )); then FE=all; else FE=proto; fi
  for S in $SCHEDULES; do
    # leveled (ratio 10) is identical to sequential while R+1 <= 10 leaves: skip those duplicates
    if [[ $S == leveled ]] && (( R + 1 <= ${LEVELED_MIN_LEAVES:-10} )); then echo "# skip leveled R=$R (same as sequential)"; continue; fi
    todo=()
    for op in $OPERATORS; do
      [[ -s $OUTDIR/f2_sift1m_${S}_R${R}_${op}.json ]] || todo+=("$op")
    done
    if (( ${#todo[@]} == 0 )); then echo "# skip $S R=$R (all outputs exist)"; continue; fi
    ops=$(IFS=,; echo "${todo[*]}")
    stem=f2_sift1m_${S}_R${R}
    cmd=(python -m bench.driver.lifecycle --src sift1m --n $N --nq $NQ --data_root data
         --order random --schedule $S --R $R --operators $ops --seed_frac 0.05 --refine 0
         --fresh_every $FE --eval_entries both --repeats $REPEATS --threads $THREADS
         --trace $TRDIR/$stem --out $OUTDIR/$stem --machine cpu)
    if [[ $DRY == 1 ]]; then echo "${cmd[*]} > logs/$stem.log 2>&1"; continue; fi
    echo "$(date '+%F %T') start $stem ops=$ops"
    "${cmd[@]}" > logs/$stem.log 2>&1
    rc=$?; echo "exit $rc" >> logs/$stem.log
    echo "$(date '+%F %T') done  $stem rc=$rc"
    (( rc != 0 )) && fail=1
  done
done
exit $fail
