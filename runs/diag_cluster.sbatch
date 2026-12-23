#!/bin/bash
#SBATCH --job-name=diag1m
#SBATCH --partition=compute
#SBATCH --exclusive
#SBATCH -N1
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH -t 8:00:00
#SBATCH --output=${SHARED_ROOT}/logs/diag_%j.out
# Diagnosis family D validation at SIFT1M (bench/README.md "Diagnosis family D"). One exclusive EPYC 7513
# node, code from CODE_DIR (default ~/mvi4, built on the login node in two variants: bench/python = timers compiled out,
# bench/python_phases = -DMB_PHASES=ON; bench/tools/perfwrap; ext_build/{hm_merge,fgim_chain}).
# Steps (STEPS env, default all): parity  = test_parity with both builds (seed-0 hash printed)
#   instr   = lifecycle sequential R=5, closure + insert, 64 threads, --phases --perf --provenance --save_graph
#   control = the same with the timers-off build and no diagnosis flags (overhead = merge wall instr / control)
#   diag    = bench.driver.diag on the round-5 closure graph (counters, anatomy, interventions a,c,d) and the insert graph
#   ext     = lifecycle_ext 50K R=2 hm_merge,hm_es,fgim_mgraph under perfwrap (wrapper phases + child counters)
# Graphs live in node-local /tmp (removed at exit); JSON + logs go to ${SHARED_ROOT}/results/A/cluster/diag/.
set -uo pipefail
source ~/miniconda3/bin/activate mvi
CODE=${CODE_DIR:-$HOME/mvi4}; cd "$CODE" || exit 1
STEPS=${STEPS:-parity,instr,control,diag,ext}
RES=${SHARED_ROOT}/results/A/cluster/diag; mkdir -p "$RES/logs"
J=${SLURM_JOB_ID:-$$}
W=/tmp/mvi_diag_$J; mkdir -p "$W"
trap 'rm -rf "$W"' EXIT
export OMP_NUM_THREADS=64 MB_MACHINE=cluster
N=${N:-1000000}; NQ=${NQ:-1000}; T=${THREADS:-64}
log() { echo "[$(date '+%F %T')] $*"; }
log "job $J on $(hostname); steps=$STEPS; perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid)"
lscpu > "$RES/logs/lscpu_$J.txt"; grep -m1 'Model name' "$RES/logs/lscpu_$J.txt"
has() { [[ ",$STEPS," == *",$1,"* ]]; }
LC="python -m bench.driver.lifecycle --src sift1m --n $N --nq $NQ --data_root $CODE/data --schedule sequential --R 5
    --operators closure,insert --threads $T --fresh_every 2,5 --eval_entries medoid --machine cluster"

if has parity; then
  for v in python python_phases; do
    log "parity $v"; MB_PYDIR=bench/$v OMP_NUM_THREADS=8 python bench/tests/test_parity.py --data_root $CODE/data 2>&1 | tail -3
  done
fi
if has instr; then
  log "instrumented lifecycle"
  MB_PYDIR=bench/python_phases $LC --phases --perf --provenance --save_graph "$W/g" \
    --out "$RES/diag_sift1m_seqR5_instr" > "$RES/logs/instr_$J.log" 2>&1; log "instr rc=$?"; tail -2 "$RES/logs/instr_$J.log"
fi
if has control; then
  log "control lifecycle (timers compiled out, no counters)"
  MB_PYDIR=bench/python $LC --out "$RES/diag_sift1m_seqR5_control" > "$RES/logs/control_$J.log" 2>&1; log "control rc=$?"
  tail -2 "$RES/logs/control_$J.log"
fi
if has diag; then
  for op in closure insert; do
    iv=a,c,d; [[ $op == insert ]] && iv=""
    log "diag $op (interventions: ${iv:-none})"
    MB_PYDIR=bench/python_phases python -m bench.driver.diag --src sift1m --n $N --nq $NQ --data_root $CODE/data \
      --graph "$W/g/${op}_r5.npz" --fresh "$W/g/fresh_flat_r5.npz" --interventions "$iv" --threads $T --machine cluster \
      --out "$RES/diag_sift1m_seqR5_${op}_r5.json" > "$RES/logs/diag_${op}_$J.log" 2>&1; log "diag $op rc=$?"
    tail -3 "$RES/logs/diag_${op}_$J.log"
  done
fi
if has ext; then
  log "external wrappers under perfwrap (50K, R=2)"
  MB_ROOT=$CODE MB_PYDIR=bench/python_phases python bench/driver/lifecycle_ext.py --src sift1m --n 50000 --R 2 --nq 200 \
    --threads 16 --data_root $CODE/data --operators hm_merge,hm_es,fgim_mgraph --hm_merge $CODE/ext_build/hm_merge \
    --fgim_chain $CODE/ext_build/fgim_chain --perfwrap $CODE/bench/tools/perfwrap --run_dir "$W/ext" \
    --log_dir "$RES/logs/ext_$J" --out "$RES/diag_ext_sift50k_R2" --machine cluster > "$RES/logs/ext_$J.log" 2>&1
  log "ext rc=$?"
fi
du -sh "$RES"
log done
