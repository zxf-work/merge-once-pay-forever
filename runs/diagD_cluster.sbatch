#!/bin/bash
#SBATCH --job-name=diagD
#SBATCH --partition=compute
#SBATCH --exclusive
#SBATCH -N1
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH -t 40:00:00
#SBATCH --output=${SHARED_ROOT}/logs/diagD_%j.out
# Diagnosis family D, full set of runs (bench/README.md "Diagnosis family D"; driver bench/driver/diag2.py).
# One exclusive EPYC 7513 node; code in CODE_DIR (default ~/mvi4: bench/python = timers compiled out, bench/python_phases =
# -DMB_PHASES=ON, ext_build/{hm_merge,fgim_chain}; ~/mvi_ext/build/hm/{builds,hm_export}).
# Env: DS (sift1m | gist1m | bigann10m), STEPS (comma list; default per DS below), TARGET (sift 0.95, gist 0.9).
#   instr     lifecycle sequential R=5 closure+insert, 64 thr, --phases --perf --provenance, graphs of every round saved,
#             fresh flat references at rounds 1,3,5 (10M: closure only, rounds 4,5 saved, fresh at 5)
#   provonly  the same with the timers-off build and --provenance only (overhead of provenance alone)
#   control   the same with the timers-off build and no diagnosis flags (overhead = merge wall instr / control)
#   flat_closure, flat_insert   diag2 flat (composition, edge quality, survival every round; anatomy, paths and
#             interventions a, a=, topup, b:all, c, d at rounds 1,3,5; counters + counters-off control at round 5)
#   ext_run   lifecycle_ext hm_merge,hm_es R=5 with --keep_exports (H per round, their phase timers at 64 thr)
#   ext_hm_merge, ext_hm_es     diag2 ext (snapshot provenance chained over rounds; interventions on layer 0 via hierarchy)
#   local20   lifecycle closure with the local20 ingestion order + diag2 flat at round 5 (straddle split; a exact)
#   timing    lifecycle --phases closure,insert at 1 and 8 threads; lifecycle_ext --timing_only hm_merge/fgim at 1,8,64
#             and hm_es at 1 (authors' own phase timers)
#   parclosure  diag2 parclosure (measured speedups of seed search / prune at 1/8/64 thr applied to the phase table)
# Graphs, kNN caches and external exports live in node-local /tmp (removed at exit); JSON + logs go to RES.
set -uo pipefail
source ~/miniconda3/bin/activate mvi
CODE=${CODE_DIR:-$HOME/mvi4}; cd "$CODE" || exit 1
DS=${DS:?set DS}
case $DS in
  sift1m)    DEF=instr,flat_closure,flat_insert,ext_run,ext_hm_merge,ext_hm_es,parclosure,local20,control,provonly,timing; TG=${TARGET:-0.95}; N=1000000;;
  gist1m)    DEF=instr,flat_closure,flat_insert,ext_run,ext_hm_merge,ext_hm_es,parclosure,control,provonly; TG=${TARGET:-0.9}; N=1000000;;
  bigann10m) DEF=instr,flat_closure,parclosure; TG=${TARGET:-0.95}; N=10000000;;
  *) echo "unknown DS $DS"; exit 2;;
esac
STEPS=${STEPS:-$DEF}
N=${N_OVR:-$N}
RES=${RES_DIR:-${SHARED_ROOT}/results/A/cluster/diag}; mkdir -p "$RES/logs"
J=${SLURM_JOB_ID:-$$}
W=${WORKDIR:-/tmp/mvi_diagD_${DS}_$J}; mkdir -p "$W"
[[ -z ${KEEP_WORK:-} ]] && trap 'rm -rf "$W"' EXIT
export OMP_NUM_THREADS=${T_OVR:-64} MB_MACHINE=cluster MB_ROOT=$CODE
NQ=${NQ:-1000}; T=${T_OVR:-64}; R=5
P=diagD_${DS}_seqR5
log() { echo "[$(date '+%F %T')] $*"; }
log "job $J on $(hostname); DS=$DS steps=$STEPS target=$TG W=$W; perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid)"
lscpu > "$RES/logs/lscpu_D_$J.txt"; grep -m1 'Model name' "$RES/logs/lscpu_D_$J.txt"; df -h /tmp | tail -1; free -g | head -2
has() { [[ ",$STEPS," == *",$1,"* ]]; }
DT=float32; [[ $DS == bigann10m ]] && DT=uint8
OPS=closure,insert; SAVE=all; FRESH=1,3,5; IVR=1,3,5; ROUNDS=all
if [[ $DS == bigann10m ]]; then OPS=closure; SAVE=4,5; FRESH=5; IVR=5; ROUNDS=4,5; fi
LC="python -m bench.driver.lifecycle --src $DS --n $N --nq $NQ --data_root $CODE/data --schedule sequential --R $R
    --threads $T --eval_entries medoid --machine cluster"
D2="python -m bench.driver.diag2 --src $DS --n $N --nq $NQ --data_root $CODE/data --dtype $DT --R $R --threads $T
    --target $TG --knn_cache $W/knn --tmp $W --machine cluster"
run() {  # name logfile cmd...
  local name=$1 lf=$2; shift 2
  log "start $name"; local t0=$(date +%s)
  "$@" > "$lf" 2>&1; local rc=$?
  log "end $name rc=$rc ($(( $(date +%s) - t0 ))s)"; tail -3 "$lf"
}

if has instr; then
  run instr "$RES/logs/${P}_instr_$J.log" env MB_PYDIR=bench/python_phases $LC --operators $OPS --fresh_every $FRESH \
    --phases --perf --provenance --save_graph "$W/g" --save_rounds $SAVE --out "$RES/${P}_instr"
fi
if has flat_closure; then
  IV=a,a=,topup,b:all,c,d; KA=""
  [[ $DS == bigann10m ]] && { IV=a,a=,topup,c; KA="--knn_approx_ef 200 --sample 10000"; }
  run flat_closure "$RES/logs/${P}_flat_closure_$J.log" env MB_PYDIR=bench/python_phases $D2 flat --op closure \
    --graph_dir "$W/g" --rounds $ROUNDS --iv_rounds $IVR --interventions "$IV" $KA --out "$RES/${P}_flat_closure.json"
fi
if has flat_insert; then
  run flat_insert "$RES/logs/${P}_flat_insert_$J.log" env MB_PYDIR=bench/python_phases $D2 flat --op insert \
    --graph_dir "$W/g" --rounds all --iv_rounds $IVR --interventions "" --out "$RES/${P}_flat_insert.json"
fi
if has ext_run; then
  run ext_run "$RES/logs/${P}_ext_run_$J.log" env MB_PYDIR=bench/python_phases python bench/driver/lifecycle_ext.py \
    --src $DS --n $N --nq $NQ --R $R --threads $T --data_root $CODE/data --operators hm_merge,hm_es \
    --hm_merge $CODE/ext_build/hm_merge --fgim_chain $CODE/ext_build/fgim_chain --keep_exports --run_dir "$W/ext" \
    --log_dir "$RES/logs/${P}_ext_$J" --out "$RES/${P}_ext" --machine cluster
fi
for op in hm_merge hm_es; do
  if has ext_$op; then
    run ext_$op "$RES/logs/${P}_ext_${op}_$J.log" env MB_PYDIR=bench/python_phases $D2 ext --op $op --run_dir "$W/ext" \
      --iv_rounds 1,3,5 --interventions a,a=,topup,b:all,c,d --out "$RES/${P}_ext_${op}.json"
  fi
done
if has parclosure; then
  run parclosure "$RES/logs/${P}_parclosure_$J.log" env MB_PYDIR=bench/python_phases $D2 parclosure --graph_dir "$W/g" \
    --phase_json "$RES/${P}_instr_closure.json" --insert_json "$RES/${P}_instr_insert.json" --out "$RES/${P}_parclosure.json"
fi
if has local20; then
  run local20_lc "$RES/logs/${P}_local20_instr_$J.log" env MB_PYDIR=bench/python_phases $LC --order local20 --operators closure \
    --fresh_every 5 --phases --provenance --save_graph "$W/gl" --save_rounds 4,5 --out "$RES/${P}_local20_instr"
  run local20_diag "$RES/logs/${P}_local20_flat_closure_$J.log" env MB_PYDIR=bench/python_phases $D2 flat --order local20 \
    --op closure --graph_dir "$W/gl" --rounds 4,5 --iv_rounds 5 --interventions a,c,d --a_mode exact \
    --out "$RES/${P}_local20_flat_closure.json"
fi
if has control; then
  run control "$RES/logs/${P}_control_$J.log" env MB_PYDIR=bench/python $LC --operators $OPS --fresh_every none \
    --out "$RES/${P}_control"
fi
if has provonly; then
  run provonly "$RES/logs/${P}_provonly_$J.log" env MB_PYDIR=bench/python $LC --operators $OPS --fresh_every none \
    --provenance --out "$RES/${P}_provonly"
fi
if has timing; then
  for t in 1 8; do
    run timing_flat_t$t "$RES/logs/${P}_timing_t${t}_$J.log" env OMP_NUM_THREADS=$t MB_PYDIR=bench/python_phases \
      python -m bench.driver.lifecycle --src $DS --n $N --nq $NQ --data_root $CODE/data --schedule sequential --R $R \
      --threads $t --eval_entries medoid --machine cluster --operators closure,insert --fresh_every none --phases \
      --out "$RES/${P}_timing_t$t"
  done
  for t in 1 8 64; do
    for op in hm_merge fgim_mgraph hm_es; do
      [[ $op == hm_es && $t != 1 ]] && continue
      run timing_ext_${op}_t$t "$RES/logs/${P}_timing_ext_${op}_t${t}_$J.log" env MB_PYDIR=bench/python_phases \
        python bench/driver/lifecycle_ext.py --src $DS --n $N --nq $NQ --R $R --threads $T --merge_threads $t --ref_threads $T \
        --data_root $CODE/data --operators $op --hm_merge $CODE/ext_build/hm_merge --fgim_chain $CODE/ext_build/fgim_chain \
        --timing_only --check_ef 100 --run_dir "$W/ext_t" --log_dir "$RES/logs/${P}_timing_ext_t${t}_$J" \
        --out "$RES/${P}_timing_ext_t$t" --machine cluster
    done
  done
fi
du -sh "$RES"
log done
