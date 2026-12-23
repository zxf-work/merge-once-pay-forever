#!/bin/bash
#SBATCH --job-name=big
#SBATCH --partition=compute
#SBATCH --exclusive
#SBATCH -N1
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH -t 36:00:00
#SBATCH --output=${SHARED_ROOT}/logs/big_%j.out
# Self-contained >=100M job on cluster: preflight -> stage inputs into node-local /tmp ->
# gate -> run CMD -> copy results back -> always clean /tmp. Submit with big_submit.sh (it sets the env below,
# which sbatch inherits; commas in CMD are therefore safe). Direct use:
#   DATASET=deep100m SCHEDULE=sequential R=5 OPERATORS=insert,closure sbatch runs/big_cluster.sbatch
# Env: DATASET (name or list; bigann100m bigann10m deep100m sift1b msmarco100m msmarco10m)
#      CMD (default: lifecycle line built from DATASET SCHEDULE R OPERATORS; $WORK/$DATA_ROOT/$OUT expand at run time)
#      CACHE=cluster:${SCRATCH}/mvi_cache  CACHE_PUSH=1  FP32_CONTROL=1 (msmarco: fp32 base.fbin instead of fp16)
#      STREAMS (4) MARCO_STREAMS (8) MARCO_WORKERS (16, conversion threads) GT_THREADS (64, msmarco in-job GT)
#      NQ (1000; msmarco GT queries = NQ) REPEATS ENVFILE (sourced first)
#      PERIODIC_SYNC (seconds, e.g. 1800): copy JSON/npy/logs under $WORK/out to $RES/partial_<job> while CMD runs
#      VM_SAMPLE (seconds, e.g. 60): /proc/vmstat + meminfo + driver status/wchan -> logs/big_<job>_vm.log
#      DRIVER_DEADLINE (seconds, e.g. 7200): progress guard. If CMD has not been launched this long after the script
#        started (staging/gate hung, e.g. job23: convert stuck in NFS D-state on node04 for >3 h), the job fails
#        itself: SIGTERM then SIGKILL to every descendant process, then exit 143 through the normal cleanup trap.
# msmarco10m/100m: shards -> base.f16bin (L2-normalised, fp16) + query.fbin -> text_gt.py GT; CMD runs
#      --src raw --dtype float16 --hnsw_external; the lifecycle --estimate of CMD is printed before the run.
set -uo pipefail
[[ -n ${ENVFILE:-} ]] && source "$ENVFILE"
source ~/miniconda3/bin/activate mvi
CODE_DIR=${CODE_DIR:-$HOME/mvi}; cd "$CODE_DIR" || exit 1
source "$CODE_DIR/runs/stage_lib.sh"
DATASET=${DATASET:?set DATASET}; SCHEDULE=${SCHEDULE:-sequential}; R=${R:-5}
OPERATORS=${OPERATORS:-insert,closure,hnsw_insert,hnsw_separate}
[[ ${FP32_CONTROL:-0} == 1 ]] && export KEEP_FP32=1
DATASETS=${DATASET//,/ }
for ds in $DATASETS; do ds_valid "$ds" || die "unknown dataset $ds" 2; done
RES_ROOT=${SHARED_ROOT}/results
RES=$RES_ROOT/A/cluster
export OMP_NUM_THREADS=64 STREAMS MARCO_STREAMS MARCO_WORKERS GT_THREADS KEEP_FP32 CACHE CACHE_PUSH FP32_CONTROL

# ---- 1. fail fast
log "job ${SLURM_JOB_ID:-local} on $(hostname); datasets: $DATASETS"
df -h /tmp /shared
need=400; for ds in $DATASETS; do g=$(ds_need_gb "$ds"); ((g>need)) && need=$g; done
free_gb=$(( $(df -B1 --output=avail /tmp | tail -1) / 1000000000 ))
((free_gb >= need)) || die "/tmp has ${free_gb} GB free, need >= ${need} GB" 10
T=$RES_ROOT/.wtest_${SLURM_JOB_ID:-$$}
mkdir -p "$RES_ROOT" && echo ok > "$T" && rm -f "$T" || die "$RES_ROOT does not accept a test write" 11
[[ -d "$CODE_DIR/data/" ]] || log "WARN $CODE_DIR/data symlink missing"
export WORK=/tmp/mvi_${SLURM_JOB_ID:-$$}
mkdir -p "$WORK/data" "$WORK/out/traces" || die "cannot create $WORK" 12
export DATA_ROOT=$WORK/data OUT=$WORK/out
CMD_PID=""
cleanup() {  # always: copy results first, then remove WORK
  local rc=$?; trap - EXIT TERM INT
  [[ -n $CMD_PID ]] && kill "$CMD_PID" 2>/dev/null
  [[ -n ${SYNC_PID:-} ]] && kill "$SYNC_PID" 2>/dev/null
  [[ -n ${VM_PID:-} ]] && kill "$VM_PID" 2>/dev/null
  [[ -n ${WD_PID:-} ]] && kill "$WD_PID" 2>/dev/null
  log "cleanup (rc=$rc): du of everything"; du -sh "$WORK"/* "$WORK"/out/* 2>/dev/null; df -h /tmp
  copy_back || true
  rm -rf "$WORK"; log "removed $WORK"; exit $rc
}
trap cleanup EXIT; trap 'exit 143' TERM INT

# ---- optional progress guard (DRIVER_DEADLINE seconds after script start): CMD must have been launched by then
WD_PID=""
kill_tree() {  # sig pid... : signal the given pids and all their descendants (children first)
  local sig=$1 p c; shift
  for p in "$@"; do for c in $(pgrep -P "$p" 2>/dev/null); do kill_tree "$sig" "$c"; done; kill -"$sig" "$p" 2>/dev/null; done
}
if [[ -n ${DRIVER_DEADLINE:-} ]]; then
  MAIN_PID=$$
  ( sleep "$DRIVER_DEADLINE"
    [[ -e $WORK/.driver_started ]] && exit 0
    log "FATAL: progress guard: CMD not launched within ${DRIVER_DEADLINE}s of job start; failing the job"
    ps -u "$(id -un)" -o pid,ppid,stat,etime,time,wchan:24,args 2>/dev/null | cut -c1-200
    touch "$WORK/.deadline_hit"
    kids=$(pgrep -P "$MAIN_PID" | grep -vx "$BASHPID")
    kill_tree TERM $kids; sleep "${GUARD_KILL_WAIT:-60}"
    kids=$(pgrep -P "$MAIN_PID" | grep -vx "$BASHPID")
    [[ -n $kids ]] && { log "progress guard: SIGKILL to remaining children"; kill_tree KILL $kids; }
    kill -TERM "$MAIN_PID" ) &
  WD_PID=$!
  log "progress guard: CMD must start within ${DRIVER_DEADLINE}s"
fi

# ---- optional kernel-memory sampler (VM_SAMPLE seconds): one line per sample to ${SHARED_ROOT}/.../logs/big_<job>_vm.log
# vmstat counters are cumulative since boot (diff consecutive lines); drv = newest bench.driver.lifecycle process.
VM_PID=""
if [[ -n ${VM_SAMPLE:-} ]]; then
  VML=${SHARED_ROOT}/logs/big_${SLURM_JOB_ID:-local}_vm.log
  ( echo "# $(hostname) THP enabled=$(cat /sys/kernel/mm/transparent_hugepage/enabled) defrag=$(cat /sys/kernel/mm/transparent_hugepage/defrag) swappiness=$(cat /proc/sys/vm/swappiness)"
    while :; do
      v=$(awk '$1~/^(compact_stall|compact_fail|pgmajfault|pgscan_direct|pgsteal_direct|thp_fault_alloc|thp_collapse_alloc)$/{printf "%s=%s ",$1,$2}' /proc/vmstat)
      m=$(awk '$1~/^(AnonHugePages|Cached|MemAvailable|SwapFree):$/{sub(":","",$1);printf "%s=%dMB ",$1,$2/1024}' /proc/meminfo)
      p=$(pgrep -n -f '[b]ench[.]driver[.]lifecycle' || true); d="drv=none"
      if [[ -n $p && -r /proc/$p/status ]]; then
        d="drv=$p $(awk '$1=="VmRSS:"{printf "VmRSS=%dMB ",$2/1024} $1=="State:"{printf "State=%s ",$2}' /proc/$p/status)wchan=$(cat /proc/$p/wchan 2>/dev/null || echo ?) thp_disabled=$(awk '$1=="THP_enabled:"{print ($2==0)?"yes":"no"}' /proc/$p/status)"
      fi
      echo "[$(date '+%F %T')] $v$m$d"
      sleep "$VM_SAMPLE"
    done ) >> "$VML" 2>&1 &
  VM_PID=$!
  log "vm sampler every ${VM_SAMPLE}s -> $VML"
fi

# ---- 2. stage, 3. gate
for ds in $DATASETS; do
  phase_begin "stage_$ds"; stage_dataset "$ds"; phase_end
  phase_begin "gate_$ds";  gate_dataset "$ds";  phase_end
done
df -h /tmp; du -sh "$WORK/data"/*

# ---- 4. run
first=${DATASETS%% *}
CMD=${CMD:-$(default_cmd "$first" "$SCHEDULE" "$R" "$OPERATORS")}
export CMD
log "CMD: $CMD"
print_estimate "$first" "$CMD"
phase_begin run
touch "$WORK/.driver_started"
[[ -n $WD_PID ]] && { kill "$WD_PID" 2>/dev/null; WD_PID=""; }
bash -c "$CMD" &
CMD_PID=$!
SYNC_PID=""
if [[ -n ${PERIODIC_SYNC:-} ]]; then   # seconds; JSON/logs/traces written so far -> $RES/partial_<job> (survives a timeout)
  PD=$RES/partial_${SLURM_JOB_ID:-local}; mkdir -p "$PD"
  ( while sleep "$PERIODIC_SYNC"; do
      rsync -a --prune-empty-dirs --exclude='*.npz' --include='*/' --include='*.json' --include='*.npy' --include='*.log' \
        --exclude='*' "$WORK/out/" "$PD/" 2>/dev/null && echo "[$(date '+%F %T')] periodic sync -> $PD"
      cp -f "${SHARED_ROOT}/logs/big_${SLURM_JOB_ID:-x}.out" "$PD/slurm.out" 2>/dev/null
    done ) &
  SYNC_PID=$!
fi
wait "$CMD_PID"; rc=$?
CMD_PID=""
phase_end
log "CMD exit $rc"
exit $rc   # trap does step 5 (copy-back, phases.json, cleanup)
