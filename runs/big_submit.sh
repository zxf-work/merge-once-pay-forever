#!/bin/bash
# Submit a >=100M job (run on the cluster login node from ~/mvi).
#   bash runs/big_submit.sh --dataset deep100m --schedule sequential --R 5 \
#        --operators insert,closure,hnsw_insert,hnsw_separate [--node node01] [--fp32-control]
#        [--cmd '...'] [--cache cluster:${SCRATCH}/mvi_cache] [--cache-push] [--dry-run] [--exclude node01]
#        [--time 4-00:00:00] [--sync 1800 (PERIODIC_SYNC: partial outputs to /shared every N s)]
#        [--vmsample 60 (VM_SAMPLE: kernel memory / driver state sampler -> logs/big_<job>_vm.log)] [--begin now+45minutes]
#        [--driver-deadline 7200 (DRIVER_DEADLINE: fail the job if CMD has not started N s after job start)]
# Env: CODE_DIR (checkout the job runs from, default ~/mvi), CPU_RES (cpu copy-back dir relative to ~).
# Variables travel through the inherited environment (--export=ALL), so commas in CMD/OPERATORS are safe.
# BigANN staging can come from a shared-FS copy instead of the network: set LOCAL_DATA (and LOCAL_ONLY=1 to forbid a
# network fallback); see stage_lib.sh local_pull. Used from 2026-11-12 (fbaipublicfiles certificate expired).
# sift1b and --fp32-control are pinned to node01 (--nodelist).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/stage_lib.sh"
TLIM=""; BEGIN=""; DS=""; SCHED=sequential; R=5; OPS=insert,closure,hnsw_insert,hnsw_separate; NODE=""; EXCL=""; DRYRUN=0
export FP32_CONTROL=0 CMD="${CMD:-}"
while (($#)); do case $1 in
  --dataset) DS=$2; shift 2;; --schedule) SCHED=$2; shift 2;; --R) R=$2; shift 2;; --operators) OPS=$2; shift 2;;
  --node) NODE=$2; shift 2;; --exclude) EXCL=$2; shift 2;; --fp32-control) FP32_CONTROL=1; shift;; --cmd) CMD=$2; shift 2;;
  --cache) export CACHE=$2; shift 2;; --cache-push) export CACHE_PUSH=1; shift;; --dry-run) DRYRUN=1; shift;;
  --time) TLIM=$2; shift 2;; --sync) export PERIODIC_SYNC=$2; shift 2;; --vmsample) export VM_SAMPLE=$2; shift 2;; --begin) BEGIN=$2; shift 2;;
  --driver-deadline) export DRIVER_DEADLINE=$2; shift 2;;
  *) echo "unknown arg $1" >&2; exit 2;; esac; done
[[ -n $DS ]] || { echo "--dataset required" >&2; exit 2; }
for d in ${DS//,/ }; do ds_valid "$d" || { echo "unknown dataset $d" >&2; exit 2; }; done
if [[ -z $NODE ]]; then [[ $DS == *sift1b* || $FP32_CONTROL == 1 ]] && NODE=node01; fi
[[ $DS == *sift1b* || $FP32_CONTROL == 1 ]] && [[ $NODE != node01 ]] && { echo "sift1b / --fp32-control require node01" >&2; exit 2; }
if [[ $FP32_CONTROL == 1 && $DS != msmarco* ]]; then echo "--fp32-control only applies to msmarco datasets" >&2; exit 2; fi
export DATASET=$DS SCHEDULE=$SCHED R OPERATORS=$OPS
[[ -n $CMD ]] || CMD=$(default_cmd "${DS%%[, ]*}" "$SCHED" "$R" "$OPS")
export CMD
JOB=big_${DS//,/+}_${SCHED}_R${R}; [[ $FP32_CONTROL == 1 ]] && JOB=${JOB}_fp32
[[ -n ${JOBNAME:-} ]] && JOB=$JOBNAME   # optional override (r1_cluster_submit.sh)
SB=(sbatch --export=ALL --job-name="$JOB"); [[ -n $TLIM ]] && SB+=(--time="$TLIM"); [[ -n $BEGIN ]] && SB+=(--begin="$BEGIN"); [[ -n $NODE ]] && SB+=(--nodelist="$NODE"); [[ -n $EXCL ]] && SB+=(--exclude="$EXCL")
SB+=("$HERE/big_cluster.sbatch")
echo "env: DATASET=$DS SCHEDULE=$SCHED R=$R OPERATORS=$OPS FP32_CONTROL=$FP32_CONTROL CACHE=${CACHE:-} CACHE_PUSH=${CACHE_PUSH:-0}"
echo "CMD=$CMD"
echo "${SB[*]}"
if ((DRYRUN)); then
  export DRY=1 WORK='$WORK'; [[ $FP32_CONTROL == 1 ]] && export KEEP_FP32=1
  need=400; for d in ${DS//,/ }; do g=$(ds_need_gb "$d"); ((g>need)) && need=$g; done
  echo; echo "# ---- staged commands (DRY): preflight needs >= $need GB free /tmp, then:"
  for d in ${DS//,/ }; do stage_dataset "$d"; gate_dataset "$d"; done
  print_estimate "${DS%%[, ]*}" "$CMD"
  for d in ${DS//,/ }; do case $d in
    msmarco100m) echo "# expected staging (fresh): 53 shards 207 GB at ~73 MB/s ~ 47-50 min + convert ~10 min (16 threads, est.) + GT 1000 x 100M x 1024 ~ 5-10 min (64 threads, est.) ~ 65-75 min";;
    msmarco10m)  echo "# expected staging (fresh): 6 shards 23 GB ~ 5-6 min + convert ~1 min + GT ~1 min ~ 8 min";;
  esac; done
  echo "+ bash -c \"\$CMD\"   # DATA_ROOT=\$WORK/data OUT=\$WORK/out"
  echo "+ copy-back: rsync \$WORK/out -> ${SHARED_ROOT}/results/A/cluster/ (<5 GB, else JSON+logs) and -> cpu-server:~/mvi/results/A/cluster/; phases.json; rm -rf \$WORK"
  exit 0
fi
mkdir -p ${SHARED_ROOT}/logs
"${SB[@]}"
