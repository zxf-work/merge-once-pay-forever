#!/bin/bash
#SBATCH --job-name=f2time
#SBATCH --partition=compute
#SBATCH --exclusive
#SBATCH -N1
#SBATCH --cpus-per-task=64
#SBATCH --mem=0
#SBATCH -t 24:00:00
#SBATCH --output=${SHARED_ROOT}/logs/f2time_%j.out
# Re-timing of the published codes on a dedicated compute node (2x EPYC 7513; node01 excluded, it differs): the published merges
# under repeated compaction in lifecycle_ext.py --timing_only, each operator in its own process, at 64 and 1 threads,
# REPS repetitions, plus the denominators (rebuild_hnsw, rebuild_fgim over the final live set at the same threads).
# hm_es is single-threaded (baseline.h has no OpenMP): run only at 1 thread.
# Submit (cluster login node):
#   sbatch --export=ALL,DS=sift1m,R=10 runs/f2time_cluster.sbatch
#   sbatch --export=ALL,DS=gist1m,R=5  runs/f2time_cluster.sbatch
# Env: DS (sift1m|gist1m) R REPS (3) THREADS ("64 1") OPS CODE_DIR ($HOME/mvi3)
set -uo pipefail
source ~/miniconda3/bin/activate mvi
CODE_DIR=${CODE_DIR:-$HOME/mvi3}; cd "$CODE_DIR" || exit 1
export MB_ROOT=$CODE_DIR
DS=${DS:?set DS}; R=${R:?set R}; REPS=${REPS:-3}; THREADS=${THREADS:-64 1}
OPS=${OPS:-hm_merge hm_es fgim_mgraph hnsw_insert rebuild_hnsw rebuild_fgim}
RES=${SHARED_ROOT}/results/A/cluster/f2time
log() { echo "[$(date '+%F %T')] $*"; }
WORK=/tmp/mvi_f2time_${SLURM_JOB_ID:-$$}
OUT=$WORK/out; RUN=$WORK/run
mkdir -p "$WORK/data" "$OUT" "$RUN" "$RES" || exit 12
sync_out() { rsync -a "$OUT/" "$RES/" || log "WARN rsync to $RES failed"; }
cleanup() { local rc=$?; trap - EXIT TERM INT; sync_out
  cp -f "${SHARED_ROOT}/logs/f2time_${SLURM_JOB_ID:-x}.out" "$RES/f2time_${DS}_R${R}_job${SLURM_JOB_ID:-x}.slurm.out" 2>/dev/null
  rm -rf "$WORK"; log "removed $WORK (rc=$rc)"; exit $rc; }
trap cleanup EXIT; trap 'exit 143' TERM INT

log "job ${SLURM_JOB_ID:-local} on $(hostname) DS=$DS R=$R REPS=$REPS THREADS='$THREADS' OPS='$OPS'"
lscpu | grep -E 'Model name|^CPU\(s\)|Socket'; free -g | head -2; uptime
# ---- stage (node-local /tmp)
case $DS in
  sift1m) S=sift1m/sift; FILES="sift_base.fvecs sift_query.fvecs sift_groundtruth.ivecs";;
  gist1m) S=gist1m/gist; FILES="gist_base.fvecs gist_query.fvecs gist_groundtruth.ivecs";;
  *) log "unknown DS $DS"; exit 2;;
esac
mkdir -p "$WORK/data/$S"
t0=$(date +%s); for f in $FILES; do cp "$HOME/mvi/data/$S/$f" "$WORK/data/$S/" || exit 13; done
log "staged $DS in $(( $(date +%s) - t0 ))s"; du -sh "$WORK/data/$S"
md5sum ~/mvi_ext/tools/lifecycle_ext.py ~/mvi_ext/build/hm/hm_merge ~/mvi_ext/build/hm/builds ~/mvi_ext/build/fgim/fgim_chain

P=(python "$HOME/mvi_ext/tools/lifecycle_ext.py" --src "$DS" --n 1000000 --nq 1000 --R "$R" --threads 64
   --data_root "$WORK/data" --run_dir "$RUN" --timing_only --check_ef 100 --machine cluster)
fails=0
for rep in $(seq 1 "$REPS"); do
  for t in $THREADS; do
    for op in $OPS; do
      [[ $op == hm_es && $t != 1 ]] && continue
      stem=$OUT/f2time_${DS}_sequential_R${R}_t${t}_rep${rep}
      rm -f "$RUN"/logs/* 2>/dev/null
      log "rep=$rep t=$t op=$op load=$(cut -d' ' -f1-3 /proc/loadavg)"
      "${P[@]}" --operators "$op" --merge_threads "$t" --ref_threads "$t" --out "$stem" --log_dir "${stem}_${op}_logs" \
          > "${stem}_${op}.log" 2>&1
      rc=$?; ((rc)) && { fails=$((fails+1)); log "  rc=$rc"; }
      grep -E "done ->|^rebuild_|FAILED" "${stem}_${op}.log" | tail -2
      sync_out
    done
  done
done
log "all done, failures=$fails"; uptime
exit $((fails > 0))
