#!/bin/bash
# Seed and parameter runs (r1): BigANN-100M sequential R=5 jobs on cluster. Run on the cluster login node from ~/mvi_r2.
#   bash runs/r1_cluster_submit.sh --list
#   bash runs/r1_cluster_submit.sh [--dry-run] JOB [JOB ...]     (submit gradually: two at a time)
# Jobs (each one exclusive 64-core node, node04 excluded, staged from the md5-checked /shared copy, no network):
#   lc12 lc13   E1/E2  Ins-flat, Closure (serial, as job02), Ins-hnsw, unmerged; order/build seed S; per-query + time curve
#   hm12 hm13   E1/E2  HM (hm_merge, λ=4) and HM-port (hm_es); order seed S                      (as job14)
#   jp12 jp13   E1/E2  JoinPath beam 48 then beam 96 (knee claim), order/build seed S            (as job16 / job27)
#   e3          E3     HM with our size-based λ schedule, then fixed λ=8, then fixed λ=20; default seed (pairs with job14)
#   e8_10m e8_20m  E8  size-capped tiered history (bench/E8_capped_tiered.md): 40 leaves of 2.5M, merges up to 10M / 20M
#               (k = 10 / 5 final segments), then the whole live set searched across segments (separate, shared bound
#               plain and g=0.9) vs one fresh graph vs fresh per segment. Ins-hnsw (lifecycle.py), then JoinPath beam 48
#               (lifecycle_del.py), then HM (lifecycle_ext.py), each driver run even if an earlier one failed; order seed 11;
#               per-query npz; no time curve (cluster time-H is not reported). Estimated 13-16 h of the 36 h.
# E4 (shared-bound unmerged) at 100M is added after E4 is validated at 1M/10M.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export CODE_DIR=${CODE_DIR:-$HOME/mvi_r2}   # mvi_r2 = mvi_r1 + NUMA fix
export LOCAL_DATA=${SHARED_ROOT}/data LOCAL_ONLY=1   # md5-checked copy; fail rather than fall back to the network
DL=7200      # DRIVER_DEADLINE: fail if the driver has not started 2 h after job start
SYNC=1800    # partial outputs to /shared every 30 min
COMMON="--nq 1000 --data_root \$WORK/data --machine cluster --per_query \$WORK/out/pq --time_curve --time_reps 3 --qps_threads 64"
E8C="--nq 1000 --data_root \$WORK/data --machine cluster --per_query \$WORK/out/pq --order_seed 11"   # E8: no timing flags
E8L=40   # E8 leaves: 100M / 40 = 2.5M each (R=5 leaf: 16.7M); every merge joins two equal graphs, every final segment = cap

cmd_for() {
  local j=$1 S
  case $j in
    lc12|lc13) S=${j#lc}
      echo "python -m bench.driver.lifecycle --src bigann100m --n 100000000 --order random --schedule sequential --R 5" \
           "--operators insert,closure,hnsw_insert,hnsw_separate --seed_frac 0.05 --refine 0 --fresh_every proto" \
           "--eval_entries both --repeats 1 --snapshot none --threads 64 --order_seed $S --seed_all $S $COMMON" \
           "--out \$WORK/out/big_bigann100m_sequential_R5_s$S";;   # no --trace: keeps out < 5 GB so every .npz is copied
    hm12|hm13) S=${j#hm}
      echo "python bench/driver/lifecycle_ext.py --src bigann100m --n 100000000 --R 5 --threads 64 --merge_threads 64" \
           "--operators hm_merge,hm_es --fresh_every proto --order_seed $S --seed_all $S $COMMON --run_dir \$WORK/f2run" \
           "--out \$WORK/out/f2ext/f2ext_bigann100m_sequential_R5_s$S";;
    jp12|jp13) S=${j#jp}; local b out=""
      for b in 48 96; do
        out+="${out:+ && }python bench/driver/lifecycle_del.py --src bigann100m --n 100000000 --dtype uint8 --R 5 --del_frac 0"
        out+=" --operators lucene_rule --lucene_join_ef $b --tag_suffix _b${b}_s$S --threads 64 --order_seed $S --seed_all $S"
        out+=" $COMMON --out \$WORK/out/big_bigann100m_sequential_R5_lucene_rule_b${b}_s$S.json"
      done; echo "$out";;
    e3) local v out="" base="python bench/driver/lifecycle_ext.py --src bigann100m --n 100000000 --R 5 --threads 64 --merge_threads 64 --operators hm_merge --fresh_every proto $COMMON --run_dir \$WORK/f2run"
      for v in "--hm_lambda_schedule size:lsize" "--hm_lambda 8:lam8" "--hm_lambda 20:lam20"; do
        out+="${out:+ && }$base ${v%%:*} --out \$WORK/out/f2ext/f2ext_bigann100m_sequential_R5_${v##*:}"
      done; echo "$out";;
    e8_10m|e8_20m) local c=${j#e8_} cap h; cap=$(( ${c%m} * 1000000 ))
      h="--schedule tiered_capped --n_segments $E8L --max_segment $cap --fresh_every all --final_shared plain,0.9"
      local st="e8_bigann100m_tc${c}_L${E8L}"
      echo "python -m bench.driver.lifecycle --src bigann100m --n 100000000 --order random $h --operators hnsw_insert" \
           "--eval_entries own --repeats 1 --snapshot none --threads 64 $E8C --out \$WORK/out/${st}_hnsw_insert.json ;" \
           "python bench/driver/lifecycle_del.py --src bigann100m --n 100000000 --dtype uint8 $h --del_frac 0" \
           "--operators lucene_rule --lucene_join_ef 48 --tag_suffix _b48 --threads 64 $E8C" \
           "--out \$WORK/out/${st}_lucene_rule_b48.json ;" \
           "python bench/driver/lifecycle_ext.py --src bigann100m --n 100000000 $h --threads 64 --merge_threads 64" \
           "--operators hm_merge $E8C --run_dir \$WORK/f2run --out \$WORK/out/f2ext/$st";;
    *) return 1;;
  esac
}

ALL="lc12 lc13 hm12 hm13 jp12 jp13 e3 e8_10m e8_20m"
DRY=(); JOBS=()
while (($#)); do case $1 in
  --list) for j in $ALL; do echo "## $j"; cmd_for $j; done; exit 0;;
  --dry-run) DRY=(--dry-run); shift;;
  *) cmd_for "$1" >/dev/null || { echo "unknown job $1 (known: $ALL)" >&2; exit 2; }; JOBS+=("$1"); shift;;
esac; done
((${#JOBS[@]})) || { echo "no job given (known: $ALL)" >&2; exit 2; }
[[ -d $CODE_DIR/bench/driver ]] || { echo "CODE_DIR $CODE_DIR missing" >&2; exit 1; }
for j in "${JOBS[@]}"; do
  echo "===== $j"
  sched=sequential R=5   # informational (job env); the command is cmd_for's. E8: merges done (40 leaves, cap 4 / 8 leaves)
  case $j in e8_10m) sched=tiered_capped R=30;; e8_20m) sched=tiered_capped R=35;; esac
  JOBNAME=r1_$j bash "$HERE/big_submit.sh" --dataset bigann100m --schedule $sched --R $R --operators "r1_$j" \
    --cmd "$(cmd_for $j)" --exclude node04 --driver-deadline $DL --sync $SYNC ${DRY[@]+"${DRY[@]}"}
done
