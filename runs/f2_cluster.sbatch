#!/bin/bash
#SBATCH --job-name=f2
#SBATCH --partition=compute
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=${SHARED_ROOT}/logs/f2_%A_%a.out
# F2 on cluster: one array task = one (dataset, schedule, R); runs insert, closure, hnsw_insert,
# hnsw_separate in ONE lifecycle process (shared fresh references). Submit with f2_cluster_submit.sh
# (it sets --array=0-<count-1>). Task grid: dataset x R x schedule, order below.
#   bash runs/f2_cluster.sbatch --list     print the grid (index, dataset, n, schedule, R)
#   bash runs/f2_cluster.sbatch --count    print the grid size
# Env: OPERATORS, REPEATS (3), NQ (1000), OUT_ROOT.
DATASETS="gist1m:1000000 glove100:1183514 deep1m:1000000"
RS="5 10 20 2 40"
SCHEDULES="sequential tiered leveled"
declare -a GRID=()
for ds in $DATASETS; do for R in $RS; do for S in $SCHEDULES; do
  # leveled (ratio 10) == sequential while R+1 <= 10 leaves
  if [[ $S == leveled ]] && (( R + 1 <= 10 )); then continue; fi
  GRID+=("${ds%%:*} ${ds##*:} $S $R")
done; done; done
case "${1:-}" in
  --count) echo ${#GRID[@]}; exit 0;;
  --list) for i in "${!GRID[@]}"; do echo "$i ${GRID[$i]}"; done; exit 0;;
esac

set -uo pipefail
cd ~/mvi || exit 1
source ~/miniconda3/bin/activate mvi
IDX=${SLURM_ARRAY_TASK_ID:?run through sbatch --array}
read -r DS N S R <<< "${GRID[$IDX]}"
OUT_ROOT=${OUT_ROOT:-${SHARED_ROOT}/results/A/cluster}
OPERATORS=${OPERATORS:-insert,closure,hnsw_insert,hnsw_separate}
NQ=${NQ:-1000}; REPEATS=${REPEATS:-3}
THREADS=${SLURM_CPUS_PER_TASK:-16}
export OMP_NUM_THREADS=$THREADS
if (( R <= 5 )); then FE=all; else FE=proto; fi
mkdir -p "$OUT_ROOT/traces" ${SHARED_ROOT}/logs
# dataset must exist (glove/deep may still be downloading or unavailable): exit 0 with a clear line if not
D=${SHARED_ROOT}/data
case $DS in
  gist1m)   need="$D/gist1m/gist/gist_base.fvecs:3844000000";;
  glove100) need="$D/glove100/glove-100-angular.hdf5:485413888";;
  deep1m)   need="$D/deep1b/deep-image-96-angular.hdf5:3848008288";;   # ann-benchmarks DEEP-10M HDF5 (angular); fbin mirror unreachable from the cluster
  *) need="";;
esac
for f in $need; do
  if [[ $(stat -c %s "${f%%:*}" 2>/dev/null || echo 0) != "${f##*:}" ]]; then
    echo "SKIP task $IDX ($DS $S R=$R): dataset file ${f%%:*} missing or wrong size (want ${f##*:}); rerun after staging"; exit 0
  fi
done
# skip operators whose JSON already exists
todo=()
for op in ${OPERATORS//,/ }; do
  [[ -s $OUT_ROOT/f2_${DS}_${S}_R${R}_${op}.json ]] || todo+=("$op")
done
if (( ${#todo[@]} == 0 )); then echo "all outputs exist for $DS $S R=$R"; exit 0; fi
ops=$(IFS=,; echo "${todo[*]}")
stem=f2_${DS}_${S}_R${R}
echo "task $IDX: $DS n=$N $S R=$R ops=$ops threads=$THREADS host=$(hostname) $(date)"
python -m bench.driver.lifecycle --src $DS --n $N --nq $NQ --data_root ~/mvi/data \
  --order random --schedule $S --R $R --operators $ops --seed_frac 0.05 --refine 0 \
  --fresh_every $FE --eval_entries both --repeats $REPEATS --threads $THREADS \
  --trace "$OUT_ROOT/traces/$stem" --out "$OUT_ROOT/$stem" --machine cluster
rc=$?
echo "exit $rc $(date)"
exit $rc
