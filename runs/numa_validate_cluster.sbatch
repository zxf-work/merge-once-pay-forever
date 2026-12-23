#!/bin/bash
#SBATCH --job-name=numa_val
#SBATCH --partition=compute
#SBATCH -N1
#SBATCH --cpus-per-task=48
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=${SHARED_ROOT}/logs/numa_val_%j.out
# does --numa interleave (memory interleave + fixed timing core) make cluster time-H track dcs-H?
# SIFT1M R=5 seed 12 (same cell as the cpu seed-12 runs, where time-H = dcs-H within 0.07), --numa none vs interleave.
# 48 cores of a shared node so that they span both sockets. Code ~/mvi_r2.
cd ~/mvi_r2 || exit 1
source ~/miniconda3/bin/activate mvi
export OMP_NUM_THREADS=48
O=${SHARED_ROOT}/results/A/cluster/numa_val; W=/tmp/numa_val_$SLURM_JOB_ID; mkdir -p $O; trap 'rm -rf $W' EXIT
D=$HOME/mvi/data
echo "job $SLURM_JOB_ID on $(hostname); cpus $(python -c 'import os; print(sorted(os.sched_getaffinity(0)))')"
for pol in none interleave; do
  C="--nq 1000 --data_root $D --machine cluster --numa $pol --per_query $O/pq_$pol --time_curve --time_reps 3"
  python -m bench.driver.lifecycle --src sift1m --n 1000000 --order random --schedule sequential --R 5 \
    --operators insert,closure,hnsw_insert --seed_frac 0.05 --refine 0 --fresh_every proto --eval_entries both --repeats 1 \
    --snapshot none --threads 48 --order_seed 12 --seed_all 12 $C --out $O/lc_$pol; echo "lc $pol rc=$?"
  python bench/driver/lifecycle_ext.py --src sift1m --n 1000000 --R 5 --threads 48 --merge_threads 48 --operators hm_merge,hm_es \
    --fresh_every proto --order_seed 12 --seed_all 12 $C --run_dir $W/f2run_$pol --out $O/hm_$pol; echo "hm $pol rc=$?"
done
echo done
