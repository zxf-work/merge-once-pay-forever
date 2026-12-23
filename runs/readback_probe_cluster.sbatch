#!/bin/bash
#SBATCH --job-name=readback_probe
#SBATCH --partition=compute
#SBATCH -N1
#SBATCH --cpus-per-task=48
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=${SHARED_ROOT}/logs/readback_probe_%j.out
# Does reading a graph back from file make it cheaper per dc on cluster? bench/driver/readback_probe.py,
# SIFT1M, 48 shared cores spanning both sockets, interleave policy as in the fixed drivers. Graph files in node-local /tmp, removed.
cd ~/mvi_r2 || exit 1
source ~/miniconda3/bin/activate mvi
export OMP_NUM_THREADS=48
echo "job $SLURM_JOB_ID on $(hostname)"; lscpu | grep -E "Model name|Socket|NUMA"
T=/tmp/user_readback_$SLURM_JOB_ID
python bench/driver/readback_probe.py --data_root $HOME/mvi/data --tmp $T
rc=$?; rm -rf $T; echo "rc=$rc"
