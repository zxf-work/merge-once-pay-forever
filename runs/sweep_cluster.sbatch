#!/bin/bash
#SBATCH --job-name=sweep
#SBATCH --partition=compute
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --nice=1000
#SBATCH --output=${SHARED_ROOT}/logs/sweep_%j.out
# Build-parameter sweep on cluster (shared node, 32 CPUs). Env: JOBS = space-separated sweep_del.sh jobs
# (cell:<ds>:<M>:<efc> | beam:<ds>:<M>:<efc>:<b>), MODE = del (default) | ext (then JOBS = <ds>:<M>:<efc>).
# Submit with --export=ALL and the variables set in the environment (sbatch --export splits values on commas).
set -u
cd ~/mvi_sweep || exit 1
source ~/miniconda3/bin/activate mvi
O=${SHARED_ROOT}/results/A/cluster/sweep
echo "[$(date +%T)] job $SLURM_JOB_ID on $(hostname); MODE=${MODE:-del}; JOBS=$JOBS"
if [ "${MODE:-del}" = ext ]; then
  RR=/tmp/mvi_sweep_$SLURM_JOB_ID; trap 'rm -rf $RR' EXIT
  bash runs/sweep_ext.sh cluster 32 $HOME/mvi/data $O $RR $JOBS
else
  bash runs/sweep_del.sh cluster 32 $HOME/mvi/data $O $JOBS
fi
echo "[$(date +%T)] done"; tail -30 $O/sweep.log
