#!/bin/bash
# E5 protocol at SIFT1M on cpu (8 segments of 125K, 7 sequential merges; closure 5% vs insertion
# vs fresh at every round; both entry policies). Builds are sequential here; search is
# single-threaded. Run from ~/mvi with the mvi conda env active:  nohup bash runs/cpu_e5_sift1m.sh &
set -euo pipefail
cd ~/mvi
source ~/miniconda3/bin/activate mvi
N=${N:-1000000}; S=${S:-8}; NQ=${NQ:-1000}
mkdir -p results/A/cpu results/A/traces logs
TAG=e5_sift1m_n${N}_S${S}_s0.05_r0
export OMP_NUM_THREADS=${THREADS:-4}
python exp/eab_e5_lifecycle.py --src sift1m --n $N --S $S --seed_frac 0.05 --refine 0 \
  --data_root ~/mvi/data --nq $NQ --threads ${THREADS:-4} --repeats 3 --fresh_every all \
  --trace results/A/traces/$TAG --out results/A/cpu/$TAG.json > logs/$TAG.log 2>&1
echo "exit $?" >> logs/$TAG.log
