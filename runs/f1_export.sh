#!/bin/bash
source ~/miniconda3/bin/activate mvi
cd ~/mvi_ext/runs/f1
for n in 1000000 100000; do
  MB_ROOT=~/mvi_m2 python ~/mvi_ext/tools/oneshot.py --src sift1m --n $n --ratio 1 --threads 8 --data_root ~/mvi/data \
    --run_dir ~/mvi_ext/runs/f1/sift1m_n${n}_r1 --out ~/mvi_ext/runs/f1/f1_sift1m_n${n}_r1_lowload.json \
    --ops insert,closure,stitch,hnsw_insert,hnsw_separate --redo insert,closure,stitch_0.1,stitch_0.25,hnsw_insert,hnsw_separate \
    --export_graphs > ~/mvi_ext/runs/f1/f1_sift1m_n${n}_r1_export.log 2>&1
done
