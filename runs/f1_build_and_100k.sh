#!/bin/bash
set -u; source ~/miniconda3/bin/activate mvi
R=~/mvi_ext/pg-fast-merging; B=~/mvi_ext/build
cd ~/mvi_ext/tools
g++ -Wno-write-strings -Wno-unused-result -Wno-format -O3 -fopenmp -I ~/mvi_ext/HNSWMerger/HNSW-Merger hm_merge.cpp -o $B/hm/hm_merge 2>&1 | grep -m8 "error"; echo "hm_merge rc=${PIPESTATUS[0]}"
g++ -std=c++17 -Ofast -march=native -msse4.2 -mavx2 -mfma -fopenmp -DNDEBUG -I$R/src/include -I$R/src fgim_bench.cpp $B/fgim/src/libfgim.a -o $B/fgim/fgim_bench 2>&1 | grep -m8 "error"; echo "fgim_bench rc=${PIPESTATUS[0]}"
[ -x $B/hm/hm_merge ] && [ -x $B/fgim/fgim_bench ] || exit 1
mkdir -p ~/mvi_ext/runs/f1
uptime
cd ~/mvi_ext/runs/f1 && MB_ROOT=~/mvi_m2 nohup python ~/mvi_ext/tools/oneshot.py --src sift1m --n 100000 --ratio 1 --threads 8 --data_root ~/mvi/data \
  --run_dir ~/mvi_ext/runs/f1/sift1m_n100000_r1 --out ~/mvi_ext/runs/f1/f1_sift1m_n100000_r1.json > ~/mvi_ext/runs/f1/f1_sift1m_n100000_r1.log 2>&1 &
echo "launched pid $!"; sleep 45; tail -5 ~/mvi_ext/runs/f1/f1_sift1m_n100000_r1.log
