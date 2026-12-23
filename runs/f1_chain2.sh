#!/bin/bash
# F1 chain: SIFT1M 1:10, 1:100; GIST1M 1:1; GloVe-100 1:1. Waits for 1-min load < 10 before each run (cap 3 h).
source ~/miniconda3/bin/activate mvi
cd ~/mvi_ext/runs/f1
waitload() { local t=0; while [ "$(awk '{print int($1)}' /proc/loadavg)" -ge 10 ] && [ $t -lt 10800 ]; do sleep 60; t=$((t+60)); done; echo "load at start: $(cat /proc/loadavg) (waited ${t}s)"; }
run() { # src n ratio
  local src=$1 n=$2 r=$3 tag=f1_${1}_n${2}_r${3}
  waitload > ~/mvi_ext/runs/f1/$tag.wait
  MB_ROOT=~/mvi_m2 python ~/mvi_ext/tools/oneshot.py --src $src --n $n --ratio $r --threads 8 --data_root ~/mvi/data \
    --run_dir ~/mvi_ext/runs/f1/${src}_n${n}_r${r} --out ~/mvi_ext/runs/f1/$tag.json --export_graphs > ~/mvi_ext/runs/f1/$tag.log 2>&1
}
run sift1m 1000000 10
run sift1m 1000000 100
run gist1m 1000000 1
run glove100 1183514 1
echo chain done > ~/mvi_ext/runs/f1/chain2.done
