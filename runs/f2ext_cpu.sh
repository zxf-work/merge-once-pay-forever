#!/bin/bash
# F2-ext runs on cpu (two streams x 8 threads). Outputs in ~/mvi_ext/runs/f2ext/out/.
source ~/miniconda3/bin/activate mvi
export MB_ROOT=~/mvi_m2
P="python $HOME/mvi_ext/tools/lifecycle_ext.py --nq 1000 --threads 8 --data_root $HOME/mvi/data"
B=~/mvi_ext/runs/f2ext; O=$B/out; mkdir -p $O
stream1() {
  $P --src sift1m --n 1000000 --R 5 --operators hm_merge,hm_es,fgim_mgraph,hnsw_insert --run_dir $B/sift1m_R5 --out $O/f2ext_sift1m_sequential_R5 > $O/f2ext_sift1m_sequential_R5.log 2>&1
  $P --src sift1m --n 1000000 --R 5 --hnsw_M 32 --hnsw_efc 64 --hm_lambda 4 --operators hm_merge --run_dir $B/sift1m_R5 --out $O/f2ext_sift1m_sequential_R5_paperM32efc64 > $O/f2ext_sift1m_sequential_R5_paperM32efc64.log 2>&1
  $P --src sift1m --n 1000000 --R 10 --hnsw_M 32 --hnsw_efc 64 --hm_lambda 4 --operators hm_merge --run_dir $B/sift1m_R10 --out $O/f2ext_sift1m_sequential_R10_paperM32efc64 > $O/f2ext_sift1m_sequential_R10_paperM32efc64.log 2>&1
}
stream2() {
  $P --src gist1m --n 1000000 --R 5 --operators hm_merge,hm_es,fgim_mgraph,hnsw_insert --run_dir $B/gist1m_R5 --out $O/f2ext_gist1m_sequential_R5 > $O/f2ext_gist1m_sequential_R5.log 2>&1
  $P --src sift1m --n 1000000 --R 10 --operators hm_merge,hm_es,fgim_mgraph,hnsw_insert --run_dir $B/sift1m_R10 --out $O/f2ext_sift1m_sequential_R10 > $O/f2ext_sift1m_sequential_R10.log 2>&1
}
case ${1:-} in 1) stream1;; 2) stream2;; esac
