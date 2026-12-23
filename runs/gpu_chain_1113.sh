#!/usr/bin/env bash
# 2026-11-13 on gpu: check of the GIST1M hnsw_insert delete erosion (C6.5), then CAGRA BigANN at 5M.
# One process at a time; skips finished outputs.
#   b1: GIST1M R5 p20 uniform, hnsw_insert only, hnswlib ef_c 200 (reference also ef_c 200), 24 threads
#   b2: GIST1M R5 p20 uniform, hnsw_insert only, ef_c 100, 1 thread (is the concurrent replace_deleted path the cause?)
#   c : cuVS CAGRA bigann10m prefix n=5M, R=5 (existing code; 10M does not fit the 24 GB GPU in fp32)
# Usage: setsid nohup bash ~/mvi_sweep/runs/gpu_chain_1113.sh > ~/mvi_sweep/results/A/gpu/chain_1113.log 2>&1 < /dev/null &
set -u
source ~/miniconda3/bin/activate mvi
cd ~/mvi_sweep
OUT=results/A/gpu/del; mkdir -p $OUT
del() {  # tag args...
  local tag=$1; shift; local f=$OUT/del_gist1m_R5_p20_uniform_${tag}.json
  if [ -f "$f" ] && grep -q '"finished"' "$f"; then echo "skip $tag"; return; fi
  echo "=== $(date '+%F %T') $tag"
  python bench/driver/lifecycle_del.py --src gist1m --n 1000000 --nq 1000 --machine gpu --data_root data --R 5 \
    --del_frac 0.2 --pattern uniform --operators hnsw_insert --tag_suffix "_$tag" --out "$f" "$@" > "${f%.json}.log" 2>&1
  local rc=$?
  echo "=== $(date '+%F %T') $tag exit=$rc $(tail -1 "${f%.json}.log")"
}
del hi_efc200 --threads 24 --hnsw_efc 200
del hi_t1 --threads 1
cd ~/mvi_gpu
source bench/gpu/env_gpu.sh
f=results/A/gpu/cagra/cagra_bigann10m_n5000000_R5_deg64.json
if [ -f "$f" ] && grep -q '"finished"' "$f"; then echo "skip cagra 5M"; else
  echo "=== $(date '+%F %T') cagra bigann10m n=5000000 R=5"
  python bench/gpu/cagra_lifecycle.py --src bigann10m --n 5000000 --R 5 --out "$f" > "${f%.json}.log" 2>&1
  rc=$?; echo "=== $(date '+%F %T') cagra 5M exit=$rc $(tail -1 "${f%.json}.log")"
fi
echo "=== $(date '+%F %T') chain done"
