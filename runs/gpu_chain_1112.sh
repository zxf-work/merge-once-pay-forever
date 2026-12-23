#!/usr/bin/env bash
# Two groups of runs on gpu (2026-11-12), strictly one after another (one heavy job at a time):
#   (2) cuVS CAGRA (installed wheel, ~/mvi_gpu): GIST1M R=5, GIST1M R=10, BigANN-10M R=5  (skips finished outputs)
#   (3) C6 on GIST1M (~/mvi_sweep, 24 threads): R5 p20 uniform, p20 clustered, p10 uniform, p30 uniform, p20 uniform upd_perturbed
# Usage: setsid nohup bash ~/mvi_sweep/runs/gpu_chain_1112.sh > ~/mvi_sweep/results/A/gpu/chain_1112.log 2>&1 < /dev/null &
set -u
cd ~/mvi_gpu
source ~/miniconda3/bin/activate mvi
source bench/gpu/env_gpu.sh
OUT=results/A/gpu/cagra
cagra() {  # src n R
  local f=$OUT/cagra_$1_n$2_R$3_deg64.json
  if [ -f "$f" ] && grep -q '"finished"' "$f"; then echo "skip cagra $1 R$3"; return; fi
  echo "=== $(date '+%F %T') cagra $1 n=$2 R=$3"
  python bench/gpu/cagra_lifecycle.py --src "$1" --n "$2" --R "$3" --out "$f" > "${f%.json}.log" 2>&1
  local rc=$?
  echo "=== $(date '+%F %T') cagra $1 R$3 exit=$rc $(tail -1 "${f%.json}.log")"
}
cagra gist1m 1000000 5
cagra gist1m 1000000 10
cagra bigann10m 10000000 5
cd ~/mvi_sweep
bash runs/c6_queue.sh gist1m 1000000 float32 24 gpu data results/A/gpu/del \
  R5_p20_uniform R5_p20_clustered R5_p10_uniform R5_p30_uniform R5_p20_uniform_upd_perturbed
echo "=== $(date '+%F %T') chain done"
