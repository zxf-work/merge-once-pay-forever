#!/usr/bin/env bash
# cuVS CAGRA runs on the GPU server (one run at a time; skips finished outputs).
# Usage: nohup bench/gpu/cagra_gpu.sh > results/A/gpu/cagra/campaign.log 2>&1 &
set -u
cd "$(dirname "$0")/../.."
# run inside the Python environment with the cuVS wheels (README, Quick start step 2)
source bench/gpu/env_gpu.sh
OUT=results/A/gpu/cagra; mkdir -p $OUT
run() {   # src n R
  local f=$OUT/cagra_$1_n$2_R$3_deg64.json
  if ! python -c "import sys; sys.path.insert(0,'.'); from bench.driver import datasets as d; d.load('$1', 10, 1, data_root='data', with_gt=False)" > /dev/null 2>&1; then
    echo "=== $(date '+%F %T') $1 R$3 exit=3 MISSING OR UNREADABLE DATASET ($1 under data/)"; return 3; fi
  if [ -f "$f" ] && grep -q '"finished"' "$f"; then echo "skip $1 R$3"; return; fi
  echo "=== $(date '+%F %T') $1 n=$2 R=$3"
  python bench/gpu/cagra_lifecycle.py --src $1 --n $2 --R $3 --out "$f" > ${f%.json}.log 2>&1
  rc=$?   # capture first: a $(date) in the echo would reset $?
  echo "=== $(date '+%F %T') $1 R$3 exit=$rc $(tail -1 ${f%.json}.log)"
}
run sift1m 1000000 5
run sift1m 1000000 10
run gist1m 1000000 5
run gist1m 1000000 10
echo "=== $(date '+%F %T') campaign done"
