#!/usr/bin/env bash
# after cagra_gpu.sh has finished: re-run SIFT1M R=5 with the verifying cagra_chain (integrity check of the index data)
cd "$(dirname "$0")/../.."
while ! grep -q "campaign done" results/A/gpu/cagra/campaign.log; do sleep 60; done
# run inside the Python environment with the cuVS wheels
source bench/gpu/env_gpu.sh
python bench/gpu/cagra_lifecycle.py --src sift1m --n 1000000 --R 5 --work results/A/gpu/cagra/work_verify1m \
  --out results/A/gpu/cagra/cagra_sift1m_n1000000_R5_deg64_verify.json > results/A/gpu/cagra/cagra_sift1m_n1000000_R5_deg64_verify.log 2>&1
rc=$?   # capture first: a $(date) in the echo would reset $?
echo "verify done exit=$rc" >> results/A/gpu/cagra/campaign.log
