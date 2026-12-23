#!/usr/bin/env bash
# The GIST1M R=10 coverage pair against a non-stranding reference.
# deg 48 for operators and flat rebuild alike (R=48 removes most GIST stranding, see bench/README.md), then the deg-32 pair again
# with --reach (stranded / unreachable counts per round for the fresh reference and the merged graphs).
# Runs between the delete runs and restarts them afterwards (del_cpu.sh skips finished outputs).
while pgrep -u user -f "python [b]ench/driver/lifecycle_(del|ext)[.]py" > /dev/null; do sleep 60; done
cd ~/mvi_del; source ~/miniconda3/bin/activate mvi
O=results/A/cpu/del; L=$O/closure_search.log
r() { t=$1; shift
  if [ -s $O/$t.json ] && grep -q '"finished"' $O/$t.json; then echo "=== $(date "+%F %T") $t skip (finished)" >> $L; return; fi
  echo "=== $(date "+%F %T") $t" >> $L
  python bench/driver/lifecycle_del.py --src gist1m --n 1000000 --nq 1000 --threads 16 --machine cpu --del_frac 0 \
    --seed_frac 0.20 --R 10 --reach --data_root ~/mvi/data --out $O/$t.json "$@" > $O/$t.log 2>&1
  rc=$?   # captured before the $(date) below
  echo "=== $(date "+%F %T") $t exit=$rc" >> $L; }
r gist_R10_d48_closure_cov0 --deg 48 --operators closure --cover 0 --tag_suffix _d48_cov0
r gist_R10_d48_cs_b8_cov1   --deg 48 --operators closure_search --prop_beam 8 --cover 1 --tag_suffix _d48_cov1_b8
r gist_R10_d32r_closure_cov0 --deg 32 --operators closure --cover 0 --tag_suffix _d32r_cov0
r gist_R10_d32r_cs_b8_cov1   --deg 32 --operators closure_search --prop_beam 8 --cover 1 --tag_suffix _d32r_cov1_b8
echo "=== $(date "+%F %T") gist reach pair done; restarting the delete runs" >> $L
bash runs/del_cpu.sh sift1m 1000000 >> $O/campaign_sift1m.log 2>&1
