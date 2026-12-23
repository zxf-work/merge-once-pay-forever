#!/usr/bin/env bash
# GIST1M R=10 repeat of the decisive coverage pair (default closure vs closure_search
# cover=1 b=8, sf0.20), run between the delete runs, which are then restarted (del_cpu.sh skips finished outputs).
while pgrep -u user -f "python [b]ench/driver/lifecycle_(del|ext)[.]py" > /dev/null; do sleep 60; done
cd ~/mvi_del; source ~/miniconda3/bin/activate mvi
O=results/A/cpu/del; L=$O/closure_search.log
python -c "import sys; sys.path.insert(0,'bench/python'); from bench.driver import datasets; datasets.load('gist1m', 10, 1, data_root='$HOME/mvi/data', with_gt=False)" \
  || { echo "=== $(date "+%F %T") MISSING DATASET gist1m" >> $L; exit 3; }
r() { t=$1; shift
  if [ -s $O/$t.json ] && grep -q '"finished"' $O/$t.json; then echo "=== $(date "+%F %T") $t skip (finished)" >> $L; return; fi
  echo "=== $(date "+%F %T") $t" >> $L
  python bench/driver/lifecycle_del.py --src gist1m --n 1000000 --nq 1000 --threads 16 --machine cpu --del_frac 0 \
    --seed_frac 0.20 --data_root ~/mvi/data --out $O/$t.json "$@" > $O/$t.log 2>&1
  rc=$?   # captured before the $(date) below
  echo "=== $(date "+%F %T") $t exit=$rc" >> $L; }
r gist_R10_closure_cov0 --R 10 --operators closure --cover 0 --tag_suffix _cov0
r gist_R10_cs_b8_cov1 --R 10 --operators closure_search --prop_beam 8 --cover 1 --tag_suffix _cov1_b8
echo "=== $(date "+%F %T") gist pair done; restarting the delete runs" >> $L
bash runs/del_cpu.sh sift1m 1000000 >> $O/campaign_sift1m.log 2>&1
