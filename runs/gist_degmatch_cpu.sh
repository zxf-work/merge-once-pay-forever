#!/usr/bin/env bash
# GIST1M R=10 coverage pair (deg-48 base reference, sf0.20, p=0) with
# degree-matched evaluation (--match_deg: alpha re-prune of each round's merged graph, then prefix caps or a
# nearest-candidate top-up to each reference's mean out-degree) and stronger fresh references (deg 64 / ef_c 200).
while pgrep -u user -f "python [b]ench/driver/lifecycle_(del|ext)[.]py" > /dev/null; do sleep 60; done
cd ~/mvi_del; source ~/miniconda3/bin/activate mvi
O=results/A/cpu/del; L=$O/closure_search.log
r() { t=$1; shift
  if [ -s $O/$t.json ] && grep -q '"finished"' $O/$t.json; then echo "=== $(date "+%F %T") $t skip (finished)" >> $L; return; fi
  echo "=== $(date "+%F %T") $t" >> $L
  python bench/driver/lifecycle_del.py --src gist1m --n 1000000 --nq 1000 --threads 16 --machine cpu --del_frac 0 \
    --seed_frac 0.20 --data_root ~/mvi/data --R 10 --deg 48 --reach --match_deg --extra_refs 64:100,48:200,64:200 \
    --out $O/$t.json "$@" > $O/$t.log 2>&1
  rc=$?   # captured before the $(date) below
  echo "=== $(date "+%F %T") $t exit=$rc" >> $L; }
r gist_R10_dm_closure_cov0 --operators closure --cover 0 --tag_suffix _dm_cov0
r gist_R10_dm_cs_b8_cov1 --operators closure_search --prop_beam 8 --cover 1 --tag_suffix _dm_cov1_b8
echo "=== $(date "+%F %T") gist degmatch pair done" >> $L
