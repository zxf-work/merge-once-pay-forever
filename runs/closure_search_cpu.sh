#!/usr/bin/env bash
# equal-budget test, searched vs propagated candidates (closure_search vs closure), SIFT1M p=0.
# Runs in ~/mvi_del after the GIST ES beam runs on cpu end (one heavy job per machine).
while pgrep -u user -f "[r]un_beam_gist_cpu[.]sh" > /dev/null || pgrep -u user -f "[l]ifecycle_(del|ext)[.]py" > /dev/null; do sleep 60; done
cd ~/mvi_del; source ~/miniconda3/bin/activate mvi
python -c "import sys; sys.path.insert(0,'bench/python'); import mergebench as mb; assert mb.has_closure_search" || { echo "no closure_search build"; exit 4; }
O=results/A/cpu/del; L=$O/closure_search.log
r() { t=$1; shift
  if [ -s $O/$t.json ] && grep -q '"finished"' $O/$t.json; then echo "=== $(date "+%F %T") $t skip (finished)" >> $L; return; fi
  echo "=== $(date "+%F %T") $t" >> $L
  python bench/driver/lifecycle_del.py --src sift1m --n 1000000 --nq 1000 --threads 16 --machine cpu --del_frac 0 \
    --seed_frac 0.20 --out $O/$t.json "$@" > $O/$t.log 2>&1
  rc=$?   # captured before the $(date) below
  echo "=== $(date "+%F %T") $t exit=$rc" >> $L; }
# regression: closure through the new build must reproduce beam_closure_sift1m_R5_sf0.20.json's merge dcs exactly
r cs_regress_closure_R5_sf0.20 --R 5 --operators closure --tag_suffix _regress
for R in 10 5; do for b in 4 8 16; do
  r cs_sift1m_R${R}_sf0.20_b$b --R $R --operators closure_search --prop_beam $b --tag_suffix _cs_b$b
done; done
echo "=== $(date "+%F %T") closure_search cpu done" >> $L
