#!/usr/bin/env bash
# coverage ablation (closure / closure_search with --cover), SIFT1M p=0 sf0.20, then resume the
# paused delete runs (runs/del_cpu.sh skips finished outputs). One heavy job at a time on cpu.
while pgrep -u user -f "python [b]ench/driver/lifecycle_(del|ext)[.]py" > /dev/null; do sleep 60; done
cd ~/mvi_del; source ~/miniconda3/bin/activate mvi
python -c "import sys; sys.path.insert(0,'bench/python'); import mergebench as mb; assert mb.has_closure_cover" || { echo "no cover build"; exit 4; }
O=results/A/cpu/del; L=$O/closure_search.log
r() { t=$1; shift
  if [ -s $O/$t.json ] && grep -q '"finished"' $O/$t.json; then echo "=== $(date "+%F %T") $t skip (finished)" >> $L; return; fi
  echo "=== $(date "+%F %T") $t" >> $L
  python bench/driver/lifecycle_del.py --src sift1m --n 1000000 --nq 1000 --threads 16 --machine cpu --del_frac 0 \
    --seed_frac 0.20 --out $O/$t.json "$@" > $O/$t.log 2>&1
  rc=$?   # captured before the $(date) below
  echo "=== $(date "+%F %T") $t exit=$rc" >> $L; }
for R in 5 10; do
  r cov1_sift1m_R${R}_closure --R $R --operators closure --cover 1 --tag_suffix _cov1
  r cov1_sift1m_R${R}_cs_b8 --R $R --operators closure_search --prop_beam 8 --cover 1 --tag_suffix _cov1_b8
  r cov1_sift1m_R${R}_cs_b32 --R $R --operators closure_search --prop_beam 32 --cover 1 --tag_suffix _cov1_b32
done
r cov2_sift1m_R5_cs_b32 --R 5 --operators closure_search --prop_beam 32 --cover 2 --tag_suffix _cov2_b32
echo "=== $(date "+%F %T") cover ablation done; resuming the delete runs" >> $L
bash runs/del_cpu.sh sift1m 1000000 >> $O/campaign_sift1m.log 2>&1
