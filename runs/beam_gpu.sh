#!/usr/bin/env bash
# lucene_rule join-beam sweep (SIFT1M p=0, R=5 and R=10), serial-seeding check, then GIST1M R=5.
cd ~/mvi_del2; source ~/miniconda3/bin/activate mvi
until python -c "import sys; sys.path.insert(0,\"bench/python\"); import mergebench as mb; assert mb.has_lucene_join_ef" 2>/dev/null && ! pgrep -u user -f "[l]ifecycle_del[.]py" >/dev/null; do sleep 30; done
O=results/A/gpu/del; L=$O/beam.log
r() { t=$1; shift; echo "=== $(date "+%F %T") $t" >> $L; python bench/driver/lifecycle_del.py --nq 1000 --threads 16 --machine gpu --del_frac 0 --operators lucene_rule --tag_suffix _$t --out $O/beam_$t.json "$@" > $O/beam_$t.log 2>&1; rc=$?; echo "=== $(date "+%F %T") $t exit=$rc" >> $L; }   # rc captured before $(date)
for R in 5 10; do for b in 5 10 16 24 32 48 96; do r sift1m_R${R}_b$b --src sift1m --n 1000000 --R $R --lucene_join_ef $b; done; done
r sift1m_R10_b48_serial --src sift1m --n 1000000 --R 10 --lucene_join_ef 48 --lucene_threads 1
r sift1m_R10_b10_serial --src sift1m --n 1000000 --R 10 --lucene_join_ef 10 --lucene_threads 1
while [ ! -s ~/mvi/data/gist1m/gist/gist_base.fvecs ] || [ -e ~/mvi/data/gist1m/gist/gist_base.fvecs.part ]; do sleep 60; done
for b in 5 10 16 24 32 48 96; do r gist1m_R5_b$b --src gist1m --n 1000000 --R 5 --lucene_join_ef $b; done
echo "=== $(date "+%F %T") beam gpu done" >> $L
