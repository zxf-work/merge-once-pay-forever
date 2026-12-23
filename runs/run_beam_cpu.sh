#!/usr/bin/env bash
# Beam study on cpu: HNSW-Merger ES port with the layer-0 primary beam at its default (control) and 48;
# then closure seed-fraction points (mergebench ~/mvi_del). Waits for a running delete job to finish first.
while pgrep -u user -f "[l]ifecycle_del[.]py.*upd_same" > /dev/null; do sleep 60; done
source ~/miniconda3/bin/activate mvi
L=~/mvi_ext/runs/beam/beam.log
for R in 5 10; do for b in default 48; do
  echo "=== $(date "+%F %T") es sift1m R$R beam=$b" >> $L
  if [ $b = default ]; then unset MB_ES_BEAM0; else export MB_ES_BEAM0=$b; fi
  MB_ROOT=~/mvi_m2 python ~/mvi_ext/tools/lifecycle_ext.py --src sift1m --n 1000000 --R $R --threads 16 --operators hm_es \
    --data_root ~/mvi/data --hm_merge ~/mvi_ext/build/hm_beam/hm_merge --run_dir ~/mvi_ext/runs/beam/run_sift1m_R${R}_b$b \
    --out ~/mvi_ext/runs/beam/out/beam_sift1m_R${R}_b$b --machine cpu > ~/mvi_ext/runs/beam/beam_sift1m_R${R}_b$b.log 2>&1
  rc=$?   # capture first: a $(date) in the echo would reset $?
  echo "=== $(date "+%F %T") es sift1m R$R beam=$b exit=$rc" >> $L
done; done
unset MB_ES_BEAM0
cd ~/mvi_del
for R in 5 10; do for sf in 0.02 0.05 0.10 0.20; do
  echo "=== $(date "+%F %T") closure sift1m R$R seed_frac=$sf" >> $L
  python bench/driver/lifecycle_del.py --src sift1m --n 1000000 --nq 1000 --threads 16 --machine cpu --R $R --del_frac 0 \
    --operators closure --seed_frac $sf --tag_suffix _sf$sf --out results/A/cpu/del/beam_closure_sift1m_R${R}_sf$sf.json \
    > results/A/cpu/del/beam_closure_sift1m_R${R}_sf$sf.log 2>&1
  rc=$?   # capture first: a $(date) in the echo would reset $?
  echo "=== $(date "+%F %T") closure R$R sf=$sf exit=$rc" >> $L
done; done
echo "=== $(date "+%F %T") beam cpu done" >> $L
