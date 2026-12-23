#!/usr/bin/env bash
L=~/mvi_ext/runs/beam/beam.log
while ! grep -q "beam cpu done" $L 2>/dev/null; do sleep 60; done
source ~/miniconda3/bin/activate mvi
for b in default 48; do
  echo "=== $(date "+%F %T") es gist1m R5 beam=$b" >> $L
  if [ $b = default ]; then unset MB_ES_BEAM0; else export MB_ES_BEAM0=$b; fi
  MB_ROOT=~/mvi_m2 python ~/mvi_ext/tools/lifecycle_ext.py --src gist1m --n 1000000 --R 5 --threads 16 --operators hm_es \
    --data_root ~/mvi/data --hm_merge ~/mvi_ext/build/hm_beam/hm_merge --run_dir ~/mvi_ext/runs/beam/run_gist1m_R5_b$b \
    --out ~/mvi_ext/runs/beam/out/beam_gist1m_R5_b$b --machine cpu > ~/mvi_ext/runs/beam/beam_gist1m_R5_b$b.log 2>&1
  rc=$?   # capture first: a $(date) in the echo would reset $?
  echo "=== $(date "+%F %T") es gist1m R5 beam=$b exit=$rc" >> $L
done
echo "=== $(date "+%F %T") beam gist cpu done" >> $L
