#!/bin/bash
# Follow-up jobs on the CPU workstation, started after the main queue rnsm_cpu.sh (PID given as $1) has exited; one job at a time.
#  1. Authors'-settings runs: rnsm at SIFT1M R=5 and R=10, seed 11, leaves + merge at M=25, ef_c = sub_ef = 200,
#     G40 L10 S3 ET0 ratio 1.0, acc_first; fresh reference hnswlib M25 efc200 (own run dirs).
#  2. Builder controls: leaf 0 of the R=5 sequential history (seed 11, 166,667 vectors) built by HM's `builds`, FGIM's
#     fgim_chain rebuild and the RNSM code's builder vs stock hnswlib (M16 efc100), sift1m and gist1m
#     -> ~/mvi_rnsm/res/controls/leafctl_{ds}_{hm,fgim,rnsm}.json
#  3. Reference insertion-order checks (repro/refcheck/refcheck_build.py): MS MARCO shard s00 first 1M rows, hnswlib
#     reference sorted vs shuffled (rounds 4, 5; 2 repeats); FGIM's own reference (fgim_chain rebuild) leaf-blocked vs
#     shuffled, every round, gist1m then sift1m -> ~/mvi_rnsm/refcheck/{msmarco_s00_1m,fgim_ref_gist1m,fgim_ref_sift1m}.json
#     (the FGIM step did not complete: fgim_chain rebuild aborted, so no refcheck_fgim_*.json is released)
#  4. Release layout of all reference-order checks (repro/refcheck/refcheck_export.py)
#     -> ~/mvi_rnsm/artifact/results/A/cpu/controls/refcheck_*.json
# Code as rnsm_cpu.sh (~/mvi_rnsm/artifact, md5s in ~/mvi_rnsm/PINNED.md5); HM / FGIM binaries from ~/mvi_ext/build.
# Usage: nohup bash ~/mvi_rnsm/rnsm_cpu_extra.sh <main queue PID> > ~/mvi_rnsm/res/rnsm_cpu_extra.out 2>&1 &
set -uo pipefail
MAIN=${1:?main queue PID}
log() { echo "$(date '+%F %T') $*"; }
log "waiting for PID $MAIN"
while kill -0 "$MAIN" 2>/dev/null; do sleep 600; done
log "main queue gone; starting"
cd ~/mvi_rnsm/artifact || exit 1
source ~/miniconda3/bin/activate mvi
export OMP_NUM_THREADS=8
D=$HOME/mvi/data; O=$HOME/mvi_rnsm/res/rnsm; C=$HOME/mvi_rnsm/res/controls; PQ=$O/pq; RD=$HOME/mvi_rnsm/runs
W=$HOME/mvi_rnsm/build/rnsm/rnsm_merge; EXTB=$HOME/mvi_ext/build
mkdir -p $O $PQ $RD $C
for R in 5 10; do
  stem=f2ext_sift1m_sequential_R${R}_paperM25efc200
  if [[ -s $O/${stem}_rnsm.json ]]; then log "skip $stem"; continue; fi
  log "start $stem load=$(cut -d' ' -f1-3 /proc/loadavg)"
  MVI_EXT_BUILD=$HOME/mvi_rnsm/build python bench/driver/lifecycle_ext.py --src sift1m --n 1000000 --nq 1000 --R $R \
    --operators rnsm --threads 8 --hnsw_M 25 --hnsw_efc 200 --rnsm_global_ef 40 --rnsm_local_ef 10 --rnsm_self_ef 3 \
    --rnsm_et 0 --rnsm_ratio 1.0 --rnsm_direction acc_first --data_root $D --rnsm_merge $W --per_query $PQ --time_curve \
    --run_dir $RD/sift1m_R${R}_s11_paperM25efc200 --out $O/$stem --machine cpu > $O/$stem.log 2>&1
  log "done $stem rc=$?"
done
for ds in sift1m gist1m; do for b in hm fgim rnsm; do
  out=$C/leafctl_${ds}_$b.json
  if [[ -s $out ]]; then log "skip $out"; continue; fi
  bin=""; [[ $b == rnsm ]] && bin="--bin $W"
  log "start control $ds $b"
  MVI_EXT_BUILD=$EXTB python bench/third_party_merge/tools/leaf_control.py --builder $b --src $ds --n 1000000 --R 5 --leaf 0 \
    --threads 8 --data_root $D $bin --work $HOME/mvi_rnsm/runs/controls/${ds}_$b --out $out > ${out%.json}.log 2>&1
  log "done control $ds $b rc=$?"
done; done
RC=$HOME/mvi_rnsm/refcheck; CT=$HOME/mvi_rnsm/artifact/results/A/cpu/controls; mkdir -p $RC $CT
log "start refcheck msmarco load=$(cut -d' ' -f1-3 /proc/loadavg)"
python repro/refcheck/refcheck_build.py hnsw --src msmarco_s00 --reps 2 --threads 8 --data_root $D \
  --out $RC/msmarco_s00_1m.json > $RC/msmarco_s00_1m.log 2>&1
log "done refcheck msmarco rc=$?"
for ds in gist1m sift1m; do
  log "start refcheck fgim $ds load=$(cut -d' ' -f1-3 /proc/loadavg)"
  python repro/refcheck/refcheck_build.py fgim --src $ds --threads 8 --fgim_chain $EXTB/fgim/fgim_chain --data_root $D \
    --out $RC/fgim_ref_$ds.json > $RC/fgim_ref_$ds.log 2>&1
  log "done refcheck fgim $ds rc=$?"
done
X=repro/refcheck/refcheck_export.py
python $X $RC/msmarco_s00_1m.json $CT/refcheck_msmarco.json; log "export msmarco rc=$?"
for ds in gist1m sift1m; do
  python $X $RC/fgim_ref_$ds.json $CT/refcheck_fgim_$ds.json --merged results/A/cpu/f2ext/f2ext_${ds}_sequential_R5_fgim_mgraph.json
  log "export fgim $ds rc=$?"
done
log "rnsm_cpu_extra done"
