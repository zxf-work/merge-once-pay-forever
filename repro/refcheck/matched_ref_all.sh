#!/bin/bash
# Regenerate results/A/cpu/controls/matched_ref_{gist1m,sift1m,deep1m}.json.
# RNSM_DIR: RNSM run JSONs; RC: directory of the refcheck_build.py efc-sweep outputs.
set -u
cd "$(dirname "$0")/../.." || exit 1
R=results/A; RNSM_DIR=${RNSM_DIR:-$R/cpu/rnsm}; RC=${RC:-$R/cpu/controls/raw}
M="python3 repro/refcheck/matched_ref.py"
$M gist1m --cpu $R/cpu --gpu $R/gpu --cluster $R/cluster --rnsm $RNSM_DIR \
  --extra_refs $RC/gist1m_efc_sweep.json $RC/gist1m_efc_sweep_shuffled.json \
  --lifecycle "$R/cluster/f2_gist1m_sequential_R5_*.json" "$R/cluster/f2_gist1m_sequential_R10_*.json" \
              "$R/gpu/sweep/gist1m_M16_e*_del.json" "$R/cluster/sweep/gist1m_M16_e*_del.json" \
              "$R/gpu/sweep/gist1m_M16_e200_lucene_b*.json" "$R/gpu/e1b/gist1m_M16_e200_lucene_b*_s1?.json" \
  --out $R/cpu/controls/matched_ref_gist1m.json
$M sift1m --cpu $R/cpu --gpu $R/gpu --cluster $R/cluster --rnsm $RNSM_DIR \
  --extra_refs $RC/sift1m_efc_sweep.json $RC/sift1m_efc_sweep_shuffled.json \
  --lifecycle "$R/cpu/pc/pc_sift1m_seq_R5_*.json" "$R/gpu/sweep/sift1m_M16_e*_del.json" "$R/gpu/del/beam_sift1m_R*_b*.json" \
  --out $R/cpu/controls/matched_ref_sift1m.json
$M deep1m --cpu $R/cpu --cluster $R/cluster \
  --lifecycle "$R/cluster/f2_deep1m_sequential_R5_*.json" "$R/cluster/f2_deep1m_sequential_R10_*.json" \
              "$R/cpu/e1b/f2_deep1m_sequential_R*_s1?_*.json" \
  --out $R/cpu/controls/matched_ref_deep1m.json
