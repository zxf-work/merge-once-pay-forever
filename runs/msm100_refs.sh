#!/bin/bash
# MS MARCO-100M: hnswlib references rebuilt in shuffled (and, at merge 5, dataset) insertion order over the live sets of
# the published hnsw_insert / hnsw_separate runs (sequential R=5), at merges 2 and 5. The merged graphs are not rebuilt:
# their per-merge costs are read from the run JSONs. Runs inside big_cluster.sbatch as CMD (DATA_ROOT, OUT set there):
#   bash runs/big_submit.sh --dataset msmarco100m --time 09:00:00 --sync 1800 --cmd 'bash $CODE_DIR/runs/msm100_refs.sh'
# Then: python3 repro/refcheck/make_ref_shuffled.py $OUT/msm100_refs/msm100_refs_raw.json \
#   results/A/cluster/msmarco100m/big_msmarco100m_sequential_R5_{hnsw_insert,hnsw_separate}.json results/A/cluster/msmarco100m
set -uo pipefail
cd "$CODE_DIR" || exit 1
D=$DATA_ROOT/msmarco100m; O=$OUT/msm100_refs; IN=${RUNS_IN:-$CODE_DIR/results/A/cluster/msmarco100m}; mkdir -p "$O"
md5sum "$D/query.fbin" "$D/base.f16bin.meta.json" > "$O/inputs.md5" 2>&1
cp -f "$D/base.f16bin.meta.json" "$O/" 2>/dev/null
common=(--base "$D/base.f16bin" --queries "$D/query.fbin" --threads 64 --rounds 2,5 --sorted_reps 5:1 --shuffled_reps 2:2,5:2
        --shuffle_seed 12345 --raw "$O/msm100_refs_raw.json")
python repro/refcheck/refcheck_inshnsw.py --run "$IN/big_msmarco100m_sequential_R5_hnsw_insert.json" --check_medoid \
  "${common[@]}" --out "$O/refcheck_msmarco100m_hnsw_insert.json" > "$O/hnsw_insert.log" 2>&1 || { echo "insert step rc=$?"; exit 1; }
python repro/refcheck/refcheck_inshnsw.py --run "$IN/big_msmarco100m_sequential_R5_hnsw_separate.json" \
  "${common[@]}" --out "$O/refcheck_msmarco100m_hnsw_separate.json" > "$O/hnsw_separate.log" 2>&1 || { echo "separate step rc=$?"; exit 1; }
echo "msm100_refs done"
