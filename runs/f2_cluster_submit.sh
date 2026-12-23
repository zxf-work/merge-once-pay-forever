#!/bin/bash
# Submit the F2 array on cluster (run from ~/mvi on the login node).
#   bash runs/f2_cluster_submit.sh [--dry-run] [extra sbatch args, e.g. --array=0-3 or --exclusive]
# Array size = grid size of f2_cluster.sbatch (gist1m, glove100, deep1m x R x schedule).
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DRY=0
if [[ "${1:-}" == "--dry-run" ]]; then DRY=1; shift; fi
COUNT=$(bash "$HERE/f2_cluster.sbatch" --count)
ARRAY="--array=0-$((COUNT-1))%4"
for a in "$@"; do [[ $a == --array=* ]] && ARRAY=""; done
CMD=(sbatch $ARRAY "$@" "$HERE/f2_cluster.sbatch")
echo "grid size: $COUNT tasks"
[[ $DRY == 1 ]] && bash "$HERE/f2_cluster.sbatch" --list
echo "${CMD[*]}"
[[ $DRY == 1 ]] && exit 0
mkdir -p ${SHARED_ROOT}/logs
"${CMD[@]}"
