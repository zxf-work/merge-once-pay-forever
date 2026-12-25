#!/usr/bin/env bash
# Build the HNSW-Merger (HM, HM-port), FGIM and RNSM binaries that bench/driver/lifecycle_ext.py, oneshot.py and diag2.py call.
# Usage (from anywhere): bench/third_party_merge/tools/build_third_party.sh [SRC] [OUT]
#   SRC  sources fetched by third_party/fetch_third_party.sh   (default: <package>/third_party/src)
#   OUT  output directory for the binaries                    (default: <package>/third_party/build)
# Needs g++ with OpenMP (we used gcc 9.4 and 11.5) and cmake on PATH (pip install cmake). No environment activation.
# Produces
#   OUT/hm/builds            HM build_index.cpp, -O3 -march=native (cluster runs)
#   OUT/hm/builds_faithful   HM build_index.cpp, their Makefile flags (no -march=native; cpu runs; preferred by the drivers)
#   OUT/hm/exps              HM experiment.cpp (their driver, with patch 0001), -O3 -march=native
#   OUT/hm/hm_merge          our wrapper tools/hm_merge.cpp on the faithful HM tree (HM merge and HM-port)
#   OUT/hm/hm_export         tools/hm_export.cpp: HM index file -> stock hnswlib file + layer-0 CSR
#   OUT/hm_beam/hm_merge     hm_merge on the HNSWMerger_beam tree (patch 0002, MB_ES_BEAM0; Section 5 HM-port beam sweep)
#   OUT/fgim/src/libfgim.a   FGIM via their CMake as shipped (no CMAKE_BUILD_TYPE: their -Ofast stays effective)
#   OUT/fgim/fgim_bench      tools/fgim_bench.cpp (oneshot.py)
#   OUT/fgim/fgim_chain      tools/fgim_chain.cpp (lifecycle_ext.py fgim_mgraph)
#   OUT/rnsm/rnsm_merge      tools/rnsm_merge.cpp on hnsw-merge (lifecycle_ext.py rnsm, rnsm_ngm), -O3 -march=native
#   OUT/rnsm/theirs/         their CMake examples test_RGTM_merge, test_NGM_merge, test_hnsw_index, test_hnsw_search
#                            (CMAKE_BUILD_TYPE=Release: their flags + -O3 -DNDEBUG); not used by our drivers
# The drivers find OUT through $MVI_EXT_BUILD (default <package>/third_party/build).
set -euo pipefail
T="$(cd "$(dirname "$0")" && pwd)"                    # bench/third_party_merge/tools
PKG="$(cd "$T/../../.." && pwd)"
SRC="${1:-$PKG/third_party/src}"; OUT="${2:-$PKG/third_party/build}"
mkdir -p "$OUT"; SRC="$(cd "$SRC" && pwd)"; OUT="$(cd "$OUT" && pwd)"
HM="$SRC/HNSWMerger/HNSW-Merger"; HMB="$SRC/HNSWMerger_beam/HNSW-Merger"; FG="$SRC/pg-fast-merging"; RN="$SRC/hnsw-merge"
for d in "$HM" "$HMB" "$FG" "$RN"; do [ -d "$d" ] || { echo "missing $d: run third_party/fetch_third_party.sh first" >&2; exit 1; }; done
mkdir -p "$OUT/hm" "$OUT/hm_beam" "$OUT/fgim" "$OUT/rnsm"
CXX="${CXX:-g++}"
F="-Wno-write-strings -Wno-unused-result -Wno-format -O3 -fopenmp"
FGF="-std=c++17 -Ofast -march=native -msse4.2 -mavx2 -mfma -fopenmp -DNDEBUG -DHAVE_CXX0X"
echo "$CXX: $($CXX --version | head -1)"; echo "cmake: $(cmake --version | head -1)"
step() { local name=$1 log=$2; shift 2; if "$@" > "$log" 2>&1; then echo "$name ok"; else echo "$name FAILED (log $log)" >&2; tail -20 "$log" >&2; exit 1; fi; }

# HNSW-Merger (header-only; their Makefile flags are "$F" without -march=native)
cd "$HM"
step builds          "$OUT/hm/builds.log"          $CXX $F -march=native build_index.cpp -o "$OUT/hm/builds"
step builds_faithful "$OUT/hm/builds_faithful.log" $CXX $F build_index.cpp -o "$OUT/hm/builds_faithful"
step exps            "$OUT/hm/exps.log"            $CXX $F -march=native experiment.cpp -o "$OUT/hm/exps"
step hm_merge        "$OUT/hm/hm_merge.log"        $CXX $F -march=native -I "$HM" "$T/hm_merge.cpp" -o "$OUT/hm/hm_merge"
step hm_export       "$OUT/hm/hm_export.log"       $CXX -O3 -march=native -std=c++14 -fopenmp -I "$HM" "$T/hm_export.cpp" -o "$OUT/hm/hm_export"
step hm_beam/hm_merge "$OUT/hm_beam/hm_merge.log"  $CXX $F -march=native -I "$HMB" "$T/hm_merge.cpp" -o "$OUT/hm_beam/hm_merge"

# FGIM (their CMake as shipped, then our two drivers against libfgim.a with their flags)
step "fgim cmake"    "$OUT/fgim/cmake.log" cmake -S "$FG" -B "$OUT/fgim"
step "fgim make"     "$OUT/fgim/make.log"  make -C "$OUT/fgim" -j"${JOBS:-8}" fgim test_merge_from_raw
LIB="$OUT/fgim/src/libfgim.a"
step fgim_bench      "$OUT/fgim/fgim_bench.log" $CXX $FGF -I"$FG/src/include" -I"$FG/src" "$T/fgim_bench.cpp" "$LIB" -o "$OUT/fgim/fgim_bench"
step fgim_chain      "$OUT/fgim/fgim_chain.log" $CXX $FGF -I"$FG/src/include" -I"$FG/src" "$T/fgim_chain.cpp" "$LIB" -o "$OUT/fgim/fgim_chain"
# RNSM (header-only; tools/shim provides tbb/parallel_sort.h, see the shim header)
step rnsm_merge      "$OUT/rnsm/rnsm_merge.log" $CXX -O3 -march=native -fopenmp -std=c++17 -DNDEBUG -I "$T/shim" -I "$RN" \
                     "$T/rnsm_merge.cpp" -o "$OUT/rnsm/rnsm_merge"
step "rnsm cmake"    "$OUT/rnsm/cmake.log" cmake -S "$RN" -B "$OUT/rnsm/theirs" -DCMAKE_BUILD_TYPE=Release \
                     "-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG -I$T/shim"
step "rnsm make"     "$OUT/rnsm/make.log"  make -C "$OUT/rnsm/theirs" -j"${JOBS:-8}" test_RGTM_merge test_NGM_merge test_hnsw_index test_hnsw_search
ls -l "$OUT"/hm/{builds,builds_faithful,exps,hm_merge,hm_export} "$OUT/hm_beam/hm_merge" "$OUT"/fgim/{fgim_bench,fgim_chain} "$OUT/rnsm/rnsm_merge"
echo "third-party binaries ready under $OUT (export MVI_EXT_BUILD=$OUT if you used a non-default OUT)"
