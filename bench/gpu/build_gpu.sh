#!/usr/bin/env bash
# Build cagra_chain against the installed cuvs-cu12 26.10 wheel; run it inside the Python environment that has the wheels
# (PYTHON=... to pick the interpreter); source env_gpu.sh to run.
set -euo pipefail
# CUDA runtime: bench/gpu/shim/cuda_runtime.h declarations (no toolkit headers on gpu), wheel's libcudart.so.12
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
SP=$("$PY" -c "import site;print(site.getsitepackages()[0])")
g++ -O2 -std=c++17 -I"$HERE/shim" -I"$SP/libcuvs/include" \
  "$HERE/cagra_chain.cpp" -o "$HERE/cagra_chain" \
  -L"$SP/libcuvs/lib64" -lcuvs_c -L"$SP/nvidia/cuda_runtime/lib" -l:libcudart.so.12 \
  -Wl,-rpath,"$SP/libcuvs/lib64:$SP/nvidia/cuda_runtime/lib" -Wl,--allow-shlib-undefined
LIBS=$(find "$SP" -name "*.so*" -path "*lib*" -printf '%h\n' | sort -u | tr '\n' ':')
echo "export LD_LIBRARY_PATH=$LIBS${CONDA_PREFIX:+$CONDA_PREFIX/lib:}\${LD_LIBRARY_PATH:-}" > "$HERE/env_gpu.sh"
echo built "$HERE/cagra_chain"
