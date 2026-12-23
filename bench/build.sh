#!/usr/bin/env bash
# Out-of-tree build of the mergebench extension into bench/build/, then install the .so into
# bench/python/mergebench/. Usage: bench/build.sh [extra cmake args, e.g. -DMB_NATIVE=OFF]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY="$(command -v python3)"; fi
fi
CMAKE="${CMAKE:-}"
if [ -z "$CMAKE" ]; then
  PYBIN="$(dirname "$PY")"
  if [ -x "$PYBIN/cmake" ]; then CMAKE="$PYBIN/cmake"; else CMAKE="$(command -v cmake)"; fi
fi
GEN=()
if command -v ninja >/dev/null 2>&1 || [ -x "$(dirname "$PY")/ninja" ]; then
  export PATH="$(dirname "$PY"):$PATH"
  GEN=(-G Ninja)
fi
PYBIND_DIR="$("$PY" -m pybind11 --cmakedir)"
BUILD_DIR="${BUILD_DIR:-$HERE/build}"   # e.g. BUILD_DIR=bench/build_phases bench/build.sh -DMB_PHASES=ON
mkdir -p "$BUILD_DIR"
"$CMAKE" -S "$HERE" -B "$BUILD_DIR" "${GEN[@]}" -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$PY" -Dpybind11_DIR="$PYBIND_DIR" "$@"
"$CMAKE" --build "$BUILD_DIR" -j
"$CMAKE" --install "$BUILD_DIR" >/dev/null
INST="$(grep '^MB_INSTALL_DIR' "$BUILD_DIR/CMakeCache.txt" | cut -d= -f2-)"
INST="${INST:-$HERE/python/mergebench}"
echo "installed: $(ls "$INST"/_core*)"
"$PY" -c "import sys; sys.path.insert(0, '$(dirname "$INST")'); import mergebench as m; print('import ok; has_openmp =', m.has_openmp, '; phases_compiled =', getattr(m, 'phases_compiled', None))"
