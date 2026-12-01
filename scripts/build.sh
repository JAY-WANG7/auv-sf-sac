#!/usr/bin/env bash
# Build the head-less Stonefish <-> Python bridge (pybind11 extension).
#
#   ./scripts/build.sh              # build into auv_sf_sac/_sf_gym*.so
#   PYTHON=/path/to/python ./scripts/build.sh
#   STONEFISH_DIR=~/stonefish ./scripts/build.sh
#
# Requirements
#   * a Stonefish build tree with libStonefish.so and generated headers
#     (default: $HOME/stonefish/build)
#   * pybind11 headers (python -m pybind11 --includes, or /usr/include/pybind11)
#   * the same C++ standard / precision flags the library itself was built with:
#     gnu++17, BT_USE_DOUBLE_PRECISION, BT_EULER_DEFAULT_ZYX
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SF_DIR="${STONEFISH_DIR:-$HOME/stonefish}"
SF_BUILD="${STONEFISH_BUILD:-$SF_DIR/build}"
PY="${PYTHON:-python3}"
CXX="${CXX:-/usr/bin/c++}"

if [[ ! -f "$SF_BUILD/libStonefish.so" ]]; then
  echo "error: $SF_BUILD/libStonefish.so not found (build Stonefish first)" >&2
  exit 1
fi

PY_INC="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"
PY_SUF="$("$PY" -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
PYBIND_INC="$("$PY" -m pybind11 --includes 2>/dev/null || true)"
if [[ -z "$PYBIND_INC" ]]; then
  PYBIND_INC="-I/usr/include"          # distro/pip-installed pybind11
fi

# Include / lib dirs of the interpreter environment (Stonefish was linked
# against these if it was built inside a conda env, e.g. SDL2 + freetype).
PY_PREFIX="$("$PY" -c 'import sys; print(sys.prefix)')"
CONDA_INC=()
if [[ -d "$PY_PREFIX/include/SDL2" ]]; then
  CONDA_INC+=("-isystem" "$PY_PREFIX/include" "-isystem" "$PY_PREFIX/include/SDL2")
fi

OUT="$HERE/auv_sf_sac/_sf_gym$PY_SUF"

echo "Stonefish : $SF_BUILD"
echo "Python    : $PY ($PY_INC)"
echo "Output    : $OUT"

set -x
"$CXX" -O3 -fPIC -shared -std=gnu++17 \
  -DBT_USE_DOUBLE_PRECISION -DBT_EULER_DEFAULT_ZYX \
  -I"$SF_BUILD" -I"$SF_DIR/Library/include" -I"$SF_DIR/3rdparty" \
  -I/usr/include/freetype2 \
  "${CONDA_INC[@]}" \
  -I"$PY_INC" $PYBIND_INC \
  "$HERE/cpp/sf_gym.cpp" \
  -o "$OUT" \
  -L"$SF_BUILD" -lStonefish \
  -Wl,-rpath,"$SF_BUILD" -Wl,-rpath,"$PY_PREFIX/lib"
set +x

echo "built: $OUT"
