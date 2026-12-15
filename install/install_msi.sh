#!/usr/bin/env bash
# Install the spatial lipidomics code bank's Python environment.
#
#   bash install/install_msi.sh                       # -> $COPILOT_HOME/envs/msi (or ./envs/msi)
#   bash install/install_msi.sh /path/to/env          # somewhere else
#   PYTHON=/path/to/python3.13 bash install/install_msi.sh   # use this Python
#   MSI_SKIP_REFERENCES=1 bash install/install_msi.sh         # do not download the reference data now
#
# After the packages, it downloads the reference data once for the server (scripts/setup_references.py
# --all): LIPID MAPS, SwissLipids, HMDB (if its site allows it) and the Allen mouse brain atlas, into
# $COPILOT_HOME/cache/msi. A database that cannot be downloaded is reported, and the install still
# finishes; the code bank runs without it.
#
# The tested packages (requirements.txt) need Python 3.13. If the machine has no Python 3.13,
# the script downloads uv (a single program, from GitHub) into <envs>/.tools and lets it fetch a
# Python 3.13 into <envs>/.python. Nothing needs root and the system Python is not touched.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ENV="${1:-${COPILOT_HOME:-$HERE}/envs/msi}"
ENVS_DIR="$(dirname "$ENV")"
NEED="3.13"

ok_python() {  # prints the path if it is Python >= 3.13
  local p="$1"
  command -v "$p" >/dev/null 2>&1 || return 1
  "$p" -c 'import sys, venv; sys.exit(0 if sys.version_info >= (3, 13) else 1)' 2>/dev/null && command -v "$p"
}

PY=""
for cand in ${PYTHON:-} python3.13 python3.14 python3; do
  [[ -n "$cand" ]] || continue
  if p=$(ok_python "$cand"); then PY="$p"; break; fi
done

if [[ -n "$PY" && "${MSI_FORCE_UV:-0}" != "1" ]]; then
  echo "Using $PY ($("$PY" --version))"
  "$PY" -m venv "$ENV"
  "$ENV/bin/python" -m pip install --upgrade pip wheel >/dev/null
  PIP=("$ENV/bin/python" -m pip install)
else
  echo "Getting Python $NEED with uv (this machine has $(python3 --version 2>/dev/null || echo "no python3"))."
  UV="$(command -v uv || true)"
  if [[ -z "$UV" ]]; then
    TOOLS="$ENVS_DIR/.tools"
    mkdir -p "$TOOLS"
    case "$(uname -m)" in
      x86_64) ARCH=x86_64 ;;
      aarch64|arm64) ARCH=aarch64 ;;
      *) echo "Unsupported CPU $(uname -m): install Python $NEED yourself and rerun with PYTHON=..." >&2; exit 1 ;;
    esac
    URL="https://github.com/astral-sh/uv/releases/latest/download/uv-${ARCH}-unknown-linux-gnu.tar.gz"
    echo "Downloading uv from $URL"
    curl -fsSL "$URL" | tar -xz -C "$TOOLS" --strip-components=1
    UV="$TOOLS/uv"
  fi
  export UV_PYTHON_INSTALL_DIR="$ENVS_DIR/.python"
  "$UV" python install --no-bin "$NEED"
  "$UV" venv --seed --python "$NEED" "$ENV"
  PIP=("$UV" pip install --python "$ENV/bin/python")
fi

"${PIP[@]}" -r "$HERE/requirements.txt"
echo "Checking the install with the unit tests"
(cd "$HERE" && "$ENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_units.py)
if [[ "${MSI_SKIP_REFERENCES:-0}" != "1" ]]; then
  echo
  echo "Downloading the reference data (LIPID MAPS, SwissLipids, HMDB, Allen mouse brain atlas)"
  "$ENV/bin/python" "$HERE/scripts/setup_references.py" --all || echo "Reference setup reported problems (see above)."
fi
echo
echo "Done ($("$ENV/bin/python" --version)). Run the code bank with:"
echo "  $ENV/bin/python $HERE/scripts/run_msi.py --config my_params.yaml"
