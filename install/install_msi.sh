#!/usr/bin/env bash
# Install the spatial lipidomics code bank's Python environment.
#
#   bash install/install_msi.sh                 # -> $COPILOT_HOME/envs/msi (or ./envs/msi)
#   bash install/install_msi.sh /path/to/env    # somewhere else
#   MSI_BRAIN_EXTRAS=1 bash install/install_msi.sh   # also brainglobe-atlasapi (Allen atlas)
#
# Needs python3 >= 3.11 with venv. Nothing outside the env folder is changed.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ENV="${1:-${COPILOT_HOME:-$HERE}/envs/msi}"
PY="${PYTHON:-python3}"
"$PY" - <<'PYV'
import sys
assert sys.version_info >= (3, 11), f"Python 3.11 or newer is needed, this is {sys.version.split()[0]}"
PYV
echo "Creating $ENV"
"$PY" -m venv "$ENV"
"$ENV/bin/python" -m pip install --upgrade pip wheel >/dev/null
"$ENV/bin/python" -m pip install -r "$HERE/requirements.txt"
if [[ "${MSI_BRAIN_EXTRAS:-0}" == "1" ]]; then
  "$ENV/bin/python" -m pip install brainglobe-atlasapi
fi
echo "Checking the install with the unit tests"
(cd "$HERE" && "$ENV/bin/python" -m pytest -q tests/test_units.py)
echo
echo "Done. Run the code bank with:"
echo "  $ENV/bin/python $HERE/scripts/run_msi.py --config my_params.yaml"
