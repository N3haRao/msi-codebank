#!/usr/bin/env bash
# =============================================================================
# scripts/release.sh  --  release a new version of the spatial lipidomics code bank (and hand it to the website)
# =============================================================================
# Usage, from the code bank folder ($COPILOT_HOME/msi-codebank), after committing your changes:
#   scripts/release.sh 0.4.2                 check, test, tag v0.4.2, start the website's release check
#   scripts/release.sh 0.4.2 --quick         only the fast unit tests (not the end-to-end pipeline tests)
#   scripts/release.sh 0.4.2 --no-site       only tag; do not start the website's release check
#
# Before tagging it checks that:
#   - everything is committed
#   - msicb/__init__.py (__version__), `version:` in manifest/tools.yaml and a "## 0.4.2" (or "## v0.4.2")
#     CHANGELOG entry agree
#   - the tests pass (tests/, with the code bank's Python: $MSI_PYTHON or $COPILOT_HOME/envs/msi/bin/python)
# The tag records who released it ("released-by: $USER"). That person approves the website change: the website
# ($COPILOT_HOME/copilot) checks itself against the release in a staging copy, runs its spatial lipidomics tests
# with it, lets its release agent fix the site if needed, and writes a review; then
#   $COPILOT_HOME/copilot/ops/release approve v0.4.2 --bank msi
# The site keeps using the version it had until then ($COPILOT_HOME/msi-codebank-live).
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."
BANK=msi
LABEL="Spatial lipidomics code bank"
VERSION="${1:?usage: scripts/release.sh <version, e.g. 0.4.2> [--quick] [--no-site]}"
VERSION="${VERSION#v}"
TAG="v$VERSION"
QUICK=0; SITE=1
for a in "${@:2}"; do
  case "$a" in --quick) QUICK=1 ;; --no-site) SITE=0 ;; *) echo "Unknown option $a"; exit 1 ;; esac
done
fail() { echo "RELEASE STOPPED: $*" >&2; exit 1; }
export COPILOT_HOME="${COPILOT_HOME:-$(cd .. && pwd)}"
PY="${MSI_PYTHON:-$COPILOT_HOME/envs/msi/bin/python}"
[ -x "$PY" ] || fail "no Python for the code bank at $PY: run install/install_msi.sh (or set MSI_PYTHON)."

[ -z "$(git status --porcelain --untracked-files=no)" ] || fail "commit your changes first (git status shows uncommitted changes)."
git rev-parse -q --verify "refs/tags/$TAG" >/dev/null && fail "$TAG already exists. Use a new version number."
grep -q "^__version__ = \"$VERSION\"" msicb/__init__.py || fail "msicb/__init__.py must say __version__ = \"$VERSION\"."
grep -q "^version: $VERSION\b" manifest/tools.yaml || fail "manifest/tools.yaml must say version: $VERSION."
grep -Eq "^## v?$VERSION\b" CHANGELOG.md || fail "CHANGELOG.md needs a '## $VERSION' section saying what changed."

if [ "$QUICK" = 1 ]; then
  echo "== Unit tests"; "$PY" -m pytest -q -p no:cacheprovider tests/test_units.py
else
  echo "== Tests (unit and end-to-end on synthetic slides; a few minutes)"; "$PY" -m pytest -q -p no:cacheprovider tests
fi

git tag -a "$TAG" -m "$LABEL $TAG
released-by: ${USER:-$(id -un)}"
echo "Tagged $TAG (released by ${USER:-$(id -un)})."

if [ "$SITE" = 1 ]; then
  COPILOT_HOME="${COPILOT_HOME:-$(cd .. && pwd)}"
  SITE_DIR="$COPILOT_HOME/copilot"
  if [ -x "$SITE_DIR/ops/release" ]; then
    echo "== Website release check ($SITE_DIR)"
    export RELEASE_BANK="$BANK" COPILOT_CODEBANK_REPO="$(pwd)" COPILOT_HOME
    if [ "${RELEASE_WITH_SLURM:-1}" = 1 ] && command -v sbatch >/dev/null && [ -f "$SITE_DIR/containers/ada/release.slurm" ]; then
      (cd "$COPILOT_HOME" && sbatch --export=ALL,TAG="$TAG" "$SITE_DIR/containers/ada/release.slurm")
      echo "Submitted (log: $COPILOT_HOME/rnaseq-release-<job>.log). When it finishes, read"
      echo "$COPILOT_HOME/staging/$BANK-$TAG/RELEASE_REVIEW.md and approve with: $SITE_DIR/ops/release approve $TAG --bank $BANK"
    elif [ -f "$SITE_DIR/containers/ada/release.slurm" ] && [ -f "$COPILOT_HOME/rnaseq-copilot.sif" ]; then
      # no SLURM (e.g. fuji): the same job, here and now (starts or reuses the model server on the GPU)
      TAG="$TAG" bash "$SITE_DIR/containers/ada/release.slurm" || true
    else
      "$SITE_DIR/ops/release" integrate "$TAG" --bank "$BANK" || true
    fi
  else
    echo "No website found at $SITE_DIR (set COPILOT_HOME); the release is tagged only."
  fi
fi
