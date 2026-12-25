# Releasing a new version

The website runs an **approved release** of this code bank, never the folder you work in. A new version reaches
the site in three steps, the same for every code bank of the lab (RNA-seq, spatial lipidomics, DNA methylation).

On the server, in `$COPILOT_HOME/msi-codebank` (where you commit your changes):

```bash
# 1. bump the version in msicb/__init__.py (`__version__`) and manifest/tools.yaml (`version:`), and add a "## 0.4.3" section to CHANGELOG.md
git commit -am "0.4.3: what changed"
# 2. check, test, tag and hand the release to the website
scripts/release.sh 0.4.3
# 3. read the review it names, then make it live (only the person who released it)
less $COPILOT_HOME/staging/msi-v0.4.3/RELEASE_REVIEW.md
$COPILOT_HOME/copilot/ops/release approve v0.4.3 --bank msi
```

What `scripts/release.sh` does:

- **Before tagging**, it stops if anything is uncommitted, if the version numbers disagree, if the CHANGELOG has no
  entry for this version, or if a test fails (`pytest tests` with `$COPILOT_HOME/envs/msi/bin/python`; `--quick` runs only the unit tests).
- **Tags** `v0.4.3` with who released it.
- **Starts the website's release check.** The site makes a staging copy of itself and runs its tests for this data
  type against the new version (including a real example analysis when the code bank's tools are installed). Its
  release agent fixes the site if needed, and it reads what changed in the code. The result is a review with
  READY or NEEDS ATTENTION. Nothing changes on the live site until the approval.

Where things are:

| | |
|---|---|
| `$COPILOT_HOME/msi-codebank` | your working copy (git); releases are its tags |
| `$COPILOT_HOME/msi-codebank-releases/vX.Y.Z` | each released version, checked out at its tag |
| `$COPILOT_HOME/msi-codebank-live` | the approved release the site runs |
| `$COPILOT_HOME/staging/msi-vX.Y.Z/` | the review and the site's staging copy |

Other commands, from `$COPILOT_HOME/copilot`:

- `ops/release status`: the live and pending release of every code bank.
- `ops/release preview v0.4.3 --bank msi`: run the staging site on port 8001 to look at it first.
- `ops/release rollback --yes --bank msi`: back to the previous release.

Before the first approved release, the site uses `$COPILOT_HOME/msi-codebank` as it is.
