#!/usr/bin/env python
"""Download and cache the reference databases (optional; the code bank runs without them).

    python scripts/setup_references.py --lipidmaps --swisslipids          # lipid databases
    python scripts/setup_references.py --atlas                            # Allen mouse brain atlas (brain extras)
    python scripts/setup_references.py --lipidmaps_file ~/Downloads/LMSD.sdf.zip   # a file you already have

Everything goes to the cache folder (cache_dir, else $COPILOT_HOME/cache/msi, else ./cache):
  lipidmaps/lipidmaps.parquet      names + formulas from the LIPID MAPS Structure Database
  swisslipids/swisslipids.parquet  SwissLipids species
  atlas/                           brainglobe's allen_mouse_25um (about 1 GB)
Nothing is uploaded; these are plain HTTPS downloads.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from msicb import refdb  # noqa: E402

URLS = {"lipidmaps": "https://www.lipidmaps.org/files/?file=LMSD&ext=sdf.zip",
        "swisslipids": "https://www.swisslipids.org/api/file.php?cas=download_files&file=lipids.tsv"}


class _Log(logging.LoggerAdapter):
    def mem(self, m):
        self.info(m)

    def process(self, msg, kw):
        return msg, kw


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache_dir")
    ap.add_argument("--lipidmaps", action="store_true")
    ap.add_argument("--swisslipids", action="store_true")
    ap.add_argument("--lipidmaps_file")
    ap.add_argument("--swisslipids_file")
    ap.add_argument("--atlas", action="store_true")
    ap.add_argument("--atlas_name", default="allen_mouse_25um")
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = _Log(logging.getLogger("setup"), {})
    cache = Path(a.cache_dir or (Path(os.environ["COPILOT_HOME"]) / "cache" / "msi" if os.environ.get("COPILOT_HOME")
                                 else ROOT / "cache")).expanduser()
    for which, flag, local in (("lipidmaps", a.lipidmaps, a.lipidmaps_file), ("swisslipids", a.swisslipids, a.swisslipids_file)):
        if not (flag or local):
            continue
        d = cache / which
        d.mkdir(parents=True, exist_ok=True)
        if local:
            src = Path(local).expanduser()
        else:
            ext = ".tsv" if which == "swisslipids" else ".zip"
            src = refdb.download(URLS[which], d / f"{which}_download{ext}", a.timeout, log)
        df = refdb.swisslipids_to_table(src, log) if which == "swisslipids" else refdb.sdf_to_table(src, log)
        df.to_parquet(d / f"{which}.parquet")
        log.info(f"{which}: {len(df)} entries cached in {d}")
    if a.atlas:
        from brainglobe_atlasapi import BrainGlobeAtlas
        d = cache / "atlas"
        d.mkdir(parents=True, exist_ok=True)
        at = BrainGlobeAtlas(a.atlas_name, brainglobe_dir=d, check_latest=False)
        log.info(f"atlas {a.atlas_name}: {at.annotation.shape} at {at.resolution} um cached in {d}")
    if not any((a.lipidmaps, a.swisslipids, a.lipidmaps_file, a.swisslipids_file, a.atlas)):
        ap.print_help()


if __name__ == "__main__":
    main()
