#!/usr/bin/env python
"""Download and cache the reference databases once per server (install/install_msi.sh runs --all).

    python scripts/setup_references.py --all                  # everything below
    python scripts/setup_references.py --lipidmaps --swisslipids --atlas
    python scripts/setup_references.py --hmdb_file ~/Downloads/structures.zip   # a file you downloaded
    python scripts/setup_references.py --status               # what is cached

Cached in cache_dir (else $COPILOT_HOME/cache/msi, else ./cache):
  lipidmaps/lipidmaps.parquet      LIPID MAPS Structure Database: filters class-rule compositions (MS04)
                                   and names peaks in the second pass
  swisslipids/swisslipids.parquet  SwissLipids species: second-pass names
  hmdb/hmdb.parquet                HMDB small molecules: metabolite modes (analyte: metabolite)
  atlas/                           Allen mouse brain atlas, 25 um (brainglobe): MS07 regions for mouse brain
Each database is tried on its own: one failing does not stop the others, and the summary at the end
says what is cached. Nothing is uploaded; these are plain HTTPS downloads. Rerunning skips what is
already cached (use --refresh to download again, e.g. for a new LIPID MAPS release).
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from msicb import refdb  # noqa: E402

URLS = {"lipidmaps": "https://www.lipidmaps.org/files/?file=LMSD&ext=sdf.zip",
        "swisslipids": "https://www.swisslipids.org/api/file.php?cas=download_files&file=lipids.tsv",
        "hmdb": "https://hmdb.ca/system/downloads/current/structures.zip"}
EXT = {"lipidmaps": ".zip", "swisslipids": ".tsv.gz", "hmdb": ".zip"}
MANUAL = {"hmdb": "HMDB blocks automated downloads. Download 'All Metabolites' structures (SDF, structures.zip) at "
                  "https://hmdb.ca/downloads in a browser (free for academic use), copy it to the server and run: "
                  "python scripts/setup_references.py --hmdb_file structures.zip",
          "lipidmaps": "Download the LMSD SDF zip at https://www.lipidmaps.org/databases/lmsd/download and run: "
                       "python scripts/setup_references.py --lipidmaps_file LMSD.sdf.zip",
          "swisslipids": "Download lipids.tsv at https://www.swisslipids.org/#/downloads and run: "
                         "python scripts/setup_references.py --swisslipids_file lipids.tsv.gz"}


class _Log(logging.LoggerAdapter):
    def mem(self, m):
        self.info(m)

    def process(self, msg, kw):
        return msg, kw


def cache_root(arg: str | None) -> Path:
    if arg:
        return Path(arg).expanduser()
    if os.environ.get("COPILOT_HOME"):
        return Path(os.environ["COPILOT_HOME"]) / "cache" / "msi"
    return ROOT / "cache"


def database(which: str, cache: Path, local: str | None, refresh: bool, timeout: int, log) -> str:
    d = cache / which
    out = d / f"{which}.parquet"
    if out.exists() and not refresh and not local:
        return "already cached"
    d.mkdir(parents=True, exist_ok=True)
    if local:
        src = Path(local).expanduser()
    else:
        src = d / f"{which}_download{EXT[which]}"
        if refresh and src.exists():
            src.unlink()
        src = refdb.download(URLS[which], src, timeout, log)
    if which == "swisslipids":
        df = refdb.swisslipids_to_table(src, log)
    else:
        df = refdb.sdf_to_table(src, log)
    if not len(df):
        raise ValueError(f"no entries could be read from {src.name}")
    df.to_parquet(out)
    return f"{len(df):,} entries"


def atlas(cache: Path, name: str, refresh: bool, log) -> str:
    from brainglobe_atlasapi import BrainGlobeAtlas
    d = cache / "atlas"
    if refresh and d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    a = BrainGlobeAtlas(name, brainglobe_dir=d, check_latest=False)
    import numpy as np
    np.asarray(a.annotation)          # make sure the volume itself is on disk, not only the index
    return f"{name}: {tuple(a.annotation.shape)} voxels at {a.resolution[0]:g} um"


def status(cache: Path) -> dict:
    out = {}
    for w in ("lipidmaps", "swisslipids", "hmdb"):
        p = cache / w / f"{w}.parquet"
        out[w] = "cached" if p.exists() else "not cached"
    out["atlas"] = "cached" if (cache / "atlas").exists() and any((cache / "atlas").rglob("*")) else "not cached"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache_dir")
    ap.add_argument("--all", action="store_true", help="LIPID MAPS, SwissLipids, HMDB and the Allen atlas")
    ap.add_argument("--lipidmaps", action="store_true")
    ap.add_argument("--swisslipids", action="store_true")
    ap.add_argument("--hmdb", action="store_true")
    ap.add_argument("--atlas", action="store_true")
    ap.add_argument("--lipidmaps_file")
    ap.add_argument("--swisslipids_file")
    ap.add_argument("--hmdb_file")
    ap.add_argument("--atlas_name", default="allen_mouse_25um")
    ap.add_argument("--refresh", action="store_true", help="download again even if cached")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log = _Log(logging.getLogger("setup"), {})
    cache = cache_root(a.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    if a.status:
        for k, v in status(cache).items():
            print(f"{k:12s} {v}")
        print(f"cache: {cache}")
        return
    todo = {w: (a.all or getattr(a, w) or bool(getattr(a, f"{w}_file"))) for w in ("lipidmaps", "swisslipids", "hmdb")}
    do_atlas = a.all or a.atlas
    if not any(todo.values()) and not do_atlas:
        ap.print_help()
        return
    results, failed = {}, []
    for w, on in todo.items():
        if not on:
            continue
        try:
            results[w] = database(w, cache, getattr(a, f"{w}_file"), a.refresh, a.timeout, log)
        except Exception as e:  # noqa: BLE001
            results[w] = f"FAILED ({str(e).splitlines()[0][:160]})"
            failed.append(w)
    if do_atlas:
        try:
            results["atlas"] = atlas(cache, a.atlas_name, a.refresh, log)
        except Exception as e:  # noqa: BLE001
            results["atlas"] = f"FAILED ({str(e).splitlines()[0][:160]})"
            failed.append("atlas")
    print(f"\nReference data in {cache}:")
    for k, v in results.items():
        print(f"  {k:12s} {v}")
    for w in failed:
        if w in MANUAL:
            print(f"\n{w}: {MANUAL[w]}")
        elif w == "atlas":
            print("\natlas: check the internet connection (it comes from gin.g-node.org) and run "
                  "python scripts/setup_references.py --atlas")
    if failed:
        print("\nThe code bank runs without these; the methods text says which references were used.")


if __name__ == "__main__":
    main()
