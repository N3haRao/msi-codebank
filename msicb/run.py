"""The run folder and what every step shares: parameters, paths, logging, provenance.

A run folder (made by scripts/run_msi.py) looks like:

    runs/<YYYYmmdd-HHMMSS>_<run_name>/
        params.yaml              every parameter, as used (defaults < config < --set)
        inputs/sample_sheet.csv  the sample sheet as given
        MS01_validate_inputs/ ... MS10_report/   one folder per step (per ion mode inside where it applies)
        logs/<step>.log          what each step did
        provenance/<step>.json   code version, package versions, parameters used, outputs, time
        provenance.json          the whole run; run_summary.json  headline numbers for the website

Steps never write outside their own folder, and never write into the data folder.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import CODE_BANK_VERSION, REPO_ROOT

STEPS = [
    ("MS01_validate_inputs", "Check the sample sheet, the imzML files and the design"),
    ("MS02_tissue_qc", "Tissue and sections in every file, mass accuracy, quality per section"),
    ("MS03_peaks", "Peak picking, alignment across sections, recalibration, the pixel x peak matrix"),
    ("MS04_annotate", "Lipid and metabolite candidates for every peak (formulas, adducts, mass error)"),
    ("MS05_normalize", "Per-pixel normalisation (TIC for statistics; RMS and median for comparison)"),
    ("MS06_spatial", "Spatial structure: Moran's I, NMF components, tissue territories"),
    ("MS07_regions", "Regions to compare in: whole tissue, territories, or a brain atlas (optional)"),
    ("MS08_differential", "Group comparison with samples as replicates, per region; lipid classes and ratios"),
    ("MS09_figures", "Ion images, volcano plots, class plots, and the tables behind them"),
    ("MS10_report", "Methods text and run summary"),
]
STEP_NAMES = [s for s, _ in STEPS]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class StepFailed(SystemExit):
    pass


class _MemLogger(logging.LoggerAdapter):
    def mem(self, msg: str) -> None:
        try:
            import psutil
            rss = psutil.Process(os.getpid()).memory_info().rss / 1e9
            self.info(f"{msg} [memory {rss:.2f} GB]")
        except Exception:  # noqa: BLE001
            self.info(msg)

    def process(self, msg, kwargs):
        return msg, kwargs


class Run:
    """Everything a step needs about its run. `get("peaks.snr")` reads a parameter by its dotted path."""

    def __init__(self, run_dir: str | Path, step: str | None = None):
        self.dir = Path(run_dir).resolve()
        self.config_path = self.dir / "params.yaml"
        if not self.config_path.exists():
            raise FileNotFoundError(f"not a run folder (no params.yaml): {self.dir}")
        self.params = yaml.safe_load(self.config_path.read_text()) or {}
        self.cfg = self.params                       # name used by the modules taken from the CLN3 pipeline
        self.step = step
        self.started = time.time()
        self.log = self._logger(step) if step else None

    # ---- parameters -------------------------------------------------------------------------------------
    def get(self, dotted: str, default=None):
        cur = self.params
        for k in dotted.split("."):
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return default if cur is None else cur

    def context(self) -> dict:
        """Species and tissue as MS01 resolved them (params, else the sheet), lower case."""
        d = self.read_json(self.dir / "MS01_validate_inputs" / "design.json", {}) or {}
        sp = d.get("species") or self.get("species") or "unknown"
        ti = d.get("tissue_type") or self.get("tissue_type") or "unknown"
        sp, ti = str(sp).lower(), str(ti).lower()
        return {"species": "unknown" if sp == "auto" else sp, "tissue_type": "unknown" if ti == "auto" else ti,
                "mouse_brain": sp in ("mouse", "mus musculus") and ti == "brain"}

    @property
    def modes(self) -> list[str]:
        return list((self.params.get("modes") or {}).keys())

    def mode_def(self, mode: str) -> dict:
        return dict((self.params.get("modes") or {})[mode])

    @property
    def cache_root(self) -> Path:
        c = self.get("cache_dir")
        if c:
            p = Path(os.path.expandvars(str(c))).expanduser()
        elif os.environ.get("COPILOT_HOME"):
            p = Path(os.environ["COPILOT_HOME"]) / "cache" / "msi"
        else:
            p = REPO_ROOT / "cache"
        p.mkdir(parents=True, exist_ok=True)
        return p

    def data_path(self, rel: str) -> Path:
        """A file named in the sample sheet: absolute, or relative to data_dir (else to the sheet's folder)."""
        p = Path(os.path.expandvars(str(rel))).expanduser()
        if p.is_absolute():
            return p
        base = self.get("data_dir") or Path(self.get("sample_sheet", ".")).parent
        return (Path(os.path.expandvars(str(base))).expanduser() / p).resolve()

    # ---- paths ------------------------------------------------------------------------------------------
    def step_dir(self, step: str | None = None, *sub: str, mkdir: bool = True) -> Path:
        p = self.dir / (step or self.step) / Path(*sub) if sub else self.dir / (step or self.step)
        if mkdir:
            p.mkdir(parents=True, exist_ok=True)
        return p

    def out(self, *parts: str, step: str | None = None) -> Path:
        p = self.step_dir(step, *parts[:-1]) / parts[-1]
        return p

    def prev(self, step: str, *parts: str) -> Path:
        """A file written by an earlier step (not created)."""
        return self.dir / step / Path(*parts)

    # ---- json ---------------------------------------------------------------------------------------------
    @staticmethod
    def write_json(obj, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj, indent=2, default=_jsonable))

    @staticmethod
    def read_json(path: Path, default=None):
        try:
            return json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return default

    # ---- logging / ending -----------------------------------------------------------------------------
    def _logger(self, step: str) -> _MemLogger:
        (self.dir / "logs").mkdir(exist_ok=True)
        lg = logging.getLogger(f"msicb.{step}")
        lg.handlers.clear()
        lg.setLevel(logging.INFO)
        lg.propagate = False
        fmt = logging.Formatter("[%(asctime)s] %(levelname)-5s %(message)s", "%H:%M:%S")
        for h in (logging.FileHandler(self.dir / "logs" / f"{step}.log"), logging.StreamHandler(sys.stdout)):
            h.setFormatter(fmt)
            lg.addHandler(h)
        return _MemLogger(lg, {})

    def fail(self, msg: str) -> None:
        if self.log:
            self.log.error(msg)
        raise StepFailed(1)

    def provenance(self, params_used: dict | None = None, packages: list[str] | None = None, notes: dict | None = None) -> None:
        out = sorted(str(p.relative_to(self.dir)) for p in self.step_dir().rglob("*") if p.is_file())
        rec = {"step": self.step, "code_bank_version": CODE_BANK_VERSION, "git_commit": git_commit(),
               "started": datetime.fromtimestamp(self.started, timezone.utc).isoformat(timespec="seconds"),
               "finished": now(), "seconds": round(time.time() - self.started, 1), "python": platform.python_version(),
               "packages": package_versions(packages or []), "params_used": params_used or {}, "outputs": out,
               **(notes or {})}
        self.write_json(rec, self.dir / "provenance" / f"{self.step}.json")
        if self.log:
            self.log.info(f"Step {self.step} done in {rec['seconds']:.1f} s.")


def _jsonable(o):
    try:
        import numpy as np
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            v = float(o)
            return v if v == v and abs(v) != float("inf") else None
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.bool_):
            return bool(o)
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    return str(o)


def git_commit() -> str | None:
    import subprocess
    try:
        r = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def package_versions(extra: list[str]) -> dict:
    from importlib import metadata
    out = {}
    for p in ["numpy", "scipy", "pandas", "anndata", "pyimzML", "scikit-image", "scikit-learn", "statsmodels", *extra]:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return out


def step_main(step: str, doc: str | None = None) -> Run:
    """Every step script starts with: run = step_main("MSxx_...", __doc__)."""
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--run_dir", required=True)
    a = ap.parse_args()
    run = Run(a.run_dir, step)
    run.log.info(f"Step {step} ({dict(STEPS)[step]}), code bank {CODE_BANK_VERSION}")
    return run
