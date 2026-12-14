"""Shared by MS02 (and the tests): known ions for QC, and file keys."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import yaml

from . import REPO_ROOT, chem

CAL = yaml.safe_load((REPO_ROOT / "reference" / "calibrants.yaml").read_text())


def file_key(i: int, name: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", name.rsplit("/", 1)[-1].rsplit(".", 1)[0])[:40]
    return f"f{i:02d}_{stem}"


def matrix_ions(formula: str | None, polarity: str, lo: float, hi: float) -> pd.DataFrame:
    if not formula:
        return pd.DataFrame(columns=["name", "formula", "adduct", "mz"])
    rows = [{"name": f"matrix {a}", "formula": formula, "adduct": a, "mz": chem.ion_mz(formula, a)}
            for a in CAL["matrix"][polarity]]
    df = pd.DataFrame(rows)
    return df[(df.mz > lo) & (df.mz < hi)].reset_index(drop=True)


def calibrants(analyte: str, polarity: str, lo: float, hi: float, extra: list | None = None) -> pd.DataFrame:
    rows = list(CAL["mass_accuracy"].get(analyte, {}).get(polarity, [])) + list(extra or [])
    if analyte == "metabolite":
        rows += CAL["mass_accuracy"].get("lipid", {}).get(polarity, [])
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["name", "formula", "adduct", "mz"])
    df["mz"] = [chem.ion_mz(f, a) for f, a in zip(df.formula, df.adduct)]
    return df[(df.mz > lo) & (df.mz < hi)].drop_duplicates(["formula", "adduct"]).reset_index(drop=True)


def tolerance(errors: np.ndarray, floor: float) -> dict:
    from scipy import stats
    e = np.asarray(errors, float)
    e = e[np.isfinite(e)]
    if len(e) < 3:
        return {"n": int(len(e)), "median_ppm": float(np.median(e)) if len(e) else None,
                "robust_sd_ppm": None, "tol_raw_ppm": None, "tol_recalibrated_ppm": None}
    med = float(np.median(e))
    rsd = float(stats.median_abs_deviation(e, scale="normal"))
    return {"n": int(len(e)), "median_ppm": med, "robust_sd_ppm": rsd,
            "tol_raw_ppm": float(max(floor, abs(med) + 3 * rsd)), "tol_recalibrated_ppm": float(max(floor, 3 * rsd))}
