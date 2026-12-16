"""Shared by MS02 and MS03: known ions (matrix, internal standards, calibrants) and file keys.

Matrix: params modes.<mode>.matrix (per ion mode, e.g. norharmane for negative and DHB for positive), else
acquisition.matrix_formula; a name (DAN, DHB, CHCA, 9-AA, norharmane) or a formula.
Internal standards: params internal_standards: null (none), the name of a mixture in
reference/internal_standards.yaml (e.g. splash_msi), or a list of {name, polarity, adduct, mz | formula [+ deuterium]}.
Both are set aside in MS03 and left out of the tissue signal in MS02.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import yaml

from . import REPO_ROOT, chem

CAL = yaml.safe_load((REPO_ROOT / "reference" / "calibrants.yaml").read_text())
IS_MIXES = yaml.safe_load((REPO_ROOT / "reference" / "internal_standards.yaml").read_text())
MATRICES = {"dan": "C10H10N2", "dhb": "C7H6O4", "chca": "C10H7NO3", "9-aa": "C13H10N2", "9aa": "C13H10N2",
            "norharmane": "C11H8N2", "nor": "C11H8N2"}
DEUTERIUM_SHIFT = 2.01410177812 - 1.00782503207


def matrix_formula(name: str | None) -> str | None:
    """'DHB' -> 'C7H6O4'; a formula stays a formula; none/unknown -> None."""
    if not name or str(name).strip().lower() in ("none", "unknown", "null", ""):
        return None
    return MATRICES.get(str(name).strip().lower(), str(name).strip())


def matrix_for(run, mode: str) -> str | None:
    """The matrix of one ion mode: modes.<mode>.matrix, else acquisition.matrix_formula."""
    m = (run.mode_def(mode) or {}).get("matrix")
    return matrix_formula(m if m else run.get("acquisition.matrix_formula"))


def internal_standard_ions(spec, polarity: str, lo: float = 0, hi: float = 1e9) -> pd.DataFrame:
    """The internal-standard ions for this polarity (m/z computed from the formula when not given)."""
    cols = ["name", "adduct", "mz"]
    if not spec or str(spec).lower() in ("none", "null", "false"):
        return pd.DataFrame(columns=cols)
    if isinstance(spec, str):
        if spec not in IS_MIXES:
            raise ValueError(f"unknown internal standard mixture '{spec}' (known: {', '.join(IS_MIXES)})")
        ions = IS_MIXES[spec]["ions"]
    else:
        ions = list(spec)
    rows = []
    for x in ions:
        if x.get("polarity", polarity) != polarity:
            continue
        mz = x.get("mz")
        if mz is None:
            mz = chem.ion_mz(x["formula"], x["adduct"]) + int(x.get("deuterium", 0)) * DEUTERIUM_SHIFT
        rows.append({"name": x["name"], "adduct": x.get("adduct", ""), "mz": float(mz)})
    df = pd.DataFrame(rows, columns=cols)
    return df[(df.mz > lo) & (df.mz < hi)].reset_index(drop=True)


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
