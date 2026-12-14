"""Small helpers shared by MS06-MS09: section images, peak choice, label pixels."""
from __future__ import annotations

import numpy as np
import pandas as pd


def section_image(obs: pd.DataFrame, values: np.ndarray, sample_id: str, pad: int = 1) -> np.ndarray:
    sel = (obs["sample_id"] == sample_id).to_numpy()
    x, y = obs["x"].to_numpy()[sel], obs["y"].to_numpy()[sel]
    img = np.full((y.max() - y.min() + 1 + 2 * pad, x.max() - x.min() + 1 + 2 * pad), np.nan)
    img[y - y.min() + pad, x - x.min() + pad] = np.asarray(values)[sel]
    return img


def analysis_peaks(ann: pd.DataFrame, family: str = "annotated_or_structured", morans: pd.Series | None = None,
                   morans_min: float = 0.1) -> pd.Series:
    """True for peaks in the main analysis family (never isotopes)."""
    iso = ann["is_isotope"].astype(bool)
    if family == "all":
        return ~iso
    named = ann["annotation"].fillna("") != ""
    structured = (morans >= morans_min).reindex(ann.index).fillna(False) if morans is not None else False
    return ~iso & (named | structured)
