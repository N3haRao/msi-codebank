"""Splitting one acquisition into its n tissue sections (any n), numbered along the slide.

tissue.tissue_mask finds tissue; this module cuts it into n sections:
  * exactly n big pieces            -> each piece is a section
  * more than n pieces              -> pieces sorted along the axis, cut at the n-1 widest gaps
  * fewer than n (sections touch)   -> cut at the emptiest line near each expected boundary
  * manual cuts given               -> cut there
Sections are numbered 1..n by increasing index along the axis: top to bottom for "rows",
left to right for "cols", as the image is stored in the file. Pieces smaller than 5% of the
largest are left as background (specks, dust, matrix crystals).
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage import measure

from .tissue import tissue_mask  # noqa: F401  (re-exported for the steps)


def choose_axis(mask: np.ndarray, n: int) -> str:
    if n <= 1:
        return "rows"
    lab = measure.label(mask, connectivity=2)
    props = sorted(measure.regionprops(lab), key=lambda r: -r.area)
    if not props:
        return "rows"
    big = [p for p in props if p.area >= 0.05 * props[0].area]
    if len(big) >= 2:
        cy = np.array([p.centroid[0] for p in big]); cx = np.array([p.centroid[1] for p in big])  # noqa: E702
        w = np.array([p.area for p in big], float)
        sy = np.sqrt(np.average((cy - np.average(cy, weights=w)) ** 2, weights=w))
        sx = np.sqrt(np.average((cx - np.average(cx, weights=w)) ** 2, weights=w))
        return "rows" if sy >= sx else "cols"
    r0, c0, r1, c1 = big[0].bbox
    return "rows" if (r1 - r0) >= (c1 - c0) else "cols"


def _split_rows(mask: np.ndarray, n: int, cuts: list[int] | None) -> tuple[np.ndarray, str]:
    labels = np.zeros(mask.shape, np.int16)
    rows = np.arange(mask.shape[0])[:, None]
    if n <= 1:
        lab = measure.label(mask, connectivity=2)
        props = sorted(measure.regionprops(lab), key=lambda r: -r.area)
        for p in props:
            if p.area >= 0.05 * props[0].area:
                labels[lab == p.label] = 1
        return labels, "one section"
    if cuts:
        edges = [0, *sorted(int(c) for c in cuts), mask.shape[0]]
        for k in range(len(edges) - 1):
            labels[mask & (rows >= edges[k]) & (rows < edges[k + 1])] = k + 1
        return labels, f"manual cuts at {', '.join(map(str, sorted(cuts)))}"
    lab = measure.label(mask, connectivity=2)
    props = sorted(measure.regionprops(lab), key=lambda r: -r.area)
    if not props:
        return labels, "no tissue found"
    big = sorted([p for p in props if p.area >= 0.05 * props[0].area], key=lambda p: p.centroid[0])
    if len(big) >= n:
        if len(big) == n:
            groups = [[p] for p in big]
            how = f"{n} separate pieces"
        else:
            # gap between neighbouring pieces = top of the next minus bottom of all before it
            bottoms = np.maximum.accumulate([p.bbox[2] for p in big])
            gaps = np.array([big[i + 1].bbox[0] - bottoms[i] for i in range(len(big) - 1)], float)
            gaps += 1e-3 * np.diff([p.centroid[0] for p in big])     # ties: the larger centre spacing
            at = sorted(np.argsort(gaps)[::-1][:n - 1] + 1)
            groups = [big[a:b] for a, b in zip([0, *at], [*at, len(big)])]
            how = f"{len(big)} pieces grouped into {n} along the slide"
        for k, g in enumerate(groups, start=1):
            for p in g:
                labels[lab == p.label] = k
        return labels, how
    # fewer pieces than sections: some touch. Project and cut at the emptiest lines.
    keep = np.isin(lab, [p.label for p in big])
    prof = (mask & keep).sum(axis=1).astype(float)
    nz = np.flatnonzero(prof)
    r0, r1 = int(nz[0]), int(nz[-1]) + 1
    sm = ndimage.uniform_filter1d(prof, 3)
    span = r1 - r0
    cut_at = []
    for k in range(1, n):
        c = r0 + span * k / n
        a, b = int(max(r0 + 1, c - span / (2 * n))), int(min(r1 - 1, c + span / (2 * n)))
        cut_at.append(a + int(np.argmin(sm[a:b])) if b > a else int(c))
    edges = [r0, *cut_at, r1]
    for k in range(n):
        labels[keep & (rows >= edges[k]) & (rows < edges[k + 1])] = k + 1
    return labels, f"{len(big)} piece(s) for {n} sections, cut at the emptiest lines ({', '.join(map(str, cut_at))})"


def split(mask: np.ndarray, n: int, axis: str = "auto", cuts: list[int] | None = None) -> dict:
    """labels (0 background, 1..n), how, axis, n_found."""
    if axis not in ("rows", "cols"):
        axis = choose_axis(mask, n)
    if axis == "cols":
        lab, how = _split_rows(mask.T, n, cuts)
        lab = lab.T.copy()
    else:
        lab, how = _split_rows(mask, n, cuts)
    found = len(np.unique(lab[lab > 0]))
    side = "top to bottom" if axis == "rows" else "left to right"
    return {"labels": lab, "how": f"{how}; numbered {side}" if n > 1 else how, "axis": axis, "n_found": found}


def eroded(labels: np.ndarray, px: int) -> np.ndarray:
    if px <= 0:
        return labels.copy()
    out = np.zeros_like(labels)
    for v in np.unique(labels[labels > 0]):
        out[ndimage.binary_erosion(labels == v, iterations=px)] = v
    return out
