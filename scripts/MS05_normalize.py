"""MS05: per-pixel normalisation.

Every pixel's peak intensities are divided by a size factor:
  tic     total ion current without matrix ions (from MS02), scaled to its median
  rms     root mean square of the pixel's peak intensities
  median  median of the pixel's non-zero peak intensities
The method in normalization.for_stats is what MS06-MS08 use; the others are kept as
size factors (obs columns sf_<method>) so the results can be checked against them.

Writes per mode: matrix_norm.h5ad (X normalised, layers['raw'] kept), size_factors.csv,
figures/size_factors.png.
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from msicb import figs
from msicb.figs import plt
from msicb.run import step_main


def size_factors(X: np.ndarray, tic: np.ndarray) -> dict:
    with np.errstate(all="ignore"):
        rms = np.sqrt((X.astype(np.float64) ** 2).mean(axis=1))
        Xn = np.where(X > 0, X, np.nan)
        med = np.nanmedian(Xn, axis=1) if X.shape[1] else np.ones(len(X))
    out = {"tic": tic.astype(float), "rms": rms, "median": np.nan_to_num(med)}
    for k, v in out.items():
        pos = v[v > 0]
        ref = np.median(pos) if len(pos) else 1.0
        out[k] = np.where(v > 0, v / ref, np.nan)
    out["none"] = np.ones(len(X))
    return out


def main():
    run = step_main("MS05_normalize", __doc__)
    log = run.log
    meth = run.get("normalization.for_stats", "tic")
    summary = {}
    for m in run.modes:
        p = run.prev("MS03_peaks", m, "matrix_raw.h5ad")
        if not p.exists():
            continue
        out = run.step_dir(None, m)
        a = ad.read_h5ad(p)
        X = np.asarray(a.X, np.float32)
        sf = size_factors(X, a.obs["tic_nonmatrix"].to_numpy())
        bad = ~np.isfinite(sf[meth]) | (sf[meth] <= 0)
        if bad.any():
            log.warning(f"[{m}] {int(bad.sum())} pixels with no signal for {meth} normalisation are dropped")
        a = a[~bad].copy()
        for k, v in sf.items():
            a.obs[f"sf_{k}"] = v[~bad]
        a.layers["raw"] = X[~bad]
        a.X = (X[~bad] / a.obs[f"sf_{meth}"].to_numpy()[:, None]).astype(np.float32)
        a.uns["normalization"] = meth
        a.write_h5ad(out / "matrix_norm.h5ad", compression="gzip")
        tab = a.obs.groupby("sample_id", observed=True)[[f"sf_{k}" for k in ("tic", "rms", "median")]].median()
        tab["group"] = a.obs.groupby("sample_id", observed=True)["group"].first()
        tab.to_csv(out / "size_factors.csv")
        fig, ax = plt.subplots(figsize=(min(figs.FULL, max(figs.SINGLE, (0.12 * len(tab) + 0.6))), figs.SINGLE * 0.6))
        order = tab.sort_values(["group"]).index
        gcol = figs.group_colors(sorted(tab["group"].unique()))
        data = [np.log2(a.obs.loc[a.obs["sample_id"] == s_, f"sf_{meth}"]) for s_ in order]
        bp = ax.boxplot(data, showfliers=False, tick_labels=list(order), patch_artist=True, widths=0.6,
                        medianprops=dict(color="k", lw=0.8), boxprops=dict(lw=0.5), whiskerprops=dict(lw=0.5),
                        capprops=dict(lw=0.5))
        for patch, s_ in zip(bp["boxes"], order):
            patch.set_facecolor(gcol[tab.loc[s_, "group"]])
            patch.set_alpha(0.6)
        ax.axhline(0, color="k", lw=0.4)
        ax.set_ylabel(f"log2 {meth.upper()} size factor")
        ax.tick_params(axis="x", rotation=60, labelsize=5)
        figs.save(fig, out / "figures" / "size_factors.png", source=tab.reset_index(),
                  legend=f"Per-pixel {meth.upper()} size factors (log2, relative to the median pixel) by section, coloured by "
                         f"group ({m} mode). Boxes, interquartile range; whiskers, 1.5 x IQR. A section far from the others "
                         "had more or less signal overall (coating, tissue thickness, instrument drift).")
        log.info(f"[{m}] normalised {a.n_obs} pixels x {a.n_vars} peaks by {meth}")
        summary[m] = {"method": meth, "pixels": int(a.n_obs), "dropped": int(bad.sum())}
    run.write_json(summary, run.step_dir() / "summary.json")
    run.provenance({"normalization": run.get("normalization")})


if __name__ == "__main__":
    main()
