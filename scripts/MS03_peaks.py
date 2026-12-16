"""MS03: one peak list for all sections, then a pixel x peak intensity matrix per mode.

  1. Pick peaks on every section's mean spectrum (MS02). For profile data this is the
     centroiding; for centroid data the mean spectrum is a fine histogram of the centroids.
  2. Shift each file's peaks by its own m/z offset (MS02 calibrants) and group peaks from
     all sections that lie within align_ppm of each other.
  3. Keep a consensus peak if it was picked in >= peaks.min_section_fraction of the sections.
  4. Read every file once more and integrate every kept peak in every tissue pixel (sum of the
     intensities inside the peak's window; the window moves with the file's offset).
  5. Drop peaks above background in < peaks.min_pixel_fraction of tissue pixels, and set the
     matrix ions aside (they are not tissue signal).

Writes per mode: matrix_raw.h5ad (X = raw intensities; obs = pixels with sample, position and
TIC; var = peaks), peaks.csv, figures/peak_overview.png.
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from msicb import chem, figs, qc, spectra
from msicb.figs import plt
from msicb.imzml_io import SlideReader
from msicb.run import step_main


def main():
    run = step_main("MS03_peaks", __doc__)
    log = run.log
    P = run.get("peaks") or {}
    Q = run.get("qc") or {}
    design = run.read_json(run.prev("MS01_validate_inputs", "design.json"))
    chunk = int(run.get("runtime.spectra_chunk", 2000))
    every = int(run.get("runtime.log_memory_every", 20000))
    summary = {}
    for m in run.modes:
        qdir = run.prev("MS02_tissue_qc", m)
        if not (qdir / "sections.csv").exists():
            continue
        out = run.step_dir(None, m)
        secs = pd.read_csv(qdir / "sections.csv")
        secs = secs[secs["found"]]
        fq = pd.read_csv(qdir / "files_qc.csv")
        files = pd.read_csv(run.prev("MS01_validate_inputs", "files.csv"))
        files = files[files["mode"] == m]
        ma = run.read_json(qdir / "mass_accuracy.json", {})
        recal = bool(P.get("recalibrate", True)) and ma.get("n_calibrant_hits", 0) >= 3
        offsets = {k: float(ma.get("per_file_offset_ppm", {}).get(k, 0.0)) if recal else 0.0 for k in fq["file_key"]}
        floor = float(Q.get("ppm_floor", 2))
        sd = ma.get("robust_sd_recal_ppm" if recal else "robust_sd_raw_ppm")
        align = float(P["align_ppm"]) if P.get("align_ppm") else (max(floor, 3 * sd) if sd else float(run.get("annotation.ppm_fallback", 5)))
        # 1. pick per section
        tables, heights, widths = [], [], []
        binned = False
        for _, s in secs.iterrows():
            z = np.load(qdir / "meanspec" / f"{s.file_key}.npz")
            binned = bool(z["binned"])
            axis, sp = z["axis"], z[f"s{int(s.section)}"]
            if binned:
                align = max(align, 2 * float(np.median(np.diff(np.log(axis)))) * 1e6)
            pk = spectra.pick_peaks(axis, sp, float(P.get("snr", 5)), int(P.get("noise_window", 401)),
                                    float(P.get("smooth_bins", 0)))
            ok = np.ones(len(pk["mz"]), bool)
            if P.get("mz_min"):
                ok &= pk["mz"] >= float(P["mz_min"])
            if P.get("mz_max"):
                ok &= pk["mz"] <= float(P["mz_max"])
            tables.append(pk["mz"][ok] * (1 - offsets[s.file_key] * 1e-6))
            heights.append(pk["height"][ok])
            widths.append(pk["fwhm_ppm"][ok])
        log.info(f"[{m}] peaks per section: {', '.join(str(len(t)) for t in tables)}; align {align:.2f} ppm"
                 f"{', recalibrated per file' if recal else ''}")
        # 2-3. align, consensus
        cl = spectra.align_peaks(tables, align)
        need = max(1, int(np.ceil(float(P.get("min_section_fraction", 0.3)) * len(tables))))
        rows = []
        for c in cl:
            secs_in = {si for si, _ in c}
            if len(secs_in) < need:
                continue
            mzs = np.array([tables[si][k] for si, k in c])
            hs = np.array([heights[si][k] for si, k in c])
            ws = np.array([widths[si][k] for si, k in c])
            rows.append({"mz": float(np.median(mzs)), "n_sections": len(secs_in), "median_height": float(np.median(hs)),
                         "fwhm_ppm": float(np.nanmedian(ws)) if np.isfinite(ws).any() else np.nan,
                         "mz_spread_ppm": float(np.ptp(mzs) / np.median(mzs) * 1e6)})
        var = pd.DataFrame(rows).sort_values("mz").reset_index(drop=True)
        if not len(var):
            run.fail(f"[{m}] no peaks found in at least {need} sections: lower peaks.snr or peaks.min_section_fraction.")
        # matrix ions
        pol = run.mode_def(m)["polarity"]
        mx = qc.matrix_ions(qc.matrix_for(run, m), pol, 0, 1e9)
        var["is_matrix"] = False
        var["matrix_ion"] = ""
        for _, x in mx.iterrows():
            for iso in (0, 1, 2):
                t = x.mz + iso * chem.C13_SHIFT
                hit = (np.abs(var["mz"] - t) / t * 1e6) <= max(align, 5)
                var.loc[hit, "is_matrix"] = True
                var.loc[hit, "matrix_ion"] = f"{x['name']}" + (f" M+{iso}" if iso else "")
        # sprayed internal standards: not tissue lipids; set aside (with their 13C isotopes), but listed
        ist = qc.internal_standard_ions(run.get("internal_standards"), pol)
        var["is_internal_standard"] = False
        var["internal_standard"] = ""
        for _, x in ist.iterrows():
            for iso in (0, 1, 2):
                t = x.mz + iso * chem.C13_SHIFT
                hit = (np.abs(var["mz"] - t) / t * 1e6) <= max(align, 5)
                var.loc[hit, "is_internal_standard"] = True
                var.loc[hit, "internal_standard"] = f"{x['name']} {x['adduct']}" + (f" M+{iso}" if iso else "")
        # windows
        if P.get("window", "fwhm") == "fwhm" and not binned and var["fwhm_ppm"].notna().any():
            half = 0.5 * float(P.get("window_fwhm_factor", 1.0)) * var["fwhm_ppm"].fillna(var["fwhm_ppm"].median())
            half = np.maximum(half, align / 2)
            wmode = f"+-{float(P.get('window_fwhm_factor', 1.0))} x FWHM/2 (at least align/2)"
        else:
            half = pd.Series(max(float(P.get("window_ppm", 10)), align), index=var.index)
            wmode = f"+-{float(half.iloc[0]):.1f} ppm"
        lo, hi = spectra.ppm_windows(var["mz"].to_numpy(), half.to_numpy())
        lo, hi = spectra.clip_windows(var["mz"].to_numpy(), lo, hi)
        var["lo"], var["hi"] = lo, hi
        if len(var) > int(P.get("max_peaks", 3000)):
            keep = var["median_height"].rank(ascending=False) <= int(P.get("max_peaks", 3000))
            var = var[keep | var["is_matrix"] | var["is_internal_standard"]].reset_index(drop=True)
            lo, hi = var["lo"].to_numpy(), var["hi"].to_numpy()
        # 4. integrate
        Xs, obs_parts, off_sum, off_n = [], [], np.zeros(len(var)), 0
        for _, f in fq.iterrows():
            lab = np.load(qdir / "files" / f"{f.file_key}.npz")
            r = SlideReader(run.data_path(files.loc[files["file"] == f["file"], "file"].iloc[0]), log)
            sh = 1 + offsets[f.file_key] * 1e-6
            flo, fhi = lo * sh, hi * sh
            tissue = np.flatnonzero(lab["lab_spec"] > 0)
            rng = np.random.default_rng(int(run.get("runtime.seed", 0)))
            offp = np.flatnonzero(lab["lab_spec"] == 0)
            offp = np.sort(rng.choice(offp, min(2000, len(offp)), replace=False)) if len(offp) else offp
            want = np.sort(np.concatenate([tissue, offp]))
            X = np.zeros((len(want), len(var)), np.float32)
            pos = {int(i): k for k, i in enumerate(want)}
            if r.shares_mz_axis:
                axis = r.mz_axis()
                for idx, block in r.iter_blocks(indices=want, chunk=chunk):
                    X[[pos[int(i)] for i in idx]] = spectra.window_sums_block(axis, block, flo, fhi)
            else:
                for i, mz, it in r.iter_spectra(indices=want, log=log, every=every):
                    X[pos[i]] = spectra.window_sums(mz, it, flo, fhi)
            is_t = np.isin(want, tissue)
            off_sum += X[~is_t].sum(axis=0)
            off_n += int((~is_t).sum())
            Xt = X[is_t]
            ti = want[is_t]
            sid = lab["sample_ids"]
            ls = lab["lab_spec"][ti]
            o = pd.DataFrame({"sample_id": sid[ls - 1], "file_key": f.file_key, "section": ls,
                              "x": lab["coords"][ti, 0], "y": lab["coords"][ti, 1], "core": lab["core_spec"][ti],
                              "tic": lab["tic"][ti], "tic_nonmatrix": np.clip(lab["tic"][ti] - lab["matrix"][ti], 0, None)})
            keep = o["sample_id"].isin(secs["sample_id"]).to_numpy()
            Xs.append(Xt[keep]); obs_parts.append(o[keep])  # noqa: E702
            r.close()
            log.mem(f"[{m}] {f.file_key}: {int(keep.sum())} tissue pixels integrated")
        X = np.vstack(Xs)
        obs = pd.concat(obs_parts, ignore_index=True)
        # 5. background / presence
        off_mean = off_sum / max(1, off_n)
        thr = np.maximum(3 * off_mean, 1e-9)
        var["off_tissue_mean"] = off_mean
        var["tissue_mean"] = X.mean(axis=0)
        var["off_on_ratio"] = off_mean / np.maximum(var["tissue_mean"], 1e-12)
        var["frac_pixels"] = (X > thr).mean(axis=0)
        minf = float(P.get("min_pixel_fraction", 0.01))
        drop_rare = var["frac_pixels"] < minf
        aside = var["is_matrix"] | var["is_internal_standard"]
        keep = ~(drop_rare | aside)
        log.info(f"[{m}] {len(var)} consensus peaks: {int(var['is_matrix'].sum())} matrix ions and "
                 f"{int(var['is_internal_standard'].sum())} internal-standard ions set aside, "
                 f"{int((drop_rare & ~aside).sum())} above background in < {minf:.0%} of pixels; {int(keep.sum())} kept")
        isd = var[var["is_internal_standard"]]
        if len(isd):
            isd[["mz", "internal_standard", "n_sections", "tissue_mean", "off_tissue_mean", "frac_pixels"]].to_csv(
                out / "internal_standards_found.csv", index=False)
        if len(ist):
            found = {n.split(" M+")[0] for n in isd["internal_standard"]}
            log.info(f"[{m}] internal standards found: {len(found)} of {len(ist)} ions ("
                     + ", ".join(sorted(found)) + ")" if found else f"[{m}] none of the {len(ist)} internal-standard ions was found")
        var.to_csv(out / "peaks_all.csv", index_label="peak_index")
        v = var[keep].reset_index(drop=True)
        v.index = [f"mz_{x:.4f}" for x in v["mz"]]
        v.index.name = "peak_id"
        obs.index = [f"{a}_{x}_{y}" for a, x, y in zip(obs["sample_id"], obs["x"], obs["y"])]
        obs["group"] = obs["sample_id"].map(secs.set_index("sample_id")["group"])
        A = ad.AnnData(X[:, keep.to_numpy()], obs=obs, var=v)
        A.uns.update({"mode": m, "recalibrated": recal, "align_ppm": align, "window": wmode,
                      "pixel_size_um": (design.get("pixel_size_um") or {}).get(m), "file_offsets_ppm": offsets})
        A.write_h5ad(out / "matrix_raw.h5ad", compression="gzip")
        v.to_csv(out / "peaks.csv")
        fig, axes = plt.subplots(1, 2, figsize=(figs.FULL, figs.FULL * 0.3), gridspec_kw={"width_ratios": [2.2, 1]})
        axes[0].vlines(v["mz"], 0, v["median_height"], lw=0.5, color=figs.OKABE_ITO[0], label="kept peaks")
        mxv = var[var["is_matrix"]]
        if len(mxv):
            axes[0].vlines(mxv["mz"], 0, mxv["median_height"], lw=0.5, color=figs.OKABE_ITO[3], label="matrix ions (set aside)")
        axes[0].set_xlabel("m/z"); axes[0].set_ylabel("Median peak height (a.u.)")  # noqa: E702
        axes[0].legend(loc="upper right")
        axes[1].hist(v["frac_pixels"], bins=30, color=figs.GREY, edgecolor="white", linewidth=0.3)
        axes[1].set_xlabel("Tissue pixels above background (fraction)"); axes[1].set_ylabel("Peaks")  # noqa: E702
        figs.panel_labels(axes)
        figs.save(fig, out / "figures" / "peak_overview.png",
                  source=var[["mz", "median_height", "n_sections", "frac_pixels", "off_on_ratio", "is_matrix", "matrix_ion", "is_internal_standard", "internal_standard"]],
                  legend=f"Consensus peak list ({m} mode). (a) Median height on section mean spectra of the {len(v)} peaks kept "
                         f"(blue) and the matrix ions set aside (purple). (b) Fraction of tissue pixels in which each kept peak "
                         f"is above background (3 x its off-tissue mean).")
        summary[m] = {"peaks": int(len(v)), "pixels": int(X.shape[0]), "matrix_ions": int(var["is_matrix"].sum()),
                      "internal_standard_ions": int(var["is_internal_standard"].sum()), "matrix_formula": qc.matrix_for(run, m),
                      "align_ppm": align, "recalibrated": recal}
    run.write_json(summary, run.step_dir() / "summary.json")
    run.provenance({"peaks": P})


if __name__ == "__main__":
    main()
