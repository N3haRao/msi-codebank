"""MS02: find the tissue in every file, split it into its sections, check mass accuracy.

Per mode and file, two passes over the spectra:
  1. total ion current (TIC) and matrix-ion signal per pixel -> tissue mask -> n sections
     (n = how many sheet rows name this file), numbered along the slide as in the sheet
  2. mean spectrum of each section and of the off-tissue pixels
Then, on the mean spectra: mass error of known abundant lipids (calibrants) per section,
the per-file m/z offset (used by MS03 to recalibrate) and the tolerance for annotation.

Writes, per mode: sections.csv, calibrants.csv, mass_accuracy.json, files/<file>.npz
(pixel labels), meanspec/<file>.npz, figures/ (TIC, sections with their sample names,
mean spectra, mass error).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from msicb import figs, qc, sections, sheet, spectra
from msicb.figs import plt
from msicb.imzml_io import SlideReader
from msicb.run import step_main


def main():
    run = step_main("MS02_tissue_qc", __doc__)
    log = run.log
    df = pd.read_csv(run.prev("MS01_validate_inputs", "sample_sheet.csv"), dtype=str, keep_default_na=False)
    design = run.read_json(run.prev("MS01_validate_inputs", "design.json"))
    files = pd.read_csv(run.prev("MS01_validate_inputs", "files.csv"))
    gc = design["group_column"]
    gcol = figs.group_colors(design["groups"], design["control"])
    T = run.get("tissue") or {}
    Q = run.get("qc") or {}
    chunk = int(run.get("runtime.spectra_chunk", 2000))
    every = int(run.get("runtime.log_memory_every", 20000))
    nw = int(run.get("peaks.noise_window", 401))
    search = float(Q.get("calibrant_search_ppm", 50))
    summary = {}
    for m in run.modes:
        col = sheet.file_column(m)
        if col not in df.columns:
            continue
        D = run.mode_def(m)
        px_um = (design.get("pixel_size_um") or {}).get(m)
        out = run.step_dir(None, m)
        fm = files[files["mode"] == m].reset_index(drop=True)
        sec_rows, cal_rows, file_rows = [], [], []
        for i, frow in fm.iterrows():
            key = qc.file_key(i + 1, frow["file"])
            rows = df[df[col] == frow["file"]].copy()
            rows["section_n"] = pd.to_numeric(rows["section"], errors="coerce").fillna(1).astype(int) \
                if "section" in rows else 1
            n = len(rows)
            log.info(f"[{m}] {frow['file']}: {n} section(s)")
            r = SlideReader(run.data_path(frow["file"]), log)
            stype = frow.get("spectrum_type", "profile")
            lo, hi = float(frow["mz_min"]), float(frow["mz_max"])
            mx = qc.matrix_ions(qc.matrix_for(run, m), D["polarity"], lo, hi)
            ist = qc.internal_standard_ions(run.get("internal_standards"), D["polarity"], lo, hi)
            # matrix ions and sprayed internal standards cover the glass too: left out of the tissue signal
            bg_mz = np.concatenate([mx["mz"].to_numpy(float), ist["mz"].to_numpy(float)])
            mlo, mhi = spectra.ppm_windows(bg_mz, search)
            tic, win = spectra.stream_pixel_sums(r, mlo, mhi, chunk, log, every)
            msum = win.sum(axis=1) if win.shape[1] else np.zeros(r.n)
            nonmatrix = np.clip(tic - msum, 0, None)
            sig = r.to_image(nonmatrix if T.get("signal", "nonmatrix_tic") == "nonmatrix_tic" else tic)
            mask, thr, method = sections.tissue_mask(sig, float(T.get("smooth_sigma_px", 1)), int(T.get("min_object_px", 50)),
                                                     int(T.get("close_radius_px", 2)), T.get("threshold_method", "auto"))
            cuts = (T.get("manual_cuts") or {}).get(frow["file"]) or (T.get("manual_cuts") or {}).get(r.path.name)
            sp = sections.split(mask, n, T.get("split_axis", "auto"), cuts)
            if sp["n_found"] != n:
                log.warning(f"{frow['file']}: found {sp['n_found']} section(s), the sheet lists {n} ({sp['how']}). "
                            "Check figures/sections_*.png; set tissue.manual_cuts for this file if needed.")
            lab_img = sp["labels"]
            core_img = sections.eroded(lab_img, int(T.get("erode_edge_px", 1)))
            yx = (r.coords[:, 1] - 1, r.coords[:, 0] - 1)
            lab_spec, core_spec = lab_img[yx], core_img[yx] > 0
            sid_of = dict(zip(rows["section_n"], rows["sample_id"]))
            (out / "files").mkdir(exist_ok=True)
            np.savez_compressed(out / "files" / f"{key}.npz",
                                labels=lab_img, core=core_img, lab_spec=lab_spec, core_spec=core_spec,
                                coords=r.coords, tic=tic, matrix=msum, mask=mask,
                                sample_ids=np.array([sid_of.get(k, "") for k in range(1, n + 1)]))
            # pass 2: mean spectra
            names = np.array(["off"] + [f"s{k}" for k in range(1, n + 1)], dtype=object)
            labels = names[lab_spec]
            groups = [g for g in names if (labels == g).any()]
            grid = None
            if not r.shares_mz_axis:
                bin_ppm = float(Q.get("bin_ppm", 2.0))
                grid = spectra.PpmGrid(lo, hi, bin_ppm)
            axis, means = spectra.stream_mean_spectra(r, labels, groups, grid, chunk, log, every,
                                                      max_pixels_per_group=int(Q.get("max_pixels_meanspec", 20000)),
                                                      profile=stype == "profile")
            (out / "meanspec").mkdir(exist_ok=True)
            np.savez_compressed(out / "meanspec" / f"{key}.npz", axis=axis, spectrum_type=stype,
                                binned=grid is not None, **means)
            cal = qc.calibrants(D.get("analyte", "lipid"), D["polarity"], lo, hi, Q.get("calibrants"))
            for k in range(1, n + 1):
                g = f"s{k}"
                sel = lab_spec == k
                sec_rows.append({"sample_id": sid_of.get(k, ""), "file": frow["file"], "file_key": key, "section": k,
                                 "group": rows.set_index("section_n")[gc].get(k, ""), "n_pixels": int(sel.sum()),
                                 "n_core_pixels": int((core_spec & sel).sum()),
                                 "area_mm2": float(sel.sum() * (px_um / 1000) ** 2) if px_um else None,
                                 "median_tic": float(np.median(tic[sel])) if sel.any() else None,
                                 "median_matrix": float(np.median(msum[sel])) if sel.any() and msum.any() else None,
                                 "found": bool(sel.sum() >= int(Q.get("min_section_pixels", 100)))})
                if g not in means:
                    continue
                for _, c in cal.iterrows():
                    hit = spectra.find_ion(axis, means[g], c.mz, search, nw)
                    cal_rows.append({"file_key": key, "sample_id": sid_of.get(k, ""), "name": c["name"], "adduct": c.adduct,
                                     "theoretical_mz": c.mz, **({"mz": np.nan, "ppm_error": np.nan, "snr": 0.0,
                                                                 "fwhm_ppm": np.nan, "height": 0.0} if hit is None else hit)})
            file_rows.append({"file": frow["file"], "file_key": key, "n_spectra": r.n, "split": sp["how"],
                              "split_axis": sp["axis"], "n_sections_found": sp["n_found"], "n_sections_sheet": n,
                              "tissue_threshold_method": method, "n_off_tissue": int((lab_spec == 0).sum()),
                              "spectrum_type": stype})
            _figures(run, out, key, frow["file"], r, tic, msum, nonmatrix, lab_img, rows, gc, gcol, axis, means, px_um, mx)
            r.close()
        cal_df = pd.DataFrame(cal_rows)
        sec_df = pd.DataFrame(sec_rows)
        sec_df.to_csv(out / "sections.csv", index=False)
        cal_df.to_csv(out / "calibrants.csv", index=False)
        pd.DataFrame(file_rows).to_csv(out / "files_qc.csv", index=False)
        min_snr = float(Q.get("calibrant_min_snr", 10))
        good = cal_df[cal_df["snr"] >= min_snr] if len(cal_df) else cal_df
        floor = float(Q.get("ppm_floor", 2))
        per_file = good.groupby("file_key")["ppm_error"].median().to_dict() if len(good) else {}
        recal = good["ppm_error"] - good["file_key"].map(per_file) if len(good) else pd.Series(dtype=float)
        tol_raw = qc.tolerance(good["ppm_error"].to_numpy() if len(good) else np.array([]), floor)
        tol_rec = qc.tolerance(recal.to_numpy(), floor)
        ma = {"n_calibrant_hits": int(len(good)), "calibrants_tried": int(cal_df["name"].nunique()) if len(cal_df) else 0,
              "per_file_offset_ppm": per_file, "median_ppm": tol_raw["median_ppm"],
              "robust_sd_raw_ppm": tol_raw["robust_sd_ppm"], "robust_sd_recal_ppm": tol_rec["robust_sd_ppm"],
              "tol_raw_ppm": tol_raw["tol_raw_ppm"], "tol_recalibrated_ppm": tol_rec["tol_recalibrated_ppm"]}
        run.write_json(ma, out / "mass_accuracy.json")
        if len(good) < 3:
            log.warning(f"[{m}] only {len(good)} calibrant hits with SNR >= {min_snr}: no recalibration, and the "
                        "annotation tolerance falls back to annotation.ppm_fallback.")
        else:
            log.info(f"[{m}] mass error median {tol_raw['median_ppm']:+.2f} ppm, spread {tol_raw['robust_sd_ppm']:.2f} ppm "
                     f"({tol_rec['robust_sd_ppm']:.2f} after per-file recalibration)")
        if len(good):
            fig, ax = plt.subplots(figsize=(figs.SINGLE, figs.SINGLE * 0.6))
            for j, (k, g) in enumerate(good.groupby("file_key")):
                ax.scatter(g.theoretical_mz, g.ppm_error, s=8, color=figs.OKABE_ITO[j % 8], label=k, alpha=0.85,
                           edgecolors="none")
                ax.axhline(per_file[k], color=figs.OKABE_ITO[j % 8], lw=0.5, ls=":")
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xlabel("m/z"); ax.set_ylabel("Mass error (ppm)")  # noqa: E702
            ax.legend(fontsize=5, ncol=2, loc="best", markerscale=1.2)
            figs.save(fig, out / "figures" / "mass_error.png", source=good[["file_key", "sample_id", "name", "adduct",
                                                                              "theoretical_mz", "mz", "ppm_error", "snr"]],
                      legend=f"Mass error of known abundant lipids (calibrants) on each section's mean spectrum ({m} mode), "
                             f"coloured by file; dotted lines, each file's median error, removed before peak alignment "
                             f"(recalibration). Calibrants with signal-to-noise >= {min_snr:g} shown.")
        summary[m] = {"sections": int(sec_df["found"].sum()) if len(sec_df) else 0, "sections_in_sheet": len(sec_df),
                      "files": len(file_rows), **{k: ma[k] for k in ("median_ppm", "robust_sd_raw_ppm", "tol_recalibrated_ppm")}}
        missing = sec_df[~sec_df["found"]]["sample_id"].tolist() if len(sec_df) else []
        if missing:
            log.warning(f"[{m}] sections not found or too small (left out): {', '.join(missing)}")
    run.write_json(summary, run.step_dir() / "summary.json")
    run.provenance({"tissue": T, "qc": Q, "matrix": {m: qc.matrix_for(run, m) for m in run.modes},
                    "internal_standards": run.get("internal_standards")})


def _figures(run, out, key, fname, r, tic, msum, nonmatrix, lab_img, rows, gc, gcol, axis, means, px_um, mx):
    from matplotlib.colors import ListedColormap

    import pandas as pd
    d = out / "figures"
    n = len(rows)
    h, w = lab_img.shape
    width = figs.FULL if w > 1.4 * h else figs.ONE_HALF
    fig, axes = plt.subplots(1, 2, figsize=(width, width / 2 * h / w + 0.3))
    im = axes[0].imshow(np.log1p(r.to_image(tic)), cmap="magma")
    figs.colorbar(fig, im, axes[0], "log(1 + total ion current)")
    axes[1].imshow(np.log1p(r.to_image(nonmatrix)), cmap="Greys_r")
    sid = dict(zip(rows["section_n"], rows["sample_id"]))
    grp = dict(zip(rows["section_n"], rows[gc]))
    cols = [gcol.get(grp.get(k, ""), figs.GREY) for k in range(1, n + 1)]
    show = np.ma.masked_equal(lab_img.astype(float), 0)
    axes[1].imshow(show, cmap=ListedColormap(cols), vmin=0.5, vmax=n + 0.5, alpha=0.45)
    for k in range(1, n + 1):
        yy, xx = np.nonzero(lab_img == k)
        if len(yy):
            axes[1].text(xx.mean(), yy.mean(), f"{k}\n{sid.get(k, '?')}\n{grp.get(k, '')}", ha="center", va="center",
                         fontsize=5, weight="bold", bbox=dict(facecolor="white", alpha=0.85, lw=0, boxstyle="round,pad=0.2"))
    for ax in axes:
        figs.image_axes(ax)
        figs.scalebar(ax, px_um)
    figs.panel_labels(axes, x=0.0)
    figs.save(fig, d / f"sections_{key}.png", legend=(
        f"Tissue sections in {fname}. (a) Total ion current per pixel (log scale). (b) Ion current without matrix ions "
        "(greyscale) with the sections found, numbered along the slide and labelled with the sample and group the sample "
        "sheet gives each number; check these against the slide layout. Scale bar, 1 mm."))
    fig, ax = plt.subplots(figsize=(figs.FULL, figs.FULL * 0.3))
    src = {}
    for g, sp in means.items():
        k = 0 if g == "off" else int(g[1:])
        lbl = "off tissue" if g == "off" else f"{sid.get(k, g)} ({grp.get(k, '')})"
        col = figs.GREY if g == "off" else cols[k - 1]
        x, y = figs.decimate(axis, sp)
        ax.plot(x, y, lw=0.4, color=col, label=lbl, alpha=0.85)
        src[lbl] = sp
    for j, (_, x) in enumerate(mx.iterrows()):
        ax.axvline(x.mz, color=figs.OKABE_ITO[3], lw=0.4, ls="--", label="matrix ions" if j == 0 else None)
    ax.set_xlabel("m/z"); ax.set_ylabel("Mean intensity (a.u.)")  # noqa: E702
    ax.legend(ncol=4, fontsize=5)
    figs.save(fig, d / f"mean_spectra_{key}.png", source=pd.DataFrame({"mz": axis, **src}).iloc[::max(1, len(axis) // 50000)],
              legend=f"Mean spectrum of each section and of the off-tissue pixels in {fname}; dashed lines, matrix ions. "
                     "Spectra are max-pooled for display.")


if __name__ == "__main__":
    main()
