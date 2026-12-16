"""MS01: check the sample sheet, every imzML file and the design before anything heavy runs.

Writes
  sample_sheet.csv   the sheet as used (one row per section)
  files.csv          one row per mode and file: spectra, storage, profile/centroid, m/z range, pixel size
  design.json        groups, control and case, paired or unpaired, replicates per group
  validation.json    errors (stop the run) and warnings, in plain sentences
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from msicb import sheet
from msicb.imzml_io import SlideReader, detect_profile, read_header, summarize_header
from msicb.run import step_main


def main():
    run = step_main("MS01_validate_inputs", __doc__)
    log = run.log
    out = run.step_dir()
    df = sheet.load(run.dir / "inputs" / "sample_sheet.csv")
    modes = run.modes
    gc = run.get("design.group_column", "group")
    errors, warnings = sheet.check(df, modes, gc)
    files = []
    pixel = {}
    if not errors:
        for m in modes:
            col = sheet.file_column(m)
            if col not in df.columns:
                continue
            pol = run.mode_def(m).get("polarity")
            for f in sorted(set(df[col]) - {""}):
                p = run.data_path(f)
                rec = {"mode": m, "file": f, "path": str(p), "n_sections": int((df[col] == f).sum())}
                if not p.exists():
                    errors.append(f"{m}: file not found: {f} (looked at {p}).")
                    files.append(rec)
                    continue
                try:
                    h = summarize_header(read_header(p))
                    r = SlideReader(p)
                    rng = np.random.default_rng(0)
                    idx = rng.choice(r.n, min(20, r.n), replace=False)
                    g = [detect_profile(*r.spectrum(int(i))) for i in idx]
                    frac = np.nanmedian([x["shoulder_fraction"] for x in g])
                    mzs = [r.read_mz(int(i)) for i in idx]
                    lo = float(min(x.min() for x in mzs if len(x))); hi = float(max(x.max() for x in mzs if len(x)))  # noqa: E702
                    rows, cols = r.image_shape()
                    rec.update(n_spectra=r.n, image_rows=rows, image_cols=cols,
                               storage="continuous" if r.shares_mz_axis else "processed",
                               spectrum_type="profile" if frac > 0.5 else "centroid",
                               spectrum_type_header=h.get("spectrum_type_header"),
                               polarity_header=h.get("polarity_header"), mz_min=lo, mz_max=hi,
                               pixel_size_um=_num(h.get("pixel_size_x_um")), compressed=r.compressed)
                    r.close()
                    if rec["polarity_header"] and pol and pol not in str(rec["polarity_header"]).lower():
                        warnings.append(f"{m}: {f} says {rec['polarity_header']} in its header, but mode '{m}' is {pol}.")
                    if rec["n_spectra"] < 100:
                        warnings.append(f"{m}: {f} has only {rec['n_spectra']} spectra.")
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{m}: could not read {f}: {e}")
                files.append(rec)
            fm = pd.DataFrame([x for x in files if x["mode"] == m])
            px = run.get("acquisition.pixel_size_um")
            if px:
                pixel[m] = float(px)
            elif "pixel_size_um" in fm and fm["pixel_size_um"].notna().any():
                pixel[m] = float(fm["pixel_size_um"].dropna().median())
                if fm["pixel_size_um"].dropna().nunique() > 1:
                    warnings.append(f"{m}: files have different pixel sizes ({', '.join(map(str, fm['pixel_size_um'].dropna().unique()))}).")
            else:
                pixel[m] = None
                warnings.append(f"{m}: no pixel size in the file headers and none in acquisition.pixel_size_um: "
                                "images get no scale bar and areas are in pixels.")
    try:
        from msicb import qc
        for m in modes:
            qc.internal_standard_ions(run.get("internal_standards"), run.mode_def(m).get("polarity", "negative"))
    except (ValueError, KeyError) as e:
        errors.append(f"internal_standards: {e}")
    design = None
    if not errors:
        try:
            design = sheet.design(df, run.get("design") or {})
        except ValueError as e:
            errors.append(str(e))
    if design:
        nmin = min(design["n_per_group"].get(g, 0) for g in (design["control"], design["case"]) if g)
        need = int(run.get("differential.min_replicates", 3))
        if design["case"] and nmin < need:
            warnings.append(f"Only {nmin} {design['unit']} in the smallest group: below {need}, groups are described but not tested.")
        design["pixel_size_um"] = pixel
        ctx, cnotes = sheet.resolve_context(df, run.get("species"), run.get("tissue_type"))
        design.update(ctx)
        design["notes"] += cnotes
        if ctx["species"] == "mouse" and ctx["tissue_type"] == "brain":
            design["notes"].append("Mouse brain: sections will be registered to the Allen mouse brain atlas (MS07) "
                                   "and lipid names scored against published mouse brain lipidomes (MS04).")
        for n in design["notes"]:
            log.info(n)
    df.to_csv(out / "sample_sheet.csv", index=False)
    pd.DataFrame(files).to_csv(out / "files.csv", index=False)
    run.write_json(design or {}, out / "design.json")
    run.write_json({"errors": errors, "warnings": warnings}, out / "validation.json")
    for w in warnings:
        log.warning(w)
    if errors:
        for e in errors:
            log.error(e)
        run.fail(f"{len(errors)} problem(s) with the inputs; nothing else was run.")
    log.info(f"{len(df)} sections, {len(files)} files, groups {design['n_per_group']}, "
             f"{'paired by ' + design['pair_by'] if design['paired'] else 'unpaired'}")
    run.provenance({"design": run.get("design"), "modes": run.get("modes")})


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    main()
