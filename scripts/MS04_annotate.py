"""MS04: candidate names for every peak (lipid sum compositions, adducts, mass error).

Library: lipid classes generated from reference/lipid_classes.yaml (exact formulas), kept only
when LIPID MAPS has the formula (if LIPID MAPS is cached). Metabolite modes add the curated
small-molecule list (or HMDB when cached). Unnamed peaks get a second pass against all of
LIPID MAPS / SwissLipids when cached. Tolerance: from the calibrant spread measured in MS02.

Flags: ambiguous (several compositions fit), isotope (13C peak of a lower peak), type II
overlap (M+2 of the species one double bond up). Brain extras: names are scored against
published mouse-brain lipidomes (reference/lamanno2026) when the tissue is brain.

Writes per mode: annotations.csv (one row per MS03 peak), figures/annotation_overview.png.
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from msicb import annotate, evidence, figs, refdb
from msicb.figs import plt
from msicb.run import step_main


def tolerance(run, m: str, recal: bool, log) -> tuple[float, str]:
    A = run.get("annotation") or {}
    if A.get("ppm_tolerance"):
        return float(A["ppm_tolerance"]), "annotation.ppm_tolerance"
    ma = run.read_json(run.prev("MS02_tissue_qc", m, "mass_accuracy.json"), {})
    key = "tol_recalibrated_ppm" if recal else "tol_raw_ppm"
    if ma.get(key):
        return float(ma[key]), f"calibrant spread ({key})"
    log.warning(f"[{m}] no mass accuracy measured: tolerance = annotation.ppm_fallback")
    return float(A.get("ppm_fallback", 5)), "annotation.ppm_fallback"


def main():
    run = step_main("MS04_annotate", __doc__)
    log = run.log
    A = run.get("annotation") or {}
    lmsd = refdb.cached_table(run, "lipidmaps")
    if lmsd is None:
        log.info("LIPID MAPS is not cached: class-rule compositions are not filtered (scripts/setup_references.py --download)")
    lib_lip = annotate.build_lipid_library(lmsd, log)
    ext = None
    if A.get("second_pass", True):
        ext = annotate.build_extended_library(lmsd, refdb.cached_table(run, "swisslipids"), log)
        ext = ext if ext is not None and len(ext) else None
        mo = A.get("mammalian_only", "auto")
        if ext is not None and (mo is True or (mo == "auto" and run.context()["species"] in annotate.MAMMALS)):
            ext = annotate.mammalian_only(ext, log)
        elif ext is not None and mo == "auto":
            log.info(f"species '{run.context()['species']}': the second pass keeps every database class "
                     "(annotation.mammalian_only: true limits it to mammalian lipid classes)")
    be = A.get("brain_evidence", "auto")
    brain = (be is True) or (be == "auto" and run.context()["tissue_type"] == "brain")
    ref = evidence.load(annotate.REF / "lamanno2026") if brain else None
    resolver = (lambda names: ref.resolve(names, float(A.get("brain_molar_fraction", 0.8)))) if ref is not None else None
    summary = {}
    for m in run.modes:
        p = run.prev("MS03_peaks", m, "matrix_raw.h5ad")
        if not p.exists():
            continue
        out = run.step_dir(None, m)
        a = ad.read_h5ad(p, backed="r")
        var = a.var.copy()
        recal = bool(a.uns.get("recalibrated", False))
        a.file.close()
        D = run.mode_def(m)
        lib = lib_lip
        if D.get("analyte") == "metabolite":
            lib = pd.concat([lib_lip, annotate.build_metabolite_library(run, log)], ignore_index=True)
        elif A.get("curated_metabolites_in_lipid_modes", True):
            # small, well-known metabolites (e.g. glycerophosphoinositol, a CLN3 hallmark) also ionize in lipid runs
            lib = pd.concat([lib_lip, annotate.build_metabolite_library(run, log, curated_only=True)], ignore_index=True)
        ions = annotate.ion_table(lib, D["polarity"], A["adducts"])
        tol, src = tolerance(run, m, recal, log)
        nmax = int(A.get("max_candidates_reported", 5))
        use_lm = bool(A.get("lipidmaps_filter", True)) and lmsd is not None
        ann = annotate.match_peaks(var[["mz"]], ions, tol, use_lm, nmax, resolver=resolver)
        n1 = int((ann["annotation"] != "").sum())
        n2 = 0
        if ext is not None:
            todo = ann.index[ann["annotation"] == ""]
            if len(todo):
                a2 = annotate.match_peaks(var.loc[todo, ["mz"]], annotate.ion_table(ext, D["polarity"], A["adducts"]),
                                          tol, False, nmax, resolver=resolver)
                hit = a2.index[a2["annotation"] != ""]
                ann.loc[hit, a2.columns] = a2.loc[hit].to_numpy()
                n2 = len(hit)
        iso = annotate.isotope_flags(var["mz"].to_numpy(), var["median_height"].to_numpy(), max(tol, 3.0))
        iso.index = var.index
        res = pd.concat([var[["mz", "median_height", "n_sections", "frac_pixels", "off_on_ratio"]], ann, iso], axis=1)
        if ref is not None:
            ev = pd.DataFrame([ref.score(n, mz, 5.0, 4.0, D["polarity"]) if n else
                               {"evidence_score": np.nan, "confidence_tier": "", "evidence_sources": "", "evidence_note": ""}
                               for n, mz in zip(res["annotation"], res["mz"])], index=res.index)
            res = pd.concat([res, ev], axis=1)
        base = pd.Series(np.where(res["annotation"] != "", res["annotation"] + " " + res["adduct"],
                                  [f"m/z {x:.4f}" for x in res["mz"]]), index=res.index)
        base[res["ambiguous"].astype(bool)] += " *"
        by_mz = dict(zip(res["mz"].round(6), res.index))
        labels = []
        for pid, row in res.iterrows():
            k, cur = 0, row
            while cur["is_isotope"] and k < 5 and round(cur["isotope_of_mz"], 6) in by_mz:
                k += 1
                cur = res.loc[by_mz[round(cur["isotope_of_mz"], 6)]]
            labels.append(f"M+{k} of {base[cur.name]}" if k else base[pid])
        res["label"] = labels
        res["tolerance_ppm"] = tol
        res.index.name = "peak_id"
        res.to_csv(out / "annotations.csv")
        named = res[(res["annotation"] != "") & ~res["is_isotope"]]
        log.info(f"[{m}] {len(res)} peaks, tolerance {tol:.2f} ppm ({src}): {n1} named by class rules, {n2} by the "
                 f"database second pass; {int(res['is_isotope'].sum())} isotopes, {int(res['ambiguous'].sum())} ambiguous")
        fig, axes = plt.subplots(1, 2, figsize=(figs.FULL, figs.FULL * 0.32), gridspec_kw={"width_ratios": [1, 1.7]})
        axes[0].hist(named["ppm_error"], bins=30, color=figs.GREY, edgecolor="white", linewidth=0.3)
        axes[0].axvline(0, color="k", lw=0.5)
        axes[0].set_xlabel("Mass error of the best match (ppm)"); axes[0].set_ylabel("Peaks")  # noqa: E702
        md = res["mz"] - np.floor(res["mz"])
        cls = res["lipid_class"].replace("", "Unannotated")
        order = sorted(cls.unique(), key=lambda c: (c == "Unannotated", -int((cls == c).sum())))
        for k, c in enumerate(order):
            sel = cls == c
            axes[1].scatter(res["mz"][sel], md[sel], s=6, color="0.8" if c == "Unannotated" else plt.get_cmap("tab20")(k % 20),
                            label=c, edgecolors="none")
        axes[1].set_xlabel("m/z"); axes[1].set_ylabel("Mass defect (m/z minus nominal mass)")  # noqa: E702
        axes[1].legend(ncol=2, fontsize=5, bbox_to_anchor=(1.01, 1), loc="upper left", markerscale=1.3)
        figs.panel_labels(axes)
        figs.save(fig, out / "figures" / "annotation_overview.png",
                  source=res.reset_index()[["peak_id", "mz", "label", "lipid_class", "ppm_error", "is_isotope", "ambiguous"]],
                  legend=f"Annotation of the {len(res)} peaks ({m} mode). (a) Mass error of the best database match of the "
                         f"{len(named)} named monoisotopic peaks (tolerance ±{tol:.1f} ppm, from the calibrant spread). (b) Mass "
                         "defect plot coloured by lipid class; species of one class fall on lines set by chain length and "
                         "unsaturation. Grey, unannotated peaks.")
        dbs = (["LIPID MAPS (composition filter and second pass)"] if lmsd is not None else []) + \
              (["SwissLipids (second pass)"] if refdb.cached_table(run, "swisslipids") is not None and ext is not None else []) + \
              ([f"HMDB" if (run.cache_root / "hmdb" / "hmdb.parquet").exists() and run.get("annotation.metabolite_db", "auto") in ("auto", "hmdb")
                else "curated metabolite list"] if D.get("analyte") == "metabolite" else []) + \
              (["Lipid Brain Atlas mouse brain evidence (La Manno lab, CC BY 4.0)"] if ref is not None else [])
        summary[m] = {"databases": dbs, "peaks": len(res), "named": int(len(named)), "tolerance_ppm": tol, "tolerance_source": src,
                      "lipidmaps_filter": use_lm, "second_pass": n2, "brain_evidence": ref is not None}
    run.write_json(summary, run.step_dir() / "summary.json")
    run.provenance({"annotation": A, **run.context()})


if __name__ == "__main__":
    main()
