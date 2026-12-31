"""MS08: compare the groups, per region, with sections (or animals) as the replicates.

For each mode and region (MS07): every section's region pixels -> one mean normalised
intensity per peak; sections of one animal averaged when design.replicate_column is set; log2;
then the paired or unpaired tests of msicb/de.py. Features tested:
  peaks    every non-isotope peak; the FDR family (q) holds the annotated or spatially
           structured ones (differential.peak_family)
  classes  sum of the named peaks of each lipid class (ambiguous across classes left out)
  ratios   class ratios from differential.ratios, within each section and region
significant = q < differential.fdr_alpha (moderated test when differential.moderated).
In every region, log2fc_<method> / p_<method> repeat the test under the other normalisations
(normalization.methods). normalisation_check = "differs" marks significant peaks whose change under
median normalisation is less than half as large or in the other direction: possibly a side effect
of other abundant ions changing the TIC (when a lipid that dominates a region goes down, everything
else there looks up). Check those before reporting them.

Writes per mode: results_peaks.csv, results_classes.csv, unit_values.csv.gz (the per-section
values every test used), summary in summary.json.
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from msicb import de, pixels
from msicb.run import step_main


def main():
    run = step_main("MS08_differential", __doc__)
    log = run.log
    Dp = run.get("differential") or {}
    design = run.read_json(run.prev("MS01_validate_inputs", "design.json"))
    control, case = design.get("control"), design.get("case")
    summary = {"control": control, "case": case, "paired": design.get("paired"), "pair_by": design.get("pair_by")}
    if not case:
        log.warning("only one group: nothing to compare")
        run.write_json(summary, run.step_dir() / "summary.json")
        run.provenance(Dp)
        return
    sheet = pd.read_csv(run.prev("MS01_validate_inputs", "sample_sheet.csv"), dtype=str, keep_default_na=False)
    unit_col = design["unit"]
    unit_of = dict(zip(sheet["sample_id"], sheet[unit_col]))
    info = sheet.drop_duplicates(unit_col).set_index(unit_col)[[design["group_column"]]].rename(
        columns={design["group_column"]: "group"})
    pairs = design.get("pairs") if design.get("paired") else None
    alpha = float(Dp.get("fdr_alpha", 0.05))
    pcol = "p_moderated" if Dp.get("moderated", True) else "p_t"
    min_px = int(Dp.get("min_pixels_per_unit", 20))
    min_reps = int(Dp.get("min_replicates", 3))
    big = float(Dp.get("large_effect_log2fc", 0.2))
    # Within each level of a sheet column (default sex), the same tests again: exploratory, in their own files.
    strat_col = Dp.get("stratify_by", "sex")
    strata = {}
    if strat_col and strat_col in sheet.columns:
        lev_of = sheet.drop_duplicates(unit_col).set_index(unit_col)[strat_col].astype(str).str.strip()
        lev_of = lev_of[lev_of != ""]
        if lev_of.nunique() >= 2:
            strata = {lev: set(u.index) for lev, u in lev_of.groupby(lev_of)}

    def stratified(L, prior=None):
        """The comparison within each stratum: {level: result} (only strata with enough units or pairs)."""
        out_ = {}
        for lev, us in strata.items():
            idx = [u for u in L.index if u in us]
            if not idx:
                continue
            ps = {k: v for k, v in pairs.items() if v[control] in us and v[case] in us} if pairs else None
            if pairs and len(ps) < min_reps:
                continue
            r_ = de.compare(L.loc[idx], info.loc[idx], control, case, ps, min_reps, prior)
            if r_["tested"].any():
                out_[lev] = r_
        return out_
    for m in run.modes:
        p = run.prev("MS05_normalize", m, "matrix_norm.h5ad")
        if not p.exists():
            continue
        out = run.step_dir(None, m)
        a = ad.read_h5ad(p)
        X = np.asarray(a.X)
        raw = np.asarray(a.layers["raw"])
        del a.layers["raw"]
        ann = pd.read_csv(run.prev("MS04_annotate", m, "annotations.csv"), index_col=0, keep_default_na=False)
        ann["is_isotope"] = ann["is_isotope"].astype(str) == "True"
        ann["ambiguous"] = ann["ambiguous"].astype(str) == "True"
        spp = pd.read_csv(run.prev("MS06_spatial", m, "spatial_peaks.csv"), index_col=0)
        fam = pixels.analysis_peaks(ann, Dp.get("peak_family", "annotated_or_structured"), spp["morans_i"],
                                    float(run.get("spatial.morans_min", 0.1)))
        reg = pd.read_csv(run.prev("MS07_regions", m, "regions.csv.gz"), index_col=0, keep_default_na=False)
        reg = reg.reindex(a.obs_names)
        regions = run.read_json(run.prev("MS07_regions", m, "regions.json"))["regions"]
        units = a.obs["sample_id"].map(unit_of).to_numpy()
        # class membership: named, not isotope, one class among the candidates
        named = ann[(ann["annotation"] != "") & ~ann["is_isotope"]]
        cand_cls = named["candidates"].fillna("").map(lambda s: {c.split(" ")[0] for c in s.split(" | ") if c and c != "..."})
        cls_ok = named[[len(c) <= 1 for c in cand_cls]]
        classes = {c: list(g.index) for c, g in cls_ok.groupby("lipid_class") if c}
        peak_rows, cls_rows, vals = [], [], []
        strat_peaks, strat_cls = [], []
        for rg in regions:
            if rg["kind"] == "whole":
                mask = reg["whole"].astype(str).eq("True").to_numpy()
            else:
                col = "territory" if rg["kind"] == "territory" else "atlas"
                mask = (reg[col] == rg["name"]).to_numpy()
            if mask.sum() == 0:
                continue
            M, n_px = de.unit_means(X, units, mask, min_px, a.var_names)
            if (M.notna().all(axis=1)).sum() < 2:
                continue
            # peaks
            pc = de.pseudocount(M)
            L = np.log2(M + pc)
            prior = ~ann.loc[L.columns, "is_isotope"].to_numpy()
            res = de.compare(L, info, control, case, pairs, min_reps, prior)
            res["region"], res["region_kind"] = rg["name"], rg["kind"]
            res["mean_control"] = M[info.loc[M.index, "group"] == control].mean().to_numpy()
            res["mean_case"] = M[info.loc[M.index, "group"] == case].mean().to_numpy()
            res = res.join(ann[["mz", "label", "annotation", "adduct", "lipid_class", "is_isotope", "ambiguous", "ppm_error"]])
            # the same comparison under the other normalisations (whole section only): a result
            # that holds only under TIC can be a side effect of other ions changing the TIC
            # the same comparison under the other normalisations, in every region: a result that holds
            # only under TIC can be a side effect of other abundant ions changing the TIC (e.g. a lipid that
            # dominates white matter going down makes everything else there look up)
            for alt in [x for x in (run.get("normalization.methods") or []) if x != a.uns.get("normalization")]:
                sf = a.obs[f"sf_{alt}"].to_numpy()
                ok = mask & np.isfinite(sf) & (sf > 0)
                Ma, _ = de.unit_means(raw, units, ok, min_px, a.var_names, divide_by=sf)
                La = np.log2(Ma + de.pseudocount(Ma))
                ra = de.compare(La, info, control, case, pairs, min_reps, prior)
                res[f"log2fc_{alt}"] = ra["log2fc"].reindex(res.index).to_numpy()
                res[f"p_{alt}"] = ra[pcol].reindex(res.index).to_numpy()
            res["in_family"] = fam.reindex(res.index).fillna(False).to_numpy() & res["tested"].to_numpy()
            res["q"] = np.nan
            res.loc[res["in_family"], "q"] = de.bh(res.loc[res["in_family"], pcol])
            peak_rows.append(res)
            for lev, rs in stratified(L, prior).items():
                rs = rs.join(ann[["mz", "label", "lipid_class", "is_isotope"]])
                rs["region"], rs[strat_col] = rg["name"], lev
                rs["in_family"] = fam.reindex(rs.index).fillna(False).to_numpy() & rs["tested"].to_numpy()
                rs["q"] = np.nan
                rs.loc[rs["in_family"], "q"] = de.bh(rs.loc[rs["in_family"], pcol])
                strat_peaks.append(rs)
            v = M.stack(future_stack=True).rename("value").reset_index()
            v.columns = ["unit", "feature", "value"]
            v["region"] = rg["name"]
            v["kind"] = "peak"
            vals.append(v)
            # classes
            if Dp.get("classes", True) and classes:
                C = pd.DataFrame({c: M[ids].sum(axis=1, min_count=1) for c, ids in classes.items()})
                feats = {f"class:{c}": C[c] for c in C}
                for r in Dp.get("ratios") or []:
                    num = C[[c for c in r["num"] if c in C]].sum(axis=1, min_count=1)
                    den = C[[c for c in r["den"] if c in C]].sum(axis=1, min_count=1)
                    if num.notna().any() and den.notna().any():
                        feats[f"ratio:{r['name']}"] = num / den
                F = pd.DataFrame(feats)
                LF = np.log2(F + de.pseudocount(F))
                rc = de.compare(LF, info, control, case, pairs, min_reps)
                rc["region"], rc["region_kind"] = rg["name"], rg["kind"]
                rc["n_species"] = [len(classes.get(f.split(":", 1)[1], [])) if f.startswith("class:") else np.nan for f in rc.index]
                rc["q"] = np.nan
                rc.loc[rc["tested"], "q"] = de.bh(rc.loc[rc["tested"], pcol])
                cls_rows.append(rc)
                for lev, rs in stratified(LF).items():
                    rs["region"], rs[strat_col] = rg["name"], lev
                    rs["q"] = np.nan
                    rs.loc[rs["tested"], "q"] = de.bh(rs.loc[rs["tested"], pcol])
                    strat_cls.append(rs)
                v = F.stack(future_stack=True).rename("value").reset_index()
                v.columns = ["unit", "feature", "value"]
                v["region"] = rg["name"]
                v["kind"] = "class"
                vals.append(v)
        P = pd.concat(peak_rows) if peak_rows else pd.DataFrame()
        if len(P):
            P["p"] = P[pcol]
            P["significant"] = P["q"] < alpha
            P["large_effect"] = P["log2fc"].abs() >= big
            if "log2fc_median" in P:
                # significant under TIC, but under median normalisation the change is less than half as big or
                # in the other direction: possibly a normalisation side effect, check before reporting
                fc, fm = P["log2fc"], P["log2fc_median"]
                dep = P["significant"] & ((np.sign(fm) != np.sign(fc)) | (fm.abs() < 0.5 * fc.abs()))
                P["normalisation_check"] = np.where(P["significant"], np.where(dep, "differs", "consistent"), "")
            P.index.name = "peak_id"
            P.reset_index().to_csv(out / "results_peaks.csv", index=False)
        Cr = pd.concat(cls_rows) if cls_rows else pd.DataFrame()
        if len(Cr):
            Cr["p"] = Cr[pcol]
            Cr["significant"] = Cr["q"] < alpha
            Cr["large_effect"] = Cr["log2fc"].abs() >= big
            Cr.reset_index().to_csv(out / "results_classes.csv", index=False)
        if strata and not strat_peaks:
            log.info(f"[{m}] {strat_col} is in the sheet, but no {strat_col} has {min_reps} "
                     f"{'pairs' if pairs else 'sections per group'} (differential.min_replicates): no tests within each {strat_col}")
        for rows_, name_ in ((strat_peaks, "peaks"), (strat_cls, "classes")):
            if rows_:
                S = pd.concat(rows_)
                S["p"] = S[pcol]
                S["significant"] = S["q"] < alpha
                S.index.name = "peak_id" if name_ == "peaks" else "feature"
                S.reset_index().to_csv(out / f"results_{name_}_by_{strat_col}.csv", index=False)
        V = pd.concat(vals) if vals else pd.DataFrame(columns=["unit", "feature", "value", "region", "kind"])
        V["group"] = V["unit"].map(info["group"])
        V.to_csv(out / "unit_values.csv.gz", index=False)
        whole = P[P["region"] == "whole"] if len(P) else P
        ns = int(whole["significant"].sum()) if len(whole) else 0
        log.info(f"[{m}] {'paired by ' + design['pair_by'] if pairs else 'unpaired'}; whole section: "
                 f"{int(whole['in_family'].sum()) if len(whole) else 0} peaks in the FDR family, {ns} with q < {alpha}; "
                 f"{int(P['significant'].sum()) if len(P) else 0} significant across {P['region'].nunique() if len(P) else 0} regions"
                 + (f"; classes: {int(Cr['significant'].sum())} significant" if len(Cr) else ""))
        if len(P) and "normalisation_check" in P and (P["normalisation_check"] == "differs").any():
            nd = P[P["normalisation_check"] == "differs"]
            log.warning(f"[{m}] {len(nd)} significant results ({nd['region'].nunique()} regions) shrink or reverse under median "
                        "normalisation (normalisation_check = differs): likely a TIC side effect of another abundant ion "
                        f"changing; e.g. {', '.join((nd['label'] + ' in ' + nd['region']).head(4))}")
        by_stratum = {}
        if strat_peaks:
            S_ = pd.concat(strat_peaks)
            w_ = (S_["region"] == "whole") & (S_["q"] < alpha)
            by_stratum = {lev: int((w_ & (S_[strat_col] == lev)).sum()) for lev in strata}
        summary[m] = {"test": "paired" if pairs else "unpaired", "p_column": pcol,
                      "regions": int(P["region"].nunique()) if len(P) else 0,
                      "significant_peaks_whole": ns,
                      "normalisation_dependent": int((P.get("normalisation_check", pd.Series(dtype=str)) == "differs").sum()) if len(P) else 0,
                      "significant_peaks_any_region": int(P.loc[P["significant"], "label"].nunique()) if len(P) else 0,
                      "significant_classes_whole": int(Cr[(Cr["region"] == "whole") & Cr["significant"]].shape[0]) if len(Cr) else 0,
                      "stratified_by": strat_col if strat_peaks else None,
                      "significant_peaks_whole_by_stratum": by_stratum}
    run.write_json(summary, run.step_dir() / "summary.json")
    run.provenance({"differential": Dp, "design": {k: design.get(k) for k in ("control", "case", "paired", "pair_by", "unit")}})


if __name__ == "__main__":
    main()
