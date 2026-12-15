"""MS09: publication figures, supplementary tables, and the data the website draws interactive charts from.

Per mode, in MS09_figures/<mode>/:
  figures/volcano_<region>.png/.pdf   log2 fold change vs -log10 p for the FDR family; hits coloured and labelled
  figures/ion_images_top.png/.pdf     top hits as ion images in every section (control first), colour bar per lipid
  figures/top_hits_by_section.png     per-section values of the top hits; pairs joined when the design is paired
  figures/region_heatmap.png          log2 fold change of the top hits in every region (* q < alpha)
  figures/classes.png                 lipid class (and ratio) fold changes with 95% intervals, per region
  figures/sections_pca.png            PCA of the per-section profiles (QC: do sections group by condition or by slide?)
  figures/legends.md                  a legend for every figure; figures/source_data/<figure>.csv the plotted numbers
  figures/index.json                  each figure with its kind and source data (the website's interactive versions)
  tables/*.csv and supplementary_tables.xlsx (one sheet per table, plus a sheet describing every column)
  ion_images.npz                      pixel positions + 8-bit images of the top peaks (website ion image viewer; numpy only)
"""
from __future__ import annotations

import json

import anndata as ad
import numpy as np
import pandas as pd

from msicb import figs, pixels
from msicb.figs import plt
from msicb.run import step_main

COLUMNS = {
    "peak_id": "Peak identifier (mz_<m/z>)", "mz": "Peak m/z after recalibration",
    "label": "Display name: best annotation and adduct; * = several compositions fit; 'M+1 of' = isotope peak",
    "annotation": "Best-matching sum composition", "adduct": "Adduct of the best match", "lipid_class": "Lipid class",
    "region": "Where the groups were compared (whole section, territory T#, or atlas region)",
    "log2fc": "log2 fold change, case / control (paired: mean of within-pair differences)",
    "ci_low": "95% confidence interval, lower", "ci_high": "95% confidence interval, upper",
    "p": "P value of the test used for significance (moderated t when >= 20 features, else t-test)",
    "q": "Benjamini-Hochberg adjusted P within mode, region and feature family", "significant": "q < FDR threshold",
    "large_effect": "|log2 fold change| >= differential.large_effect_log2fc (a flag, not a filter)",
    "mean_control": "Mean normalised intensity, control sections", "mean_case": "Mean normalised intensity, case sections",
    "in_family": "Peak is in the FDR family (annotated or spatially structured, not an isotope)",
    "is_isotope": "Peak looks like a 13C isotope of a lower peak", "ambiguous": "More than one composition fits",
    "ppm_error": "Mass error of the best match (ppm)", "p_t": "Plain t-test P", "p_wilcoxon": "Wilcoxon / Mann-Whitney P",
    "log2fc_rms": "log2 fold change under RMS normalisation (check)", "log2fc_median": "log2 fold change under median normalisation (check)",
    "normalisation_check": "For significant peaks: 'consistent' if the change holds under median normalisation, 'differs' if it is less than half as large or reversed (possibly a TIC side effect)",
    "test": "paired or unpaired", "feature": "class:<lipid class> or ratio:<name>", "n_species": "Named species summed into the class",
}


def ordered_sections(obs, design):
    first = obs.drop_duplicates("sample_id").set_index("sample_id")
    rank = {design.get("control"): 0, design.get("case"): 1}
    return sorted(first.index, key=lambda s: (rank.get(first.loc[s, "group"], 9), s)), first


def top_hits(P: pd.DataFrame, n: int) -> pd.DataFrame:
    w = P[(P["region"] == "whole") & P["in_family"]].copy()
    w["_s"] = w["q"].fillna(1)
    return w.sort_values(["_s", "p"]).head(n)


def main():
    run = step_main("MS09_figures", __doc__)
    log = run.log
    F = run.get("figures") or {}
    design = run.read_json(run.prev("MS01_validate_inputs", "design.json"))
    control, case = design.get("control"), design.get("case")
    gcol = figs.group_colors(design["groups"], control)
    alpha = float(run.get("differential.fdr_alpha", 0.05))
    summary = {}
    for m in run.modes:
        dd = run.prev("MS08_differential", m)
        if not (dd / "results_peaks.csv").exists():
            continue
        out = run.step_dir(None, m)
        fd = out / "figures"
        index = []
        P = pd.read_csv(dd / "results_peaks.csv", keep_default_na=False, na_values=[""])
        C = pd.read_csv(dd / "results_classes.csv", keep_default_na=False, na_values=[""]) if (dd / "results_classes.csv").exists() else pd.DataFrame()
        V = pd.read_csv(dd / "unit_values.csv.gz")
        for c in ("in_family", "significant", "is_isotope", "large_effect", "tested", "ambiguous"):
            if c in P:
                P[c] = P[c].astype(str) == "True"
        if len(C):
            C["significant"] = C["significant"].astype(str) == "True"
        a = ad.read_h5ad(run.prev("MS05_normalize", m, "matrix_norm.h5ad"))
        obs = a.obs
        X = np.asarray(a.X)
        px_um = (design.get("pixel_size_um") or {}).get(m)
        order, first = ordered_sections(obs, design)
        paired = bool(design.get("paired"))
        test_word = "moderated paired t-test" if paired else "moderated two-group t-test"

        # ---- tables ------------------------------------------------------------------------------------
        tabs = out / "tables"
        tabs.mkdir(parents=True, exist_ok=True)
        keep = [c for c in COLUMNS if c in P.columns and c not in ("feature", "n_species")]
        Pk = P[keep]
        whole = Pk[Pk["region"] == "whole"].sort_values(["q", "p"])
        whole.to_csv(tabs / "peaks_whole.csv", index=False)
        Pk.to_csv(tabs / "peaks_all_regions.csv", index=False)
        sheets = {"peaks_whole": whole, "peaks_all_regions": Pk}
        if len(C):
            Ck = C[[c for c in ["feature", "region", "n_species", "log2fc", "ci_low", "ci_high", "p", "q", "significant",
                                "large_effect", "p_t", "p_wilcoxon", "test"] if c in C]]
            Ck.to_csv(tabs / "classes.csv", index=False)
            sheets["classes"] = Ck
        sec = pd.read_csv(run.prev("MS02_tissue_qc", m, "sections.csv"))
        sec.to_csv(tabs / "sections.csv", index=False)
        sheets["sections"] = sec
        ann = pd.read_csv(run.prev("MS04_annotate", m, "annotations.csv"), keep_default_na=False)
        sheets["annotations"] = ann
        _excel(tabs / "supplementary_tables.xlsx", sheets, m, design, log)

        # ---- volcano per region --------------------------------------------------------------------------
        for rg, g in P[P["in_family"]].groupby("region", sort=False):
            g = g.dropna(subset=["p", "log2fc"])
            if not len(g):
                continue
            fig, ax = plt.subplots(figsize=(figs.SINGLE, figs.SINGLE * 0.85))
            y = -np.log10(g["p"].clip(lower=1e-300))
            col = np.where(~g["significant"], figs.GREY, np.where(g["log2fc"] > 0, figs.UP, figs.DOWN))
            differs = (g["normalisation_check"] == "differs").to_numpy() if "normalisation_check" in g else np.zeros(len(g), bool)
            ax.scatter(g["log2fc"][~differs], y[~differs], c=col[~differs], s=9, edgecolors="none", alpha=0.9)
            if differs.any():
                ax.scatter(g["log2fc"][differs], y[differs], facecolors="white", edgecolors=col[differs], s=9, linewidths=0.8)
            if g["significant"].any():
                ax.axhline(-np.log10(g.loc[g["significant"], "p"].max()), color="0.4", lw=0.5, ls="--")
            ax.axvline(0, color="k", lw=0.4)
            texts = [ax.text(r["log2fc"], -np.log10(max(r["p"], 1e-300)), r["label"].replace(" *", "*"), fontsize=5)
                     for _, r in g[g["significant"]].sort_values("p").head(int(F.get("n_volcano_labels", 15))).iterrows()]
            figs.repel_labels(ax, texts)
            ax.set_xlabel(f"log2 fold change ({case} / {control})"); ax.set_ylabel("-log10 P")  # noqa: E702
            name = "Whole section" if rg == "whole" else f"Region {rg}"
            figs.save(fig, fd / f"volcano_{rg}.png",
                      source=g[[c for c in ["peak_id", "mz", "label", "log2fc", "ci_low", "ci_high", "p", "q", "significant",
                                            "log2fc_median", "normalisation_check"] if c in g]],
                      legend=f"{name}, {case} versus {control} ({m} mode): each point is a peak in the FDR family "
                             f"(annotated or spatially structured, isotopes excluded); one value per section, {test_word}"
                             f"{', pairs = ' + str(design.get('pair_by')) + 's' if paired else ''}. Vermillion, higher in "
                             f"{case}; blue, lower; grey, q >= {alpha}. Open circles: significant, but less than half the change (or the "
                             f"opposite) under median normalisation, so possibly a side effect of TIC normalisation. "
                             f"Dashed line, the largest P with q < {alpha}. "
                             f"{int(g['significant'].sum())} of {len(g)} peaks significant.")
            index.append({"file": f"volcano_{rg}.png", "kind": "volcano", "region": rg, "source": f"source_data/volcano_{rg}.csv"})

        hits = top_hits(P, int(F.get("n_ion_images", 12)))
        hits = hits[hits["significant"]] if hits["significant"].any() else hits.head(6)

        # ---- ion images ------------------------------------------------------------------------------------
        if len(hits):
            n_s = len(order)
            cell = min(0.75, (figs.FULL - 1.6) / n_s)
            fig, axes = plt.subplots(len(hits), n_s + 1, figsize=(cell * n_s + 1.6, cell * len(hits) + 0.35), squeeze=False,
                                     gridspec_kw={"width_ratios": [1] * n_s + [0.08], "wspace": 0.05, "hspace": 0.08})
            for i, (_, h) in enumerate(hits.iterrows()):
                j = list(a.var_names).index(h["peak_id"])
                vmax = float(np.percentile(X[:, j], 99)) or 1.0
                for k, sid in enumerate(order):
                    ax = axes[i, k]
                    ax.set_facecolor("black")
                    im = ax.imshow(np.ma.masked_invalid(pixels.section_image(obs, X[:, j], sid)), cmap="viridis", vmin=0, vmax=vmax)
                    figs.image_axes(ax)
                    if i == 0:
                        ax.set_title(sid, fontsize=5, color=gcol.get(first.loc[sid, "group"], "k"), rotation=45, ha="left")
                cb = fig.colorbar(im, cax=axes[i, n_s])
                cb.ax.tick_params(labelsize=4, width=0.4, length=1.5)
                cb.outline.set_linewidth(0.4)
                axes[i, 0].set_ylabel(f"{h['label']}\nlog2FC {h['log2fc']:+.2f}, q {h['q']:.1g}", fontsize=5, rotation=0,
                                      ha="right", va="center", labelpad=4)
            figs.scalebar(axes[-1, 0], px_um)
            figs.save(fig, fd / "ion_images_top.png", source=hits[["peak_id", "label", "log2fc", "q"]],
                      legend=f"Ion images of the top {len(hits)} peaks (whole-section comparison, lowest q first) in every "
                             f"section ({m} mode), {control} sections first (title colour = group). Intensities after "
                             f"{a.uns.get('normalization', 'tic').upper()} normalisation; one colour scale per lipid, 0 to its "
                             "99th percentile over all sections (bar on the right, a.u.). Scale bar, 1 mm. All exported peaks "
                             "can be browsed in the website's ion image viewer.")
            index.append({"file": "ion_images_top.png", "kind": "ion_images", "source": "../ion_images.npz"})

            # per-section values
            show = hits.head(8)
            nc = min(4, len(show))
            nr = int(np.ceil(len(show) / nc))
            fig, axes = plt.subplots(nr, nc, figsize=(figs.FULL * nc / 4, figs.FULL / 4 * nr * 1.05), squeeze=False)
            src = []
            for ax, (_, h) in zip(axes.flat, show.iterrows()):
                sub = V[(V["feature"] == h["peak_id"]) & (V["region"] == "whole")].set_index("unit")
                v = sub["value"]
                src.append(sub.reset_index().assign(label=h["label"]))
                xpos = {}
                jit = np.random.default_rng(0)
                for gi, gname in enumerate((control, case)):
                    u = [x for x in v.index if sub.loc[x, "group"] == gname]
                    xs = gi + jit.uniform(-0.1, 0.1, len(u))
                    xpos.update(dict(zip(u, xs)))
                    ax.scatter(xs, v[u], color=gcol[gname], s=10, zorder=3, edgecolors="white", linewidths=0.3)
                    if len(u):
                        ax.hlines(np.mean(v[u]), gi - 0.25, gi + 0.25, color="k", lw=0.8, zorder=4)
                if paired and design.get("pairs"):
                    for pr in design["pairs"].values():
                        if pr[control] in v.index and pr[case] in v.index:
                            ax.plot([xpos[pr[control]], xpos[pr[case]]], [v[pr[control]], v[pr[case]]], color="0.75", lw=0.5, zorder=1)
                ax.set_xticks([0, 1], [control, case])
                ax.set_xlim(-0.5, 1.5)
                ax.set_title(f"{h['label']}\nq = {h['q']:.2g}", fontsize=5.5)
            for ax in list(axes.flat)[len(show):]:
                ax.axis("off")
            for r_ in range(nr):
                axes[r_, 0].set_ylabel("Mean normalised intensity (a.u.)", fontsize=6)
            fig.tight_layout()
            figs.save(fig, fd / "top_hits_by_section.png", source=pd.concat(src) if src else None,
                      legend=f"Mean normalised intensity of the top peaks in each section (whole section, {m} mode); "
                             f"bars, group means{'; grey lines join the two sections of each ' + str(design.get('pair_by')) if paired else ''}. "
                             "Each point is one section, the unit the test uses.")
            index.append({"file": "top_hits_by_section.png", "kind": "strip", "source": "source_data/top_hits_by_section.csv"})

            # region heatmap
            regs = list(dict.fromkeys(P["region"]))
            sub = P[P["peak_id"].isin(hits["peak_id"])]
            H = sub.pivot_table(index="label", columns="region", values="log2fc").reindex(columns=regs)
            Qs = sub.pivot_table(index="label", columns="region", values="q").reindex(columns=regs)
            if len(H) and len(regs) > 1:
                fig, ax = plt.subplots(figsize=(min(figs.FULL, 1.6 + 0.32 * len(regs)), 0.5 + 0.16 * len(H)))
                lim = max(0.5, float(np.nanmax(np.abs(H.to_numpy()))))
                im = ax.imshow(H.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
                for (ii, jj), q in np.ndenumerate(Qs.to_numpy()):
                    if np.isfinite(q) and q < alpha:
                        dark = abs(H.to_numpy()[ii, jj]) > 0.6 * lim
                        ax.text(jj, ii, "*", ha="center", va="center", fontsize=7, color="white" if dark else "black")
                ax.set_xticks(range(len(regs)), [r_.replace("_", " ") for r_ in regs], rotation=45, ha="right")
                ax.set_yticks(range(len(H)), H.index)
                ax.tick_params(length=0)
                for s_ in ax.spines.values():
                    s_.set_visible(False)
                figs.colorbar(fig, im, ax, f"log2 fold change ({case} / {control})")
                figs.save(fig, fd / "region_heatmap.png",
                          source=sub[["peak_id", "label", "region", "log2fc", "q"]],
                          legend=f"log2 fold change ({case} / {control}) of the top peaks in every region compared ({m} mode); "
                                 f"* q < {alpha} in that region. Empty cells: too few sections with pixels in that region.")
                index.append({"file": "region_heatmap.png", "kind": "heatmap", "source": "source_data/region_heatmap.csv"})

        # ---- classes -------------------------------------------------------------------------------------------
        if len(C):
            cc = C[C["feature"].str.startswith(("class:", "ratio:"))].dropna(subset=["log2fc"])
            regs = list(dict.fromkeys(cc["region"]))
            feats = list(dict.fromkeys(cc.loc[cc["region"] == "whole", "feature"])) or list(dict.fromkeys(cc["feature"]))
            if feats:
                fig, ax = plt.subplots(figsize=(figs.SINGLE, 0.45 + 0.2 * len(feats) * max(1, len(regs)) ** 0.5))
                for k, rg in enumerate(regs):
                    g = cc[cc["region"] == rg].set_index("feature").reindex(feats)
                    yy = np.arange(len(feats)) + (k - (len(regs) - 1) / 2) * 0.8 / max(1, len(regs))
                    sig = g["significant"].fillna(False).astype(bool).to_numpy()
                    ax.errorbar(g["log2fc"], yy, xerr=[g["log2fc"] - g["ci_low"], g["ci_high"] - g["log2fc"]], fmt="none",
                                ecolor=figs.OKABE_ITO[k % 8], elinewidth=0.6)
                    ax.scatter(g["log2fc"], yy, s=10, color=np.where(sig, figs.OKABE_ITO[k % 8], "white"),
                               edgecolors=figs.OKABE_ITO[k % 8], linewidths=0.6, zorder=3, label=rg.replace("_", " "))
                ax.axvline(0, color="k", lw=0.4)
                ax.set_yticks(range(len(feats)), [f.split(":", 1)[1] for f in feats])
                ax.invert_yaxis()
                ax.set_xlabel(f"log2 fold change ({case} / {control})")
                if len(regs) > 1:
                    ax.legend(title="region", loc="best", fontsize=5)
                figs.save(fig, fd / "classes.png", source=cc,
                          legend=f"Lipid classes ({m} mode): the named species of each class summed per section and region, "
                                 f"then tested like single peaks. Points, log2 fold change ({case} / {control}); bars, 95% "
                                 f"confidence interval; filled points, q < {alpha}. Colours, regions.")
                index.append({"file": "classes.png", "kind": "forest", "source": "source_data/classes.csv"})

        # ---- PCA of sections ---------------------------------------------------------------------------------------
        W = V[(V["region"] == "whole") & (V["kind"] == "peak")].pivot_table(index="unit", columns="feature", values="value")
        fam_ids = P.loc[(P["region"] == "whole") & P["in_family"], "peak_id"]
        W = W[[c for c in W.columns if c in set(fam_ids)]].dropna(axis=1)
        if W.shape[0] >= 3 and W.shape[1] >= 2:
            L = np.log2(W + W[W > 0].min().min() / 2)
            L = L - L.mean()
            U, S, _ = np.linalg.svd(L.to_numpy(), full_matrices=False)
            var = S ** 2 / (S ** 2).sum()
            pcs = pd.DataFrame(U[:, :2] * S[:2], index=L.index, columns=["PC1", "PC2"])
            unit_group = V.drop_duplicates("unit").set_index("unit")["group"]
            pcs["group"] = unit_group.reindex(pcs.index).to_numpy()
            fig, ax = plt.subplots(figsize=(figs.SINGLE, figs.SINGLE * 0.8))
            for gname, gg in sorted(pcs.groupby("group"), key=lambda t: (t[0] != control, t[0])):
                ax.scatter(gg["PC1"], gg["PC2"], color=gcol.get(gname, figs.GREY), s=16, label=gname, edgecolors="white",
                           linewidths=0.3)
            if paired and design.get("pairs"):
                for pr in design["pairs"].values():
                    if pr[control] in pcs.index and pr[case] in pcs.index:
                        ax.plot(pcs.loc[[pr[control], pr[case]], "PC1"], pcs.loc[[pr[control], pr[case]], "PC2"], color="0.8",
                                lw=0.5, zorder=0)
            texts = [ax.text(r["PC1"], r["PC2"], u, fontsize=4.5) for u, r in pcs.iterrows()]
            figs.repel_labels(ax, texts)
            ax.set_xlabel(f"PC1 ({var[0]:.0%})"); ax.set_ylabel(f"PC2 ({var[1]:.0%})")  # noqa: E702
            ax.legend(loc="best")
            figs.save(fig, fd / "sections_pca.png", source=pcs.reset_index(names="unit"),
                      legend=f"Principal component analysis of the sections' lipid profiles (whole section, log2 mean "
                             f"normalised intensity of the {W.shape[1]} FDR-family peaks, centred; {m} mode)"
                             f"{'; grey lines join the sections of each ' + str(design.get('pair_by')) if paired else ''}. "
                             "Sections that group by slide rather than condition point to slide effects.")
            index.append({"file": "sections_pca.png", "kind": "scatter", "source": "source_data/sections_pca.csv"})

        # ---- website ion image export ------------------------------------------------------------------------------
        n_exp = int(F.get("export_ion_images", 60))
        fam = P[(P["region"] == "whole") & ~P["is_isotope"]].copy()
        fam["_s"] = fam["q"].fillna(fam["p"].fillna(1) + 1)
        ids = fam.sort_values("_s")["peak_id"].head(n_exp).tolist()
        cols = [list(a.var_names).index(i) for i in ids]
        Y = X[:, cols]
        hi = np.percentile(Y, 99.5, axis=0)
        hi[hi <= 0] = 1
        q8 = np.clip(np.round(Y / hi * 255), 0, 255).astype(np.uint8).T
        fi = fam.set_index("peak_id")
        np.savez_compressed(out / "ion_images.npz", x=obs["x"].to_numpy(np.int32), y=obs["y"].to_numpy(np.int32),
                            section=pd.Categorical(obs["sample_id"], categories=order).codes.astype(np.int16),
                            sections=np.array(order), groups=np.array([first.loc[s, "group"] for s in order]),
                            peaks=np.array(ids), labels=np.array([fi.loc[i, "label"] for i in ids]),
                            mz=np.array([fi.loc[i, "mz"] for i in ids], float), log2fc=np.array([fi.loc[i, "log2fc"] for i in ids], float),
                            q=np.array([fi.loc[i, "q"] for i in ids], float), scale_max=hi.astype(np.float32), values=q8,
                            pixel_size_um=float(px_um or 0))
        (fd / "index.json").write_text(json.dumps(index, indent=1))
        log.info(f"[{m}] {len(index)} figures (PNG + PDF, legends, source data), supplementary_tables.xlsx, "
                 f"{len(ids)} ion images exported for the website")
        summary[m] = {"top_hits": hits["label"].tolist(), "ion_images_exported": len(ids), "figures": [f["file"] for f in index]}
    run.write_json(summary, run.step_dir() / "summary.json")
    run.provenance({"figures": F}, packages=["matplotlib", "openpyxl", "adjustText"])


def _excel(path, sheets: dict, mode: str, design: dict, log):
    try:
        from openpyxl.styles import Font
        from openpyxl.utils import get_column_letter
    except ImportError:
        log.warning("openpyxl not installed: no Excel workbook (the CSV tables are written)")
        return
    readme = pd.DataFrame(
        [{"sheet": k, "rows": len(v)} for k, v in sheets.items()] + [{"sheet": "", "rows": None}] +
        [{"sheet": f"column: {c}", "rows": None, "description": d} for c, d in COLUMNS.items()])
    readme.insert(0, "about", [f"Spatial lipidomics results, {mode} mode; {design.get('case')} vs {design.get('control')}, "
                               f"{'paired by ' + str(design.get('pair_by')) if design.get('paired') else 'unpaired'}"]
                  + [""] * (len(readme) - 1))
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        readme.to_excel(xw, sheet_name="README", index=False)
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name[:31], index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for c in ws[1]:
                c.font = Font(bold=True)
            for i, col in enumerate(ws.iter_cols(min_row=1, max_row=min(ws.max_row, 200)), start=1):
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[get_column_letter(i)].width = min(60, max(8, width + 2))


if __name__ == "__main__":
    main()
