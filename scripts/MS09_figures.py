"""MS09: figures and the tables the website shows.

Per mode:
  figures/volcano_<region>.png        log2 fold change vs -log10 p, FDR family, hits labelled
  figures/ion_images_top.png          the top hits as ion images, every section, one colour scale per ion
  figures/classes.png                 lipid class fold changes with 95% intervals, per region
  figures/region_heatmap.png          log2 fold change of the top hits in every region
  figures/top_hits_by_section.png     per-section values of the top hits, pairs joined
  tables/peaks_whole.csv, tables/peaks_all_regions.csv, tables/classes.csv, tables/sections.csv
  ion_images.npz                      pixel positions + 8-bit images of the top figures.export_ion_images
                                      peaks, for the website's ion image viewer (numpy only)
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from msicb import figs, pixels
from msicb.figs import plt
from msicb.run import step_main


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
        P = pd.read_csv(dd / "results_peaks.csv", keep_default_na=False, na_values=[""])
        C = pd.read_csv(dd / "results_classes.csv", keep_default_na=False, na_values=[""]) if (dd / "results_classes.csv").exists() else pd.DataFrame()
        V = pd.read_csv(dd / "unit_values.csv.gz")
        for c in ("in_family", "significant", "is_isotope", "large_effect", "tested"):
            if c in P:
                P[c] = P[c].astype(str) == "True"
        if len(C):
            C["significant"] = C["significant"].astype(str) == "True"
        a = ad.read_h5ad(run.prev("MS05_normalize", m, "matrix_norm.h5ad"))
        px_um = (design.get("pixel_size_um") or {}).get(m)
        tabs = out / "tables"
        tabs.mkdir(parents=True, exist_ok=True)
        keep = ["peak_id", "mz", "label", "annotation", "adduct", "lipid_class", "region", "log2fc", "ci_low", "ci_high",
                "p", "q", "significant", "large_effect", "mean_control", "mean_case", "in_family", "is_isotope", "ambiguous",
                "ppm_error", "p_t", "p_wilcoxon", "log2fc_rms", "log2fc_median", "test"]
        Pk = P[[c for c in keep if c in P]]
        Pk[Pk["region"] == "whole"].sort_values(["q", "p"]).to_csv(tabs / "peaks_whole.csv", index=False)
        Pk.to_csv(tabs / "peaks_all_regions.csv", index=False)
        if len(C):
            C.to_csv(tabs / "classes.csv", index=False)
        sec = pd.read_csv(run.prev("MS02_tissue_qc", m, "sections.csv"))
        sec.to_csv(tabs / "sections.csv", index=False)
        # volcano per region
        for rg, g in P[P["in_family"]].groupby("region"):
            fig, ax = plt.subplots(figsize=(4.2, 3.6))
            y = -np.log10(g["p"].clip(lower=1e-300))
            col = np.where(~g["significant"], figs.GREY, np.where(g["log2fc"] > 0, figs.UP, figs.DOWN))
            ax.scatter(g["log2fc"], y, c=col, s=14, edgecolors="none")
            for _, r in g[g["significant"]].sort_values("p").head(12).iterrows():
                ax.annotate(r["label"].replace(" *", "*"), (r["log2fc"], -np.log10(max(r["p"], 1e-300))), fontsize=6,
                            xytext=(3, 2), textcoords="offset points")
            ax.axvline(0, color="k", lw=0.4)
            ax.set_xlabel(f"log2 fold change ({case} / {control})"); ax.set_ylabel("-log10 p")  # noqa: E702
            ax.set_title(f"{'Whole section' if rg == 'whole' else 'Region ' + rg}: {int(g['significant'].sum())} with q < {alpha}")
            figs.save(fig, out / "figures" / f"volcano_{rg}.png")
        hits = top_hits(P, int(F.get("n_ion_images", 12)))
        hits = hits[hits["significant"]] if hits["significant"].any() else hits.head(6)
        obs = a.obs
        first = obs.drop_duplicates("sample_id")
        rank = {g: i for i, g in enumerate([control, case] + [g for g in design["groups"] if g not in (control, case)])}
        order = sorted(first["sample_id"], key=lambda s_: (rank.get(first.set_index("sample_id").loc[s_, "group"], 9), s_))
        X = np.asarray(a.X)
        if len(hits):
            n_s = len(order)
            fig, axes = plt.subplots(len(hits), n_s, figsize=(1.3 * n_s + 1, 1.3 * len(hits) + 0.6), squeeze=False)
            for i, (_, h) in enumerate(hits.iterrows()):
                j = list(a.var_names).index(h["peak_id"])
                vmax = np.percentile(X[:, j], 99) or 1
                for k, sid in enumerate(order):
                    ax = axes[i, k]
                    ax.imshow(np.ma.masked_invalid(pixels.section_image(obs, X[:, j], sid)), cmap="viridis", vmin=0, vmax=vmax)
                    figs.image_axes(ax)
                    if i == 0:
                        ax.set_title(sid, fontsize=6, color=gcol.get(obs.loc[obs.sample_id == sid, "group"].iloc[0], "k"))
                axes[i, 0].set_ylabel(f"{h['label']}\nlog2FC {h['log2fc']:+.2f}", fontsize=6, rotation=0, ha="right", va="center")
            figs.scalebar(axes[-1, 0], px_um)
            fig.suptitle(f"Top hits ({m}); colour scale per ion, 0 to its 99th percentile", fontsize=8)
            figs.save(fig, out / "figures" / "ion_images_top.png")
            # per-section values, pairs joined
            fig, axes = plt.subplots(1, min(6, len(hits)), figsize=(2.0 * min(6, len(hits)), 2.6), squeeze=False)
            for ax, (_, h) in zip(axes[0], hits.head(6).iterrows()):
                sub = V[(V["feature"] == h["peak_id"]) & (V["region"] == "whole")].set_index("unit")
                v = sub["value"]
                xpos = {}
                jit = np.random.default_rng(0)
                for gi, g in enumerate((control, case)):
                    u = [x for x in v.index if sub.loc[x, "group"] == g]
                    xs = gi + jit.uniform(-0.08, 0.08, len(u))
                    xpos.update(dict(zip(u, xs)))
                    ax.scatter(xs, v[u], color=gcol[g], s=14, zorder=3)
                if design.get("paired") and design.get("pairs"):
                    for pr in design["pairs"].values():
                        if pr[control] in v.index and pr[case] in v.index:
                            ax.plot([xpos[pr[control]], xpos[pr[case]]], [v[pr[control]], v[pr[case]]], color="0.7", lw=0.6, zorder=1)
                ax.set_xticks([0, 1], [control, case], fontsize=7)
                ax.set_title(h["label"], fontsize=7)
                ax.set_yscale("log")
            axes[0, 0].set_ylabel("Mean normalised intensity")
            figs.save(fig, out / "figures" / "top_hits_by_section.png")
            # region heatmap
            regs = list(dict.fromkeys(P["region"]))
            H = P[P["peak_id"].isin(hits["peak_id"])].pivot_table(index="label", columns="region", values="log2fc").reindex(columns=regs)
            Qs = P[P["peak_id"].isin(hits["peak_id"])].pivot_table(index="label", columns="region", values="q").reindex(columns=regs)
            if len(H):
                fig, ax = plt.subplots(figsize=(1 + 0.6 * len(regs), 0.9 + 0.25 * len(H)))
                lim = max(0.5, float(np.nanmax(np.abs(H.to_numpy()))))
                im = ax.imshow(H.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
                for (ii, jj), q in np.ndenumerate(Qs.to_numpy()):
                    if np.isfinite(q) and q < alpha:
                        ax.text(jj, ii, "*", ha="center", va="center", fontsize=8)
                ax.set_xticks(range(len(regs)), regs, fontsize=7)
                ax.set_yticks(range(len(H)), H.index, fontsize=6)
                figs.colorbar(fig, im, ax, "log2 fold change")
                ax.set_title(f"Top hits by region (* q < {alpha})", fontsize=8)
                figs.save(fig, out / "figures" / "region_heatmap.png")
        if len(C):
            cc = C[C["feature"].str.startswith(("class:", "ratio:"))]
            regs = list(dict.fromkeys(cc["region"]))
            feats = list(dict.fromkeys(cc["feature"]))
            fig, ax = plt.subplots(figsize=(4.5, 0.5 + 0.3 * len(feats)))
            for k, rg in enumerate(regs):
                g = cc[cc["region"] == rg].set_index("feature").reindex(feats)
                yy = np.arange(len(feats)) + (k - (len(regs) - 1) / 2) * 0.8 / max(1, len(regs))
                ax.errorbar(g["log2fc"], yy, xerr=[g["log2fc"] - g["ci_low"], g["ci_high"] - g["log2fc"]], fmt="o", ms=3,
                            color=figs.OKABE_ITO[k % 8], label=rg, lw=0.8, capsize=0)
            ax.axvline(0, color="k", lw=0.4)
            ax.set_yticks(range(len(feats)), [f.split(":", 1)[1] for f in feats], fontsize=7)
            ax.set_xlabel(f"log2 fold change ({case} / {control}), 95% CI")
            ax.legend(fontsize=6, title="region", title_fontsize=6)
            figs.save(fig, out / "figures" / "classes.png")
        # ion images for the website: top exported peaks, 8-bit per peak
        n_exp = int(F.get("export_ion_images", 60))
        fam = P[(P["region"] == "whole") & ~P["is_isotope"]].copy()
        fam["_s"] = fam["q"].fillna(fam["p"].fillna(1) + 1)
        ids = fam.sort_values("_s")["peak_id"].head(n_exp).tolist()
        cols = [list(a.var_names).index(i) for i in ids]
        Y = X[:, cols]
        hi = np.percentile(Y, 99.5, axis=0)
        hi[hi <= 0] = 1
        q8 = np.clip(np.round(Y / hi * 255), 0, 255).astype(np.uint8).T
        sec_names = np.array(order)
        sec_idx = pd.Categorical(obs["sample_id"], categories=order).codes.astype(np.int16)
        np.savez_compressed(out / "ion_images.npz", x=obs["x"].to_numpy(np.int32), y=obs["y"].to_numpy(np.int32),
                            section=sec_idx, sections=sec_names,
                            groups=np.array([obs.loc[obs.sample_id == s, "group"].iloc[0] for s in order]),
                            peaks=np.array(ids), labels=np.array([fam.set_index("peak_id").loc[i, "label"] for i in ids]),
                            mz=np.array([fam.set_index("peak_id").loc[i, "mz"] for i in ids], float),
                            scale_max=hi.astype(np.float32), values=q8, pixel_size_um=float(px_um or 0))
        log.info(f"[{m}] figures written; {len(ids)} ion images exported for the website")
        summary[m] = {"top_hits": hits["label"].tolist(), "ion_images_exported": len(ids)}
    run.write_json(summary, run.step_dir() / "summary.json")
    run.provenance({"figures": F})


if __name__ == "__main__":
    main()
