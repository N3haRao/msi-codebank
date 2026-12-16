"""MS06: spatial structure of every peak, NMF components and tissue territories.

  Moran's I     spatial autocorrelation of each peak within each section (k nearest pixels),
                the median over sections is reported. High = the lipid forms a pattern
                (a region, a layer), ~0 = it is noise or uniform.
  NMF           non-negative factorisation of log intensities (non-isotope peaks) on a pixel
                sample balanced across sections: k components that each light up one
                tissue compartment. k is chosen by the elbow of the reconstruction error.
  Territories   Leiden clusters of the NMF activities, each pixel first averaged with its
                nearest pixels (spatial.smooth_neighbours). Clusters whose mean profiles differ
                by less than spatial.merge_log2 (95th percentile over peaks) are merged: they are
                one compartment split by noise. Learned on CONTROL pixels only (so a
                territory is never defined by the effect being tested), then every pixel is
                given the territory of its nearest neighbours in NMF space.

Writes per mode: spatial_peaks.csv (Moran's I per peak), nmf_components.csv (peak loadings),
pixels.csv.gz (pixel, section, x, y, NMF activities, territory), territories.csv, figures.
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from msicb import figs, pixels, spatial
from msicb.figs import plt
from msicb.run import step_main


def main():
    run = step_main("MS06_spatial", __doc__)
    log = run.log
    S = run.get("spatial") or {}
    design = run.read_json(run.prev("MS01_validate_inputs", "design.json"))
    seed = int(run.get("runtime.seed", 0))
    rng = np.random.default_rng(seed)
    summary = {}
    for m in run.modes:
        p = run.prev("MS05_normalize", m, "matrix_norm.h5ad")
        if not p.exists():
            continue
        out = run.step_dir(None, m)
        a = ad.read_h5ad(p)
        ann = pd.read_csv(run.prev("MS04_annotate", m, "annotations.csv"), index_col=0, keep_default_na=False)
        ann["is_isotope"] = ann["is_isotope"].astype(str) == "True"
        obs = a.obs
        L = np.log1p(np.asarray(a.X, np.float64))
        # Moran's I per section
        k = int(S.get("morans_k", 8))
        mi = []
        for sid, idx in obs.groupby("sample_id", observed=True).indices.items():
            if len(idx) < 3 * k:
                continue
            sub = idx if len(idx) <= 5000 else np.sort(rng.choice(idx, 5000, replace=False))
            W = spatial.knn_weights(obs[["x", "y"]].to_numpy(float)[sub], k)
            I, _ = spatial.morans_i(L[sub], W)
            mi.append(pd.Series(I, index=a.var_names, name=sid))
        MI = pd.concat(mi, axis=1)
        sp = pd.DataFrame({"morans_i": MI.median(axis=1), "morans_i_min": MI.min(axis=1), "morans_i_max": MI.max(axis=1)})
        sp["structured"] = sp["morans_i"] >= float(S.get("morans_min", 0.1))
        sp = sp.join(ann[["label", "lipid_class", "is_isotope"]])
        sp.to_csv(out / "spatial_peaks.csv")
        MI.to_csv(out / "morans_i_by_section.csv")
        # NMF on a balanced pixel sample, using the spatially structured peaks (unstructured ones are mostly
        # chemical noise: they only blur the components and slow the fit); at most spatial.nmf_max_features
        feat = ~ann.loc[a.var_names, "is_isotope"].to_numpy()
        structured = feat & sp.loc[a.var_names, "structured"].to_numpy(bool)
        kmax_cfg = int(S.get("nmf_k_range", [4, 10])[1])
        if structured.sum() > kmax_cfg:
            feat = structured
        cap = int(S.get("nmf_max_features", 500))
        if feat.sum() > cap:
            keep = sp.loc[a.var_names[feat], "morans_i"].nlargest(cap).index
            feat = np.isin(a.var_names, keep)
        log.info(f"[{m}] NMF on {int(feat.sum())} peaks (non-isotope, "
                 f"{'spatially structured' if structured.sum() > kmax_cfg else 'few are structured, so the most structured'})")
        V = L[:, feat]
        scale = np.percentile(V, 99, axis=0)
        scale[scale <= 0] = 1
        V = np.clip(V / scale, 0, None)
        secs = obs["sample_id"].unique()
        per = max(50, int(S.get("max_pixels", 30000)) // max(1, len(secs)))
        samp = np.concatenate([np.sort(rng.choice(ix, min(per, len(ix)), replace=False))
                               for ix in obs.groupby("sample_id", observed=True).indices.values()])
        kk = S.get("nmf_k", "auto")
        kmax = min(int(S.get("nmf_k_range", [4, 10])[1]), max(2, V.shape[1] - 1))
        kmin = min(int(S.get("nmf_k_range", [4, 10])[0]), kmax)
        errs = {}
        if kk == "auto":
            # the number of components is chosen on a smaller sample (the elbow does not need every pixel)
            ks = samp if len(samp) <= 10000 else np.sort(rng.choice(samp, 10000, replace=False))
            for kq in range(kmin, kmax + 1):
                mdl, _, _ = spatial.seeded_nmf(V[ks], kq, int(S.get("nmf_max_iter", 400)), seed)
                errs[kq] = float(mdl.reconstruction_err_)
            kk = spatial.choose_k(errs)
        kk = int(min(int(kk), kmax))
        mdl, _, seeds = spatial.seeded_nmf(V[samp], kk, int(S.get("nmf_max_iter", 400)), seed)
        Wall = mdl.transform(V)
        sm = int(S.get("smooth_neighbours", 8))
        Wsm = Wall.copy()
        if sm > 0:
            # each pixel's activities averaged with its nearest pixels in the same section, so
            # territories follow tissue structure rather than pixel-to-pixel noise
            for ix in obs.groupby("sample_id", observed=True).indices.values():
                if len(ix) > sm + 1:
                    Wk = spatial.knn_weights(obs[["x", "y"]].to_numpy(float)[ix], sm)
                    Wsm[ix] = (Wall[ix] + Wk @ Wall[ix]) / (1 + sm)
        H = pd.DataFrame(mdl.components_.T, index=a.var_names[feat], columns=[f"NMF{i + 1}" for i in range(kk)])
        H = H.join(ann[["label"]])
        H.to_csv(out / "nmf_components.csv")
        log.info(f"[{m}] Moran's I median {sp['morans_i'].median():.2f}, {int(sp['structured'].sum())}/{len(sp)} peaks "
                 f"structured; NMF k = {kk}" + (f" (elbow of {kmin}..{kmax})" if errs else ""))
        px = obs[["sample_id", "group", "x", "y", "core"]].copy()
        for i in range(kk):
            px[f"NMF{i + 1}"] = Wall[:, i].astype(np.float32)
        terr_tab = pd.DataFrame()
        if S.get("territories", True):
            ctl = design.get("control")
            train = samp[(obs["group"].to_numpy()[samp] == ctl)] if design.get("case") else samp
            if len(train) < 200:
                train = samp
            Wt = Wsm[train] / (Wsm[train].sum(axis=1, keepdims=True) + 1e-12)
            lab = spatial.territories(Wt, int(S.get("k_nn", 15)), float(S.get("leiden_resolution", 0.4)), seed, log)
            # territories that differ by less than merge_log2 in (nearly) every peak are one tissue
            # compartment split by noise: merge the closest pair until all pairs differ enough.
            # Done on the training pixels, before any case pixel is assigned.
            thr = float(S.get("merge_log2", 0.4))
            Lp = L[:, sp["structured"].reindex(a.var_names).fillna(False).to_numpy()]
            Lp = (Lp if Lp.shape[1] else L)[train] / np.log(2)
            n_before = len(np.unique(lab))
            while thr > 0 and len(np.unique(lab)) > 1:
                cl = np.unique(lab)
                M = np.stack([Lp[lab == c].mean(axis=0) for c in cl])
                best = None
                for i in range(len(cl)):
                    for j in range(i + 1, len(cl)):
                        dist = float(np.percentile(np.abs(M[i] - M[j]), 95))
                        if best is None or dist < best[0]:
                            best = (dist, cl[i], cl[j])
                if best[0] >= thr:
                    break
                lab[lab == best[2]] = best[1]
            frac = pd.Series(lab).value_counts(normalize=True)
            small = frac[frac < float(S.get("min_territory_fraction", 0.02))].index
            bigc = frac.index.difference(small)
            if len(small) and len(bigc):
                cen = {c: Wt[lab == c].mean(axis=0) for c in frac.index}
                for c in small:
                    lab[lab == c] = min(bigc, key=lambda b: np.linalg.norm(cen[c] - cen[b]))
            if len(np.unique(lab)) < n_before:
                log.info(f"[{m}] merged {n_before} clusters into {len(np.unique(lab))} territories "
                         f"(pairs differing by < {thr} log2 in 95% of peaks)")
            Wn = Wsm / (Wsm.sum(axis=1, keepdims=True) + 1e-12)
            allab = spatial.knn_transfer(Wt, lab, Wn, int(S.get("k_nn", 15)))
            order = pd.Series(allab).value_counts().index
            ren = {c: f"T{i + 1}" for i, c in enumerate(order)}
            px["territory"] = [ren[c] for c in allab]
            terr_tab = px.groupby("territory").agg(n_pixels=("x", "size")).join(
                px.groupby("territory")[[f"NMF{i + 1}" for i in range(kk)]].mean())
            share = pd.crosstab(px["sample_id"], px["territory"], normalize="index")
            share.to_csv(out / "territory_share_by_section.csv")
            if design.get("case"):
                g = px.drop_duplicates("sample_id").set_index("sample_id")["group"]
                for grp, col in ((design["control"], "share_control"), (design["case"], "share_case")):
                    terr_tab[col] = share[g.reindex(share.index) == grp].mean().reindex(terr_tab.index)
                lop = terr_tab[(np.abs(np.log2((terr_tab["share_case"] + 0.01) / (terr_tab["share_control"] + 0.01))) > 1)]
                for t, r_ in lop.iterrows():
                    log.warning(f"[{m}] territory {t} covers {r_.share_control:.0%} of control and {r_.share_case:.0%} of case "
                                "tissue: the groups differ in what this compartment looks like, so a comparison inside it "
                                "partly compares different tissue. Read its results with care.")
                terr_tab["balanced"] = ~terr_tab.index.isin(lop.index)
            # top peaks per territory (log fold vs rest)
            tops = []
            for t in terr_tab.index:
                sel = (px["territory"] == t).to_numpy()
                d = L[sel].mean(axis=0) - L[~sel].mean(axis=0)
                j = np.argsort(-d)[:3]
                tops.append("; ".join(ann.loc[a.var_names[jj], "label"] for jj in j))
            terr_tab["top_peaks"] = tops
            terr_tab.to_csv(out / "territories.csv")
            log.info(f"[{m}] {len(terr_tab)} territories (learned on {len(train)} "
                     f"{'control ' if design.get('case') else ''}pixels)")
        px.to_csv(out / "pixels.csv.gz", index_label="pixel")
        _figures(out, px, sp, kk, design, (design.get("pixel_size_um") or {}).get(m), errs)
        summary[m] = {"structured_peaks": int(sp["structured"].sum()), "peaks": len(sp), "nmf_k": kk,
                      "territories": int(len(terr_tab))}
    run.write_json(summary, run.step_dir() / "summary.json")
    run.provenance({"spatial": S})


def _order(px, design):
    first = px.drop_duplicates("sample_id").set_index("sample_id")
    rank = {design.get("control"): 0, design.get("case"): 1}
    return sorted(first.index, key=lambda s: (rank.get(first.loc[s, "group"], 9), s)), first


def _figures(out, px, sp, kk, design, px_um, errs):
    order, first = _order(px, design)
    nr, nc = figs.grid(len(order), 6)
    if "territory" in px:
        terrs = sorted(px["territory"].unique(), key=lambda t: int(t[1:]))
        cmap = plt.get_cmap("tab10" if len(terrs) <= 10 else "tab20")
        code = {t: i for i, t in enumerate(terrs)}
        fig, axes = plt.subplots(nr, nc, figsize=(figs.FULL, figs.FULL / nc * nr * 0.9 + 0.3), squeeze=False)
        for ax, sid in zip(axes.flat, order):
            img = pixels.section_image(px, px["territory"].map(code).to_numpy(float), sid)
            ax.imshow(np.ma.masked_invalid(img), cmap=cmap, vmin=-0.5, vmax=cmap.N - 0.5)
            ax.set_title(f"{sid} ({first.loc[sid, 'group']})", fontsize=6)
            figs.image_axes(ax)
        for ax in list(axes.flat)[len(order):]:
            ax.axis("off")
        figs.scalebar(axes[0, 0], px_um, color="black")
        handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(code[t])) for t in terrs]
        fig.legend(handles, terrs, ncol=min(10, len(terrs)), loc="lower center", fontsize=6, bbox_to_anchor=(0.5, -0.03))
        figs.save(fig, out / "figures" / "territories.png",
                  source=px[["sample_id", "group", "x", "y", "territory"]],
                  legend="Tissue territories: Leiden clusters of the NMF activities (each pixel averaged with its nearest "
                         "pixels), learned on control sections and assigned to every pixel by its nearest neighbours. "
                         "Sections ordered by group. Scale bar, 1 mm.")
    sid = order[0]
    nr2, nc2 = figs.grid(kk, 5)
    fig, axes = plt.subplots(nr2, nc2, figsize=(figs.FULL * nc2 / 5, figs.FULL / 5 * nr2), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i >= kk:
            ax.axis("off")
            continue
        ax.set_facecolor("black")
        ax.imshow(np.ma.masked_invalid(pixels.section_image(px, px[f"NMF{i + 1}"].to_numpy(), sid)), cmap="viridis")
        ax.set_title(f"NMF{i + 1}", fontsize=6)
        figs.image_axes(ax)
    figs.scalebar(axes[0, 0], px_um)
    figs.save(fig, out / "figures" / "nmf_components.png",
              source=px.loc[px["sample_id"] == sid, ["sample_id", "x", "y"] + [f"NMF{i + 1}" for i in range(kk)]],
              legend=f"Activity of each NMF component in section {sid}; each component is a set of lipids that vary "
                     "together across the tissue (loadings in nmf_components.csv). Colour scale per component. Scale bar, 1 mm.")
    fig, axes = plt.subplots(1, 2 if errs else 1, figsize=(figs.ONE_HALF if errs else figs.SINGLE, figs.SINGLE * 0.55),
                             squeeze=False)
    axes[0, 0].hist(sp["morans_i"].dropna(), bins=30, color=figs.GREY, edgecolor="white", linewidth=0.3)
    axes[0, 0].set_xlabel("Moran's I (median over sections)"); axes[0, 0].set_ylabel("Peaks")  # noqa: E702
    if errs:
        axes[0, 1].plot(list(errs), list(errs.values()), marker="o", color=figs.OKABE_ITO[0])
        axes[0, 1].axvline(kk, color="k", lw=0.5, ls=":")
        axes[0, 1].set_xlabel("NMF components (k)"); axes[0, 1].set_ylabel("Reconstruction error")  # noqa: E702
        figs.panel_labels(axes[0])
    figs.save(fig, out / "figures" / "spatial_overview.png", source=sp.reset_index(),
              legend="(a) Spatial autocorrelation (Moran's I, 8 nearest pixels) of every peak, median over sections; values "
                     "near 0 mean no spatial pattern. " + (f"(b) NMF reconstruction error by number of components; dotted "
                                                           f"line, the chosen k = {kk} (elbow)." if errs else ""))


if __name__ == "__main__":
    main()
