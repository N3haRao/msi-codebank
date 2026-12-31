"""MS07: the regions MS08 compares groups in.

Always: the whole section (edge pixels left out, tissue.erode_edge_px).
territories (any tissue): each MS06 territory.
atlas (mouse brain, chosen automatically when the sheet or parameters say mouse + brain):
  each section is registered to the Allen mouse brain atlas (CCF) and its pixels get the regions
  in regions.atlas_regions (all sub-structures included).
  * Plane: regions.atlas_plane coronal, sagittal or auto (default: both are tried, and the plane that
    fits all sections best together is used for every section: one study is cut one way). Sagittal slices are searched over one
    hemisphere, plain and mirrored (a section can be mounted facing either way).
  * Where in the brain: give the bregma range when it is known (regions.ap_search_bregma_mm, e.g.
    [-1.3, -2.5]); otherwise the whole brain is searched (coarse every 0.5 mm with four starting rotations,
    then every 0.1 mm around the best slice). Without a range, the level that fits all sections best together
    is the study's level: sections that fitted far from it are fitted again near it, and if a level
    >= regions.ap_ambiguity_mm away fits almost as well (front/back look alike), the run warns and asks for
    the bregma range (summary.json ap_choice; registration.csv level_check).
  * Guide image (regions.guide): auto = the strongest white-matter lipid (a sulfatide, else HexCer), else
    the NMF component with the most spatial structure; neutral = a white-matter lipid that varies least
    between sections (no labels used: for conditions that change sulfatides, e.g. CLN3); or a lipid name /
    m/z. Mutual information is the fit metric, so whether white matter is bright or dark does not matter.
  * Registered once per section: modes acquired on the same pixel grid reuse the fit of the
    mode with the best guide lipid.
  * Sections whose fit overlaps the tissue with Dice < regions.min_dice keep only whole-section
    and territory regions (and are listed in registration.csv).

Writes per mode: regions.csv.gz (pixel -> whole / territory / atlas region), regions.json,
registration.csv, figures/registration_<section>.png and figures/atlas_regions.png.
"""
from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from msicb import figs, pixels, register, spatial
from msicb.figs import plt
from msicb.run import step_main


def method_for(run, log) -> str:
    m = run.get("regions.method", "auto")
    if m != "auto":
        return m
    cx = run.context()
    if cx["mouse_brain"]:
        if plane_for(run) not in ("coronal", "sagittal", "auto"):
            log.info(f"mouse brain, but regions.atlas_plane is {plane_for(run)}: the atlas is registered to coronal or "
                     "sagittal sections only, so regions are the MS06 territories")
            return "territories"
        return "atlas"
    log.info(f"species {cx['species']}, tissue {cx['tissue_type']}: regions are the MS06 territories "
             "(the Allen atlas is used for mouse brain)")
    return "territories"


def plane_for(run) -> str:
    return str(run.get("regions.atlas_plane", "auto") or "auto").lower()


def where_text(plane: str, pos: float) -> str:
    return f"sagittal, {pos:.2f} mm lateral" if plane == "sagittal" else f"coronal, bregma {pos:+.2f} mm"


class _AtlasCtx:
    """What register.load_atlas reads."""

    def __init__(self, run):
        R = run.get("regions") or {}
        self.cfg = {"registration.atlas_source": R.get("atlas_source", "brainglobe"),
                    "registration.atlas_name": R.get("atlas_name", "allen_mouse_25um")}
        self.cache_root = run.cache_root
        self.config_path = run.config_path

    def get(self, k, d=None):
        return self.cfg.get(k, d)


def load_atlas(run, log):
    R = run.get("regions") or {}
    ctx = _AtlasCtx(run)
    if R.get("atlas_source", "brainglobe") == "brainglobe" and not (run.cache_root / "atlas").exists() \
            and R.get("download_atlas", True):
        log.info(f"atlas not cached yet: downloading {ctx.get('registration.atlas_name')} into {run.cache_root / 'atlas'}")
        try:
            from brainglobe_atlasapi import BrainGlobeAtlas
            (run.cache_root / "atlas").mkdir(parents=True, exist_ok=True)
            BrainGlobeAtlas(ctx.get("registration.atlas_name"), brainglobe_dir=run.cache_root / "atlas", check_latest=False)
        except Exception as e:  # noqa: BLE001
            log.warning(f"atlas download failed ({e})")
    return register.load_atlas(ctx, log)


def _peak_values(a, pid):
    return np.asarray(a[:, pid].X).ravel()


def guide_for(a, ann, px, log, choice="auto"):
    """(per-pixel values, name, score). choice (regions.guide):
    auto     the brightest sulfatide (score 2), else HexCer (1), else the NMF component with the most spatial
             structure (0);
    neutral  a white-matter lipid that differs little between sections (no group labels used): among the
             brightest quarter of the annotated peaks, those whose pixel image correlates with the sulfatide (or
             HexCer) image at r >= 0.5, the one whose per-section mean varies least from section to section. A
             lipid that changes with the condition (sulfatides in CLN3 knockout brain) makes the sections of one
             group fit worse; this avoids it. Falls back to auto if none qualifies;
    a name   a lipid label (e.g. "PC 36:1 [M+K]+") or an m/z (e.g. 848.556): that peak."""
    choice = str(choice or "auto").strip()
    usable = ann[~ann["is_isotope"] & ann.index.isin(a.var_names)]
    if choice not in ("auto", "neutral"):
        try:
            mz = float(choice)
            pid = (usable["mz"].astype(float) - mz).abs().idxmin()
        except ValueError:
            hit = usable[usable["label"].astype(str).str.contains(choice, regex=False)]
            pid = hit["median_height"].astype(float).idxmax() if len(hit) else None
        if pid is not None:
            return _peak_values(a, pid), f"{ann.loc[pid, 'label']} (chosen guide)", 3
        log.warning(f"regions.guide '{choice}' matches no peak: using the automatic guide")
    if choice == "neutral":
        ref = None
        for cls in ("SHexCer", "HexCer"):
            c = usable[usable["lipid_class"] == cls]
            if len(c):
                ref = c["median_height"].astype(float).idxmax()
                break
        named = usable[usable["lipid_class"].astype(str) != ""]
        if ref is not None and len(named) > 4:
            top = named[named["median_height"].astype(float) >= named["median_height"].astype(float).quantile(0.75)]
            r = _peak_values(a, ref)
            sid = a.obs["sample_id"].to_numpy()
            best = None
            for pid in top.index:
                if pid == ref:
                    continue
                v = _peak_values(a, pid)
                cor = float(np.corrcoef(np.log1p(v), np.log1p(r))[0, 1])
                if not np.isfinite(cor) or cor < 0.5:
                    continue
                means = pd.Series(v).groupby(sid).mean()
                spread = float(np.log2(means.clip(lower=1e-12)).std())
                if best is None or spread < best[0]:
                    best = (spread, pid, cor)
            if best is not None:
                spread, pid, cor = best
                log.info(f"neutral guide: {ann.loc[pid, 'label']} (r = {cor:.2f} with {ann.loc[ref, 'label']}, "
                         f"section-to-section SD {spread:.2f} log2)")
                return _peak_values(a, pid), f"{ann.loc[pid, 'label']} (white-matter lipid that varies least between sections)", 2.5
        log.warning("no neutral guide lipid qualified: using the automatic guide")
    for score, (cls, name) in ((2, ("SHexCer", "sulfatide")), (1, ("HexCer", "HexCer"))):
        cand = ann[(ann["lipid_class"] == cls) & ~ann["is_isotope"]]
        cand = cand[cand.index.isin(a.var_names)]
        if len(cand):
            pid = cand["median_height"].astype(float).idxmax()
            return np.asarray(a[:, pid].X).ravel(), f"{ann.loc[pid, 'label']} ({name})", score
    nm = [c for c in px.columns if c.startswith("NMF")]
    sid = px["sample_id"].iloc[0]
    sub = px[px["sample_id"] == sid]
    W = spatial.knn_weights(sub[["x", "y"]].to_numpy(float), 8)
    I, _ = spatial.morans_i(sub[nm].to_numpy(float), W)
    best = nm[int(np.nanargmax(I))]
    return px.loc[a.obs_names, best].to_numpy(), f"{best} (NMF component with the most spatial structure)", 0


def main():
    run = step_main("MS07_regions", __doc__)
    log = run.log
    R = run.get("regions") or {}
    design = run.read_json(run.prev("MS01_validate_inputs", "design.json"))
    method = method_for(run, log)
    atlas = None
    if method == "atlas":
        atlas = load_atlas(run, log)
        if atlas is None:
            log.warning("the atlas could not be loaded: regions are the MS06 territories")
            method = "territories"
    log.info(f"region method: {method}")
    summary = {"method": method, **run.context()}
    modes = [m for m in run.modes if (run.prev("MS06_spatial", m) / "pixels.csv.gz").exists()]
    data = {}
    for m in modes:
        px = pd.read_csv(run.prev("MS06_spatial", m, "pixels.csv.gz"), index_col=0)
        px["core"] = px["core"].astype(str) == "True"
        data[m] = {"px": px}
    fits: dict[str, dict] = {}            # sample_id -> {"xy": set, "lab": {(x, y): atlas id}, ...}
    groups = {k: atlas.ids_under(v) for k, v in (R.get("atlas_regions") or {}).items()} if atlas else {}
    if method == "atlas":
        for m in modes:
            a = ad.read_h5ad(run.prev("MS05_normalize", m, "matrix_norm.h5ad"))
            ann = pd.read_csv(run.prev("MS04_annotate", m, "annotations.csv"), index_col=0, keep_default_na=False)
            ann["is_isotope"] = ann["is_isotope"].astype(str) == "True"
            vals, gname, score = guide_for(a, ann, data[m]["px"], log, R.get("guide", "auto"))
            data[m].update(a=a, guide=vals, guide_name=gname, score=score)
        order = sorted(modes, key=lambda m: -data[m]["score"])
        px_um_all = design.get("pixel_size_um") or {}
        b0 = float(R.get("bregma_ccf_ap_mm", 5.40))
        apr = R.get("ap_search_bregma_mm", "auto")
        ap_idx = None
        plane = plane_for(run)
        if isinstance(apr, (list, tuple)) and len(apr) == 2:
            plane = "coronal"
            bv = np.arange(min(apr), max(apr) + 1e-9, float(R.get("ap_step_mm", 0.1)))
            ap_idx = sorted({int(round((b0 - b) * 1000 / atlas.res)) for b in bv})
        rot = list(R.get("try_rotations_deg", [0, 90, 180, 270]))

        def fit(img, tissue, px_um, pl, levels=None):
            return register.search_and_register(np.nan_to_num(img), tissue, atlas, rot, px_um,
                                                float(R.get("bspline_grid_mm", 1.0)), int(R.get("bspline_iterations", 100)),
                                                log, ap_indices=levels or ap_idx, coarse_mm=float(R.get("ap_coarse_mm", 0.5)),
                                                fine_mm=float(R.get("ap_step_mm", 0.1)), plane=pl)
        todo, seen = [], {}
        for m in order:
            obs = data[m]["a"].obs
            log.info(f"[{m}] guide image: {data[m]['guide_name']}")
            px_um = float(px_um_all.get(m) or 50)
            for sid in obs["sample_id"].unique():
                sel = (obs["sample_id"] == sid).to_numpy()
                xy = set(zip(obs["x"].to_numpy()[sel], obs["y"].to_numpy()[sel]))
                if sid in seen and len(xy & seen[sid]) >= 0.9 * len(xy):
                    continue                      # same pixel grid as a mode already registered
                seen[sid] = xy
                img = pixels.section_image(obs, np.log1p(np.clip(data[m]["guide"], 0, None)), sid, pad=2)
                tissue = np.isfinite(img)
                todo.append({"m": m, "sid": sid, "sel": sel, "xy": xy, "img": img, "px_um": px_um,
                             "r": fit(img, tissue, px_um, plane)})
        # The sections of one study are cut the same way: with plane auto, the plane that fits the sections best
        # overall (summed over sections, each section's best coarse fit in that plane) is used for all of them.
        # Deciding section by section lets an odd outline pass for the other plane.
        if plane == "auto" and len(todo) > 1:
            score = {}
            for t in todo:
                for pl in ("coronal", "sagittal"):
                    v = [c["ncc"] for c in t["r"].get("coarse_tried") or [] if c.get("plane") == pl]
                    score[pl] = score.get(pl, 0.0) + (max(v) if v else -1.0)
            chosen = max(score, key=score.get)
            each = pd.Series([t["r"].get("plane") for t in todo if t["r"].get("ok")]).value_counts().to_dict()
            log.info(f"plane: sections on their own fit best as {each}; summed fit coronal {score['coronal']:.2f}, "
                     f"sagittal {score['sagittal']:.2f}: all sections are registered as {chosen} "
                     "(regions.atlas_plane sets it yourself)")
            for t in todo:
                if t["r"].get("ok") and t["r"].get("plane") != chosen:
                    log.info(f"[{t['m']}] {t['sid']}: fitted again as {chosen}")
                    t["r"] = fit(t["img"], np.isfinite(t["img"]), t["px_um"], chosen)
            summary["plane_choice"] = {"chosen": chosen, "fit_sum": {k: round(v, 3) for k, v in score.items()},
                                       "sections_alone": each}
        # Front and back: coronal outlines a few mm in front of and behind the middle of the brain look alike, and
        # a section can fit both well. The sections of one study come from about the same level, so (when no
        # bregma range was given) the level that fits all sections best together is the study's level, a section
        # that fitted far from it is fitted again near it, and when another level >= regions.ap_ambiguity_mm away
        # fits almost as well, the run says so and asks for the bregma range (regions.ap_search_bregma_mm).
        ap_note = {}
        chosen_plane = summary.get("plane_choice", {}).get("chosen") or plane
        if ap_idx is None and chosen_plane == "coronal" and len(todo) > 1:
            per = []
            for t in todo:
                d = {}
                for c in t["r"].get("coarse_tried") or []:
                    if c.get("plane") == "coronal":
                        d[c["index"]] = max(d.get(c["index"], -1.0), float(c["ncc"]))
                if d:
                    per.append(d)
            common = sorted(set.intersection(*[set(d) for d in per])) if per else []
            if common:
                tot = {i: sum(d[i] for d in per) for i in common}
                best = max(tot, key=tot.get)
                far = int(round(float(R.get("ap_ambiguity_mm", 2.0)) * 1000 / atlas.res))
                alts = {i: v for i, v in tot.items() if abs(i - best) >= far}
                alt = max(alts, key=alts.get) if alts else None
                margin = (tot[best] - tot[alt]) / abs(tot[best]) if alt is not None and tot[best] else None
                ambiguous = margin is not None and margin < float(R.get("ap_ambiguity_margin", 0.05))
                win = int(round(float(R.get("ap_consensus_mm", 1.0)) * 1000 / atlas.res))
                fstep = max(1, int(round(float(R.get("ap_step_mm", 0.1)) * 1000 / atlas.res)))
                lo_, hi_ = register.plane_range(atlas, "coronal")
                window = sorted({int(np.clip(i, lo_, hi_)) for i in range(best - win, best + win + 1, fstep)})
                refit = []
                for t in todo:
                    r = t["r"]
                    if r.get("ok") and r.get("plane") == "coronal" and abs(r["index"] - best) > win:
                        log.info(f"[{t['m']}] {t['sid']}: fitted at bregma {atlas.position_mm('coronal', r['index'], b0):+.2f} mm, "
                                 f"far from the study's level ({atlas.position_mm('coronal', best, b0):+.2f} mm): fitted again near it")
                        t["r"] = fit(t["img"], np.isfinite(t["img"]), t["px_um"], "coronal", levels=window)
                        refit.append(t["sid"])
                summary["ap_choice"] = {
                    "study_level_bregma_mm": round(atlas.position_mm("coronal", best, b0), 2),
                    "next_best_far_level_bregma_mm": round(atlas.position_mm("coronal", alt, b0), 2) if alt is not None else None,
                    "fit_margin": round(margin, 3) if margin is not None else None, "ambiguous": bool(ambiguous),
                    "refit_sections": refit}
                if ambiguous:
                    msg = (f"front/back ambiguous: the sections fit about as well at bregma {atlas.position_mm('coronal', best, b0):+.2f} mm "
                           f"as at {atlas.position_mm('coronal', alt, b0):+.2f} mm (fit margin {margin:.1%}). The atlas regions may be from "
                           "the wrong level: give the bregma range (regions.ap_search_bregma_mm, e.g. [-1.3, -2.5]) and run MS07 again.")
                    log.warning(msg)
                    summary["warnings"] = summary.get("warnings", []) + [msg]
                ap_note = {sid: "fitted again near the study's level" for sid in refit}
        rows = []
        for t in todo:
            m, sid, sel, xy, img, px_um, r = t["m"], t["sid"], t["sel"], t["xy"], t["img"], t["px_um"], t["r"]
            obs = data[m]["a"].obs
            ok = bool(r.get("ok")) and r["dice"] >= float(R.get("min_dice", 0.8))
            pl = r.get("plane", "coronal")
            pos = atlas.position_mm(pl, r["index"], b0) if r.get("ok") else np.nan
            where = where_text(pl, pos) if r.get("ok") else "not registered"
            rows.append({"sample_id": sid, "registered_on": m, "guide": data[m]["guide_name"], "ok": ok,
                         "dice": r.get("dice"), "plane": pl, "position": where,
                         "ap_bregma_mm": round(pos, 2) if pl == "coronal" else np.nan,
                         "ml_lateral_mm": round(pos, 2) if pl == "sagittal" else np.nan,
                         "mirrored": bool(r.get("flip")), "rotation": r.get("rotation"),
                         "bspline": r.get("bspline_used"), "scale_section_vs_atlas": r.get("scale_section_vs_atlas"),
                         "level_check": ap_note.get(sid, "front/back ambiguous" if summary.get("ap_choice", {}).get("ambiguous") else
                                                    ("bregma range given" if ap_idx else ""))})
            log.info(f"[{m}] {sid}: {where}{', mirrored' if r.get('flip') else ''}, rotation {r.get('rotation')}, "
                     f"Dice {r.get('dice', float('nan')):.2f}"
                     + ("" if ok else " (below regions.min_dice: atlas regions not used for this section)"))
            x, y = obs["x"].to_numpy()[sel], obs["y"].to_numpy()[sel]
            labs = r.get("labels") if ok else None
            lab_px = labs[y - y.min() + 2, x - x.min() + 2].astype(np.int64) if labs is not None else np.zeros(len(x), np.int64)
            fits[sid] = {"xy": xy, "lab": dict(zip(zip(x, y), lab_px)), "ok": ok}
            if r.get("ok"):
                fig, ax = plt.subplots(figsize=(figs.SINGLE, figs.SINGLE * img.shape[0] / img.shape[1] + 0.25))
                ax.set_facecolor("black")
                lo_, hi_ = np.nanpercentile(img, [2, 99.5])
                ax.imshow(np.ma.masked_invalid(img), cmap="Greys_r", vmin=lo_, vmax=hi_)
                handles = []
                ax.contour(r["labels"] > 0, levels=[0.5], colors=["white"], linewidths=0.6)
                handles.append(plt.Line2D([], [], color="0.3", lw=1, label="atlas brain outline"))
                cmap_ = plt.get_cmap("tab10")
                for k_, (gname_, ids) in enumerate(groups.items()):
                    mask_ = np.isin(r["labels"], list(ids))
                    if mask_.any():
                        ax.contour(mask_, levels=[0.5], colors=[cmap_(k_)], linewidths=0.5)
                        handles.append(plt.Line2D([], [], color=cmap_(k_), lw=1, label=gname_.replace("_", " ")))
                ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=5)
                figs.image_axes(ax)
                figs.scalebar(ax, px_um)
                figs.save(fig, run.step_dir(None, m) / "figures" / f"registration_{sid}.png",
                          legend=f"Section {sid} registered to the Allen mouse brain atlas ({where}; Dice {r['dice']:.2f}{'' if ok else ', below the threshold: not used'}). "
                                 f"Greyscale: guide image ({data[m]['guide_name']}, log scale); white: outline of the warped atlas "
                                 "brain; coloured lines: the atlas regions compared in MS08 (key). Scale bar, 1 mm.")
        reg_tab = pd.DataFrame(rows)
        summary["registered_ok"] = int(reg_tab["ok"].sum()) if len(reg_tab) else 0
        summary["sections"] = int(len(reg_tab))
        summary["planes"] = sorted(set(reg_tab["plane"])) if len(reg_tab) else []
        if len(summary["planes"]) > 1:
            log.warning(f"sections matched different planes ({', '.join(summary['planes'])}): check registration.csv; "
                        "set regions.atlas_plane if all sections were cut the same way")
    for m in modes:
        out = run.step_dir(None, m)
        px = data[m]["px"]
        reg = pd.DataFrame({"sample_id": px["sample_id"], "whole": px["core"]}, index=px.index)
        regions = [{"name": "whole", "kind": "whole", "label": "Whole section"}]
        if "territory" in px and method in ("territories", "atlas"):
            reg["territory"] = np.where(px["core"], px["territory"], "")
            for t in sorted(px["territory"].unique(), key=lambda t: int(t[1:])):
                regions.append({"name": t, "kind": "territory", "label": f"Territory {t}"})
        if method == "atlas":
            ids = np.array([fits.get(s, {}).get("lab", {}).get((x, y), 0) for s, x, y in zip(px["sample_id"], px["x"], px["y"])])
            names = np.full(len(px), "", dtype=object)
            for gname_, gid in groups.items():
                hit = np.isin(ids, list(gid)) & (names == "")
                names[hit] = gname_
            reg["atlas"] = np.where(px["core"], names, "")
            reg["atlas_id"] = ids
            for gname_ in groups:
                if (reg["atlas"] == gname_).any():
                    regions.append({"name": gname_, "kind": "atlas", "label": gname_.replace("_", " ")})
            reg_tab.assign(mode=m).to_csv(out / "registration.csv", index=False)
            _atlas_figure(out, px, reg, groups, design, (design.get("pixel_size_um") or {}).get(m))
        for rg in regions:
            sel = reg["whole"] if rg["kind"] == "whole" else reg["territory" if rg["kind"] == "territory" else "atlas"] == rg["name"]
            rg["pixels_per_section"] = {k: int(v) for k, v in reg[sel].groupby("sample_id").size().items()}
        reg.to_csv(out / "regions.csv.gz", index_label="pixel")
        run.write_json({"method": method, "regions": regions}, out / "regions.json")
        log.info(f"[{m}] {len(regions)} regions: {', '.join(r['name'] for r in regions)}")
        summary[m] = {"regions": len(regions)}
    run.write_json(summary, run.step_dir() / "summary.json")
    run.provenance({"regions": R, "method": method})


def _atlas_figure(out, px, reg, groups, design, px_um):
    names = list(groups)
    code = {n: i for i, n in enumerate(names)}
    rank = {design.get("control"): 0, design.get("case"): 1}
    first = px.drop_duplicates("sample_id").set_index("sample_id")
    order = sorted(first.index, key=lambda s: (rank.get(first.loc[s, "group"], 9), s))
    nr, nc = figs.grid(len(order), 6)
    fig, axes = plt.subplots(nr, nc, figsize=(figs.FULL, figs.FULL / nc * nr + 0.4), squeeze=False)
    cmap = plt.get_cmap("tab10")
    for ax, sid in zip(axes.flat, order):
        v = reg["atlas"].map(lambda n: code.get(n, np.nan)).astype(float).to_numpy()
        img = pixels.section_image(px, v, sid)
        bg = pixels.section_image(px, np.zeros(len(px)), sid)
        ax.imshow(np.ma.masked_invalid(bg), cmap="Greys", vmin=0, vmax=4)
        ax.imshow(np.ma.masked_invalid(img), cmap=cmap, vmin=-0.5, vmax=9.5)
        ax.set_title(f"{sid} ({first.loc[sid, 'group']})", fontsize=6)
        figs.image_axes(ax)
    for ax in list(axes.flat)[len(order):]:
        ax.axis("off")
    figs.scalebar(axes[0, 0], px_um, color="black")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=cmap(code[n])) for n in names], [n.replace("_", " ") for n in names],
               ncol=min(8, len(names)), loc="lower center", fontsize=6, bbox_to_anchor=(0.5, -0.02))
    figs.save(fig, out / "figures" / "atlas_regions.png",
              legend="Allen mouse brain atlas regions assigned to each section's pixels after registration (grey: tissue "
                     "outside the listed regions, or sections whose registration did not pass the Dice threshold). "
                     "Sections ordered by group. Scale bar, 1 mm.")


if __name__ == "__main__":
    main()
