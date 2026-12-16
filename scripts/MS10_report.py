"""MS10: methods text and the run summary.

Writes methods.md (what was done, with the numbers and settings this run used, ready to adapt
for a paper), run_summary.json (headline numbers for the website) and provenance.json (every
step's code version, packages and parameters in one file).
"""
from __future__ import annotations

import json

import pandas as pd

from msicb import CODE_BANK_VERSION
from msicb.run import STEP_NAMES, now, package_versions, step_main


def main():
    run = step_main("MS10_report", __doc__)
    log = run.log
    S = {s: run.read_json(run.prev(s, "summary.json"), {}) for s in STEP_NAMES[1:9]}
    design = run.read_json(run.prev("MS01_validate_inputs", "design.json"), {})
    val = run.read_json(run.prev("MS01_validate_inputs", "validation.json"), {})
    g = run.get
    pk = package_versions(["leidenalg", "igraph", "SimpleITK", "matplotlib"])
    modes = [m for m in run.modes if m in S["MS03_peaks"]]
    cx = run.context()
    tissue = f"{cx['species']} {cx['tissue_type']}" if cx["species"] != "unknown" and cx["tissue_type"] != "unknown" \
        else ("brain" if cx["tissue_type"] == "brain" else "tissue")
    lines = [f"# Methods: spatial lipidomics (MALDI-MSI), code bank {CODE_BANK_VERSION}", ""]
    n = design.get("n_per_group", {})
    lines.append("## Design")
    lines.append(f"{sum(n.values())} {tissue} sections ({', '.join(f'{v} {k}' for k, v in n.items())}) were compared, "
                 f"{design.get('case')} versus {design.get('control')}. "
                 + (f"Each {design.get('pair_by')} carried one section of each group, so the comparison was paired within "
                    f"{design.get('pair_by')}s." if design.get("paired") else "The comparison was unpaired.")
                 + (f" Sections were averaged per {design.get('unit')}." if design.get("unit") != "sample_id" else "")
                 + " The section (or animal) was the unit of replication; pixels were never treated as replicates.")
    lines += ["", "## Data processing"]
    for m in modes:
        q, p, a = S["MS02_tissue_qc"].get(m, {}), S["MS03_peaks"].get(m, {}), S["MS04_annotate"].get(m, {})
        pol = run.mode_def(m).get("polarity")
        lines.append(f"**{m} ({pol} ion mode).** Tissue was separated from background by thresholding the per-pixel "
                     f"ion current{' without matrix ions (' + str(p.get('matrix_formula')) + ')' if p.get('matrix_formula') else ''}"
                     f"{' and internal-standard ions' if g('internal_standards') else ''} "
                     f"(Otsu, with a lower threshold when Otsu left holes inside tissue), and multi-section acquisitions were split "
                     f"into their sections along the slide. {q.get('sections', '?')} of {q.get('sections_in_sheet', '?')} sections were found. "
                     + (f"The median calibrant mass error was {q['median_ppm']:+.1f} ppm (robust SD {q['robust_sd_raw_ppm']:.1f} ppm); "
                        "each file was recalibrated by its own median error. " if q.get("median_ppm") is not None else "")
                     + f"Peaks were picked on each section's mean spectrum (signal-to-noise >= {g('peaks.snr')}), aligned across "
                     f"sections within {p.get('align_ppm', 0):.1f} ppm and kept when found in at least "
                     f"{float(g('peaks.min_section_fraction')):.0%} of sections and above background in at least "
                     f"{float(g('peaks.min_pixel_fraction')):.0%} of tissue pixels; matrix ions were removed"
                     + (f", as were the {p.get('internal_standard_ions', 0)} peaks of the sprayed internal standards "
                        f"({g('internal_standards') if isinstance(g('internal_standards'), str) else 'listed in the parameters'}) and their isotopes"
                        if g("internal_standards") else "") + ". "
                     f"This gave {p.get('peaks')} peaks over {p.get('pixels')} tissue pixels. "
                     f"Peaks were annotated as lipid sum compositions within {a.get('tolerance_ppm', 0):.1f} ppm "
                     f"({a.get('named')} named; adducts {', '.join(g('annotation.adducts')[pol])})"
                     + ("; compositions were required to exist in LIPID MAPS" if a.get("lipidmaps_filter") else "")
                     + ". 13C isotope peaks were flagged and left out of the statistics.")
        lines.append("")
    sp = S["MS06_spatial"]
    nmf_ks = ", ".join(f"k = {v.get('nmf_k')} ({m})" for m, v in sp.items() if isinstance(v, dict))
    lines.append(f"Intensities were normalised per pixel by {str(g('normalization.for_stats')).upper()} "
                 f"(total ion current without matrix ions). Spatial structure was measured by Moran's I on a "
                 f"{g('spatial.morans_k')}-nearest-pixel graph within each section. Non-negative matrix factorisation "
                 f"({nmf_ks}) on log intensities gave "
                 "tissue components; territories were found by Leiden clustering of the spatially smoothed component "
                 f"activities of control pixels, clusters differing by less than {g('spatial.merge_log2')} log2 were merged, "
                 "and every pixel was assigned by its nearest neighbours.")
    reg = S["MS07_regions"].get("method", "territories")
    atlas_txt = ""
    if reg == "atlas":
        ok, tot = S["MS07_regions"].get("registered_ok", 0), S["MS07_regions"].get("sections", 0)
        planes = S["MS07_regions"].get("planes") or ["coronal"]
        how = ("its front-to-back level was searched over the whole brain" if planes == ["coronal"] else
               "its side-to-side level was searched over one hemisphere, plain and mirrored," if planes == ["sagittal"] else
               "coronal and sagittal slices were searched over the whole brain")
        atlas_txt = (f" Each section was registered to the Allen mouse brain atlas ({' and '.join(planes)} sections): {how} "
                     f"(every {g('regions.ap_coarse_mm')} mm with four starting rotations, "
                     f"then every {g('regions.ap_step_mm')} mm), fitted by affine and B-spline transforms (SimpleITK, "
                     f"mutual information) to a white-matter lipid image; {ok} of {tot} sections passed the Dice "
                     f">= {g('regions.min_dice')} overlap check and contributed to the atlas regions.")
    lines.append("")
    lines.append("## Statistics")
    lines.append(f"Groups were compared in the whole section (edge pixels removed){' and in each territory' if reg != 'whole' else ''}"
                 f"{', and in Allen mouse brain atlas regions' if reg == 'atlas' else ''}."
                 + atlas_txt + " Within each region, each section's pixels were averaged to one value per peak, log2 transformed, and "
                 + ("the case-minus-control difference within each pair was tested with an empirical-Bayes moderated paired "
                    "t-test (limma-style variance shrinkage; a plain paired t-test when fewer than 20 peaks were tested)"
                    if design.get("paired") else
                    "the groups were compared with an empirical-Bayes moderated two-group t-test (plain Welch t-test when fewer "
                    "than 20 peaks were tested)")
                 + f". P values were adjusted by Benjamini-Hochberg within each mode and region over annotated or spatially "
                 f"structured peaks; q < {g('differential.fdr_alpha')} was called significant. Lipid class totals "
                 "(sum of the named species of each class) were tested the same way. Fold changes were also computed under "
                 "RMS and median normalisation in every region; significant results whose change under median normalisation "
                 "was less than half as large, or reversed, are flagged (normalisation_check), since TIC normalisation makes "
                 "every other lipid in a region appear to rise when an abundant one falls.")
    lines.append("")
    lines.append("## Results in brief")
    for m in modes:
        d = S["MS08_differential"].get(m, {})
        lines.append(f"- {m}: {d.get('significant_peaks_whole', 0)} peaks significant in the whole section; "
                     f"{d.get('significant_peaks_any_region', 0)} distinct peaks significant in at least one region; "
                     f"{d.get('significant_classes_whole', 0)} lipid classes in the whole section"
                     + (f"; {d['normalisation_dependent']} significant result{'s' if d['normalisation_dependent'] != 1 else ''} "
                        "flagged as normalisation-dependent."
                        if d.get("normalisation_dependent") else "."))
    dbs = sorted({d for v in S["MS04_annotate"].values() if isinstance(v, dict) for d in v.get("databases", [])})
    regs = S["MS07_regions"]
    lines += ["", "## Reference data",
              "Lipid compositions generated from class rules with exact formulas (code bank reference/lipid_classes.yaml)"
              + (f"; {'; '.join(dbs)}." if dbs else "; no external lipid database was cached on this server.")]
    if regs.get("method") == "atlas":
        lines.append(f"Allen Mouse Brain Common Coordinate Framework (CCF v3, 25 um, via brainglobe-atlasapi); "
                     f"{regs.get('registered_ok', 0)} of {regs.get('sections', 0)} sections registered (Dice >= "
                     f"{g('regions.min_dice')}).")
    lines += ["", "## Software", f"msi code bank {CODE_BANK_VERSION}; " + ", ".join(f"{k} {v}" for k, v in pk.items()) + "."]
    if val.get("warnings"):
        lines += ["", "## Warnings from input checks", *[f"- {w}" for w in val["warnings"]]]
    out = run.step_dir()
    (out / "methods.md").write_text("\n".join(lines) + "\n")
    rs = {"code_bank_version": CODE_BANK_VERSION, "finished": now(), "design": design, "modes": {}}
    for m in modes:
        rs["modes"][m] = {k: S[s].get(m, {}) for k, s in (("qc", "MS02_tissue_qc"), ("peaks", "MS03_peaks"),
                                                         ("annotation", "MS04_annotate"), ("spatial", "MS06_spatial"),
                                                         ("differential", "MS08_differential"), ("figures", "MS09_figures"))}
    rs["regions_method"] = reg
    run.write_json(rs, run.dir / "run_summary.json")
    prov = {s: run.read_json(run.dir / "provenance" / f"{s}.json") for s in STEP_NAMES}
    run.write_json(prov, run.dir / "provenance.json")
    log.info("methods.md and run_summary.json written")
    run.provenance({})


if __name__ == "__main__":
    main()
