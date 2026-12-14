"""End-to-end runs on synthetic data with planted effects."""
import json

import numpy as np
import pandas as pd

from conftest import ROOT, run


def test_runs_all_steps(paired_run):
    st = json.loads((paired_run / "run_status.json").read_text())
    assert st["state"] == "done"
    for s in ("MS10_report/methods.md", "run_summary.json", "provenance.json", "params.yaml"):
        assert (paired_run / s).exists()


def test_sections_found_and_named(paired_run):
    sec = pd.read_csv(paired_run / "MS02_tissue_qc/negative/sections.csv")
    sheet = pd.read_csv(paired_run / "inputs/sample_sheet.csv")
    assert sec["found"].all() and len(sec) == len(sheet)
    # the case sections were planted 7% smaller: the sheet's names must sit on the right pieces
    m = sec.merge(sheet[["sample_id", "group"]], on="sample_id")
    assert m.groupby("group_x")["n_pixels"].mean()["case"] < m.groupby("group_x")["n_pixels"].mean()["control"]


def test_recalibration_and_annotation(paired_run):
    ma = json.loads((paired_run / "MS02_tissue_qc/negative/mass_accuracy.json").read_text())
    assert 1.0 < ma["median_ppm"] < 4.5 and ma["robust_sd_recal_ppm"] < 0.5
    ann = pd.read_csv(paired_run / "MS04_annotate/negative/annotations.csv", keep_default_na=False)
    names = set(ann.loc[ann["is_isotope"].astype(str) == "False", "annotation"])
    for lip in ("Cer 42:2;O2", "BMP/PG 34:1", "HexCer 42:2;O2", "SHexCer 42:2;O2", "PI 38:4"):
        assert lip in names
    assert ann["is_isotope"].astype(str).eq("True").sum() >= 8


def test_planted_effects_found_without_false_positives(paired_run):
    P = pd.read_csv(paired_run / "MS08_differential/negative/results_peaks.csv", keep_default_na=False, na_values=[""])
    w = P[(P["region"] == "whole") & (P["in_family"].astype(str) == "True")].set_index("annotation")
    sig = w[w["significant"].astype(str) == "True"]
    assert {"Cer 42:2;O2", "BMP/PG 34:1", "HexCer 42:2;O2", "SHexCer 42:2;O2"} <= set(sig.index)
    assert set(sig.index) <= {"Cer 42:2;O2", "BMP/PG 34:1", "HexCer 42:2;O2", "SHexCer 42:2;O2"}
    assert w.loc["Cer 42:2;O2", "log2fc"] > 0.6 and w.loc["SHexCer 42:2;O2", "log2fc"] < -0.2
    C = pd.read_csv(paired_run / "MS08_differential/negative/results_classes.csv")
    cw = C[C["region"] == "whole"].set_index("feature")
    assert cw.loc["class:Cer", "q"] < 0.05 and cw.loc["class:PI", "q"] > 0.05


def test_territories_follow_tissue_and_are_balanced(paired_run):
    T = pd.read_csv(paired_run / "MS06_spatial/negative/territories.csv", index_col=0)
    assert 3 <= len(T) <= 4
    assert T["balanced"].all()


def test_site_exports(paired_run):
    z = np.load(paired_run / "MS09_figures/negative/ion_images.npz")
    assert z["values"].dtype == np.uint8 and z["values"].shape[1] == len(z["x"])
    assert len(z["sections"]) == 8 and str(z["sections"][0]).startswith("control")
    for f in ("tables/peaks_whole.csv", "tables/classes.csv", "figures/volcano_whole.png", "figures/ion_images_top.png"):
        assert (paired_run / "MS09_figures/negative" / f).exists()


def test_three_sections_per_file_unpaired(tmp_path):
    d = tmp_path / "s3"
    assert run(["scripts/make_synthetic.py", "--out", str(d), "--sections_per_file", "3", "--n_per_group", "3",
                "--modes", "negative", "--seed", "3"]).returncode == 0
    r = run(["scripts/run_msi.py", "--config", str(d / "params.yaml"), "--outdir", str(tmp_path / "runs")])
    assert r.returncode == 0, r.stdout[-3000:]
    rd = next((tmp_path / "runs").iterdir())
    fq = pd.read_csv(rd / "MS02_tissue_qc/negative/files_qc.csv")
    assert (fq["n_sections_found"] == fq["n_sections_sheet"]).all() and fq["n_sections_sheet"].max() == 3
    design = json.loads((rd / "MS01_validate_inputs/design.json").read_text())
    assert not design["paired"]
    P = pd.read_csv(rd / "MS08_differential/negative/results_peaks.csv")
    assert (P["test"] == "unpaired").all()
    w = P[(P["region"] == "whole") & (P["annotation"] == "Cer 42:2;O2")]
    assert w["log2fc"].iloc[0] > 0.5


def test_atlas_regions_with_toy_atlas(paired_run, tmp_path):
    import shutil
    import toy_atlas
    rd = tmp_path / "rd"
    shutil.copytree(paired_run, rd)
    atlas = toy_atlas.make(tmp_path / "atlas.npz")
    r = run(["scripts/run_msi.py", "--resume", str(rd), "--steps", "7,8", "--set", "tissue_type=brain",
             "--set", "regions.method=atlas", "--set", f"regions.atlas_source={atlas}",
             "--set", "regions.atlas_regions={white_matter: [fiber tracts], cortex: [Isocortex]}",
             "--set", "regions.ap_search_bregma_mm=[5.3,5.2]", "--set", "modes={negative: {polarity: negative, analyte: lipid}}"])
    assert r.returncode == 0, r.stdout[-3000:]
    reg = pd.read_csv(rd / "MS07_regions/negative/registration.csv")
    assert reg["ok"].all() and reg["dice"].min() > 0.9
    P = pd.read_csv(rd / "MS08_differential/negative/results_peaks.csv")
    wm = P[(P["region"] == "white_matter") & (P["annotation"] == "SHexCer 42:2;O2")]
    assert wm["log2fc"].iloc[0] < -0.3


def test_bad_inputs_stop_at_ms01(tmp_path, synth_paired):
    sheet = pd.read_csv(synth_paired / "sample_sheet.csv")
    sheet.loc[0, "imzml_negative"] = "imzml/missing.imzML"
    sheet = sheet.drop(columns="section")
    p = tmp_path / "bad.csv"
    sheet.to_csv(p, index=False)
    r = run(["scripts/run_msi.py", "--sample_sheet", str(p), "--data_dir", str(synth_paired), "--outdir", str(tmp_path / "r"),
             "--set", "modes={negative: {polarity: negative, analyte: lipid}}"])
    assert r.returncode != 0
    rd = next((tmp_path / "r").iterdir())
    v = json.loads((rd / "MS01_validate_inputs/validation.json").read_text())
    assert any("section" in e for e in v["errors"])
    st = json.loads((rd / "run_status.json").read_text())
    assert st["state"] == "failed" and st["failed_step"] == "MS01_validate_inputs"
