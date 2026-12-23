import numpy as np
import pandas as pd
import pytest

from msicb import de, sections, sheet


def sheet_df(rows):
    return pd.DataFrame(rows, dtype=str)


def test_sheet_checks_and_paired_design():
    df = sheet_df([{"sample_id": f"s{i}", "group": g, "slide": f"A{i // 2}", "section": str(i % 2 + 1),
                    "imzml_neg": f"f{i // 2}.imzML"} for i, g in enumerate(["c", "k"] * 3)])
    err, warn = sheet.check(df, ["neg"], "group")
    assert not err
    d = sheet.design(df, {"control": "c"})
    assert d["paired"] and d["pair_by"] == "slide" and d["case"] == "k"
    assert d["n_per_group"] == {"c": 3, "k": 3}


def test_sheet_unpaired_when_slides_unbalanced():
    df = sheet_df([{"sample_id": f"s{i}", "group": g, "slide": s, "imzml_neg": f"f{i}.imzML"}
                   for i, (g, s) in enumerate([("c", "A"), ("c", "A"), ("k", "B"), ("k", "B")])])
    d = sheet.design(df, {})
    assert not d["paired"] and d["control"] == "c"


def test_sheet_errors():
    df = sheet_df([{"sample_id": "a b", "group": "c", "imzml_neg": "x.imzML"},
                   {"sample_id": "a b", "group": "k", "imzml_neg": "x.imzML"}])
    err, _ = sheet.check(df, ["neg"], "group")
    assert any("unique" in e for e in err)
    assert any("section" in e for e in err)          # two sections share a file, no section column
    err2, _ = sheet.check(df.drop(columns="imzml_neg"), ["neg"], "group")
    assert any("file column" in e for e in err2)


def test_replicate_column_in_both_groups_is_an_error():
    df = sheet_df([{"sample_id": "s1", "group": "c", "animal": "m1", "imzml_neg": "a"},
                   {"sample_id": "s2", "group": "k", "animal": "m1", "imzml_neg": "b"}])
    with pytest.raises(ValueError, match="both groups"):
        sheet.design(df, {"replicate_column": "animal"})


def blobs(n, touching=False, axis="rows"):
    m = np.zeros((20 + 22 * n, 30), bool)
    for k in range(n):
        r0 = 10 + 22 * k
        m[r0:r0 + (22 if touching else 16), 5:25] = True
    return m if axis == "rows" else m.T.copy()


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_split_n_sections(n):
    s = sections.split(blobs(n), n)
    assert s["n_found"] == n and s["axis"] == "rows"
    # numbered top to bottom
    rows = [np.nonzero(s["labels"] == k)[0].mean() for k in range(1, n + 1)]
    assert rows == sorted(rows)


def test_split_side_by_side_and_touching():
    s = sections.split(blobs(3, axis="cols"), 3)
    assert s["axis"] == "cols" and s["n_found"] == 3
    t = sections.split(blobs(3, touching=True), 3)
    assert t["n_found"] == 3


def test_split_manual_cuts():
    s = sections.split(blobs(2), 2, "rows", cuts=[30])
    assert s["n_found"] == 2 and "manual" in s["how"]


def make_L(n, effects, rng, sd=0.1):
    units = [f"c{i}" for i in range(n)] + [f"k{i}" for i in range(n)]
    base = rng.normal(10, 1, len(effects))
    animal = rng.normal(0, 0.5, n)          # shared by the pair (slide effect)
    rows = []
    for g in ("c", "k"):
        for i in range(n):
            rows.append(base + animal[i] + (np.array(effects) if g == "k" else 0) + rng.normal(0, sd, len(effects)))
    L = pd.DataFrame(rows, index=units, columns=[f"f{j}" for j in range(len(effects))])
    info = pd.DataFrame({"group": ["c"] * n + ["k"] * n}, index=units)
    pairs = {i: {"c": f"c{i}", "k": f"k{i}"} for i in range(n)}
    return L, info, pairs


def test_compare_paired_finds_effect_and_uses_moderation():
    rng = np.random.default_rng(1)
    eff = [1.0] + [0.0] * 39
    L, info, pairs = make_L(5, eff, rng)
    r = de.compare(L, info, "c", "k", pairs)
    assert r.loc["f0", "log2fc"] == pytest.approx(1.0, abs=0.15)
    assert r.loc["f0", "p_moderated"] < 1e-4
    assert r["moderated_used"].all()
    q = de.bh(r["p_moderated"])
    assert (q[1:] < 0.05).sum() <= 2


def test_compare_unpaired_and_few_features_fallback():
    rng = np.random.default_rng(2)
    L, info, _ = make_L(6, [1.0, 0, 0], rng)
    r = de.compare(L, info, "c", "k", None)
    assert (r["test"] == "unpaired").all()
    assert not r["moderated_used"].any()                    # 3 features: plain Welch t
    assert (r["p_moderated"].fillna(-1) == r["p_t"].fillna(-1)).all()


def test_min_replicates_blocks_tests():
    rng = np.random.default_rng(3)
    L, info, pairs = make_L(2, [1.0] * 25, rng)
    r = de.compare(L, info, "c", "k", pairs, min_reps=3)
    assert not r["tested"].any() and r["p_moderated"].isna().all()


def test_lipidmaps_cache_is_used(tmp_path):
    """A cached LIPID MAPS table (parsed from SDF) switches on the composition filter."""
    from types import SimpleNamespace

    from msicb import annotate, refdb
    lib = annotate.build_lipid_library()
    keep = lib[lib["name"].isin(["PC 34:1", "PE 38:4", "Cer 42:2;O2"])]
    sdf = "".join("\n  fake\n\n  0  0  0  0  0  0  0  0  0  0999 V2000\nM  END\n"
                  f"> <LM_ID>\nLM{i}\n\n> <COMMON_NAME>\n{n}\n\n> <FORMULA>\n{f}\n\n$$$$\n"
                  for i, (n, f) in enumerate(zip(keep["name"], keep["formula"])))
    p = tmp_path / "lmsd.sdf"
    p.write_text(sdf)
    df = refdb.sdf_to_table(p, SimpleNamespace(info=lambda *a: None, warning=lambda *a: None))
    (tmp_path / "lipidmaps").mkdir()
    df.to_parquet(tmp_path / "lipidmaps" / "lipidmaps.parquet")
    got = refdb.cached_table(SimpleNamespace(cache_root=tmp_path), "lipidmaps")
    lib2 = annotate.build_lipid_library(got)
    assert lib2["in_lmsd"].sum() >= 3 and not lib2["in_lmsd"].all()


def test_species_and_tissue_from_sheet_or_params():
    df = sheet_df([{"sample_id": "a", "group": "c", "species": "Mus musculus", "tissue": "Hippocampus"},
                   {"sample_id": "b", "group": "k", "species": "mouse", "tissue": "hippocampus"}])
    ctx, notes = sheet.resolve_context(df, "auto", "auto")
    assert ctx == {"species": "mouse", "tissue_type": "brain"}
    ctx2, _ = sheet.resolve_context(df, "rat", "kidney")          # parameters win over the sheet
    assert ctx2 == {"species": "rat", "tissue_type": "kidney"}
    ctx3, notes3 = sheet.resolve_context(sheet_df([{"sample_id": "a", "species": "mouse"},
                                                   {"sample_id": "b", "species": "human"}]), "auto", "auto")
    assert ctx3["species"] == "unknown" and any("several values" in n for n in notes3)


def test_figures_are_saved_for_publication(tmp_path):
    import json

    from msicb import figs
    from msicb.figs import plt
    fig, ax = plt.subplots(figsize=(figs.SINGLE, figs.SINGLE * 0.6))
    ax.plot([0, 1], [0, 1])
    figs.save(fig, tmp_path / "f.png", legend="A test legend.", source=pd.DataFrame({"x": [0, 1]}))
    assert (tmp_path / "f.png").exists() and (tmp_path / "f.pdf").exists()
    assert b"/FontFile2" in (tmp_path / "f.pdf").read_bytes() or b"TrueType" in (tmp_path / "f.pdf").read_bytes()
    assert (tmp_path / "source_data" / "f.csv").exists()
    assert json.loads((tmp_path / "legends.json").read_text())["f.png"] == "A test legend."
    assert "A test legend." in (tmp_path / "legends.md").read_text()


def test_internal_standard_masses_match_the_published_table():
    """Each SPLASH ion's published m/z (Vandenbosch et al. 2023, Table 1) equals the one computed from its formula."""
    import yaml

    from msicb import REPO_ROOT, chem, qc
    ions = yaml.safe_load((REPO_ROOT / "reference" / "internal_standards.yaml").read_text())["splash_msi"]["ions"]
    for x in ions:
        calc = chem.ion_mz(x["formula"], x["adduct"]) + x.get("deuterium", 0) * qc.DEUTERIUM_SHIFT
        if x.get("mz") is not None:
            assert abs(calc - x["mz"]) / x["mz"] * 1e6 < 0.5, x["name"]
    neg = qc.internal_standard_ions("splash_msi", "negative")
    pos = qc.internal_standard_ions("splash_msi", "positive", 600, 1000)
    assert len(neg) == 7 and set(pos["adduct"]) == {"[M+H]+", "[M+Na]+", "[M+K]+"} and pos["mz"].between(600, 1000).all()
    custom = qc.internal_standard_ions([{"name": "x", "polarity": "negative", "adduct": "[M-H]-", "mz": 500.1}], "negative")
    assert custom["mz"].tolist() == [500.1]
    assert qc.internal_standard_ions(None, "negative").empty
    with pytest.raises(ValueError, match="unknown internal standard"):
        qc.internal_standard_ions("nope", "negative")


def test_matrix_per_mode():
    from types import SimpleNamespace

    from msicb import qc
    params = {"negative": {"polarity": "negative", "matrix": "norharmane"}, "positive": {"polarity": "positive", "matrix": "DHB"},
              "other": {"polarity": "negative"}}
    run = SimpleNamespace(mode_def=lambda m: params[m], get=lambda k, d=None: "DAN" if k == "acquisition.matrix_formula" else d)
    assert qc.matrix_for(run, "negative") == "C11H8N2" and qc.matrix_for(run, "positive") == "C7H6O4"
    assert qc.matrix_for(run, "other") == "C10H10N2"
    assert qc.matrix_formula("none") is None and qc.matrix_formula("C10H7NO3") == "C10H7NO3"


def test_mammalian_only_drops_natural_products():
    import pandas as pd
    from msicb import annotate
    lib = pd.DataFrame({"name": ["PC 34:1", "ST 27:1;O", "GM1 36:1;O2", "LBPA 36:2", "Dehydropachyrrhizone", "Kaempferol 3-O-glucoside",
                                 "MGDG 36:6", "HexCer 42:2;O2"],
                        "lipid_class": ["PC", "ST", "GM1", "LBPA", "Flavonoids", "Kaempferol", "MGDG", "HexCer"],
                        "source": ["LIPID MAPS"] * 8})
    kept = set(annotate.mammalian_only(lib)["name"])
    assert kept == {"PC 34:1", "ST 27:1;O", "GM1 36:1;O2", "LBPA 36:2", "HexCer 42:2;O2"}
