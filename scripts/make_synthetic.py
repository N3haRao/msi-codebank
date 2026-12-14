#!/usr/bin/env python
"""Make a small synthetic MALDI-MSI dataset with planted group differences, for tests and demos.

    python scripts/make_synthetic.py --out synth                      # 4 slides x 2 sections, paired
    python scripts/make_synthetic.py --out synth3 --sections_per_file 3 --n_per_group 3   # unpaired

What you get
  synth/
    imzml/<file>.imzML/.ibd    negative mode: continuous profile; positive mode: processed centroid
    sample_sheet.csv           one row per section (sample_id, group, slide, section, imzml_<mode>)
    params.yaml                a config to run the code bank on it
    truth.csv                  every planted ion with its m/z and the case/control fold change

The tissue is an ellipse with three areas: an inner band ("core", rich in sulfatides and HexCer,
like white matter), a spot ("spot", rich in one unnamed ion), and the rest ("outer").
Planted for the case group: Cer x2.0 and BMP/PG x1.8 everywhere, HexCer x1.6 everywhere,
SHexCer 42:2;O2 x0.55 in the core only, PC 36:1 [M+K]+ x1.5 (positive mode). Every lipid
also varies by ~10% from section to section on its own (biological variation). Every file gets its
own m/z offset (1.5-4 ppm) and intensity scale, every section its own animal-to-animal noise.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from msicb import chem  # noqa: E402

MATRIX = "C10H10N2"   # DAN

# name, formula, adduct (or a fixed m/z), base abundance, weights per area, case fold, where
NEG = [
    ("PE 38:4", "C43H78NO8P", "[M-H]-", 400, dict(core=0.6, spot=1.0, outer=1.0), 1.0, None),
    ("PE 40:6", "C45H78NO8P", "[M-H]-", 600, dict(core=0.5, spot=1.2, outer=1.1), 1.0, None),
    ("PS 40:6", "C46H78NO10P", "[M-H]-", 300, dict(core=0.7, spot=1.0, outer=1.1), 1.0, None),
    ("PI 38:4", "C47H83O13P", "[M-H]-", 800, dict(core=0.4, spot=1.3, outer=1.2), 1.0, None),
    ("SHexCer 42:2;O2", "C48H91NO11S", "[M-H]-", 900, dict(core=3.0, spot=0.5, outer=0.5), 0.55, "core"),
    ("SHexCer 42:1;O2", "C48H93NO11S", "[M-H]-", 250, dict(core=3.0, spot=0.5, outer=0.5), 1.0, None),
    ("HexCer 42:2;O2", "C48H91NO8", "[M-H]-", 150, dict(core=3.0, spot=0.5, outer=0.6), 1.6, None),
    ("Cer 42:2;O2", "C42H81NO3", "[M-H]-", 120, dict(core=1.2, spot=1.0, outer=1.0), 2.0, None),
    ("BMP/PG 34:1", "C40H77O10P", "[M-H]-", 100, dict(core=0.8, spot=1.2, outer=1.0), 1.8, None),
    ("unknown 700.1234", None, 700.1234, 150, dict(core=0.3, spot=4.0, outer=0.5), 1.0, None),
]
POS = [
    ("PC 34:1", "C42H82NO8P", "[M+H]+", 500, dict(core=0.6, spot=1.2, outer=1.1), 1.0, None),
    ("PC 34:1", "C42H82NO8P", "[M+Na]+", 300, dict(core=0.6, spot=1.2, outer=1.1), 1.0, None),
    ("PC 34:1", "C42H82NO8P", "[M+K]+", 900, dict(core=0.6, spot=1.2, outer=1.1), 1.0, None),
    ("PC 32:0", "C40H80NO8P", "[M+K]+", 500, dict(core=0.5, spot=1.3, outer=1.0), 1.0, None),
    ("PC 36:1", "C44H86NO8P", "[M+K]+", 400, dict(core=1.5, spot=0.8, outer=0.9), 1.5, None),
    ("SM 36:1;O2", "C41H83N2O6P", "[M+H]+", 250, dict(core=1.0, spot=1.0, outer=1.0), 1.0, None),
    ("HexCer 42:2;O2", "C48H91NO8", "[M+Na]+", 200, dict(core=3.0, spot=0.5, outer=0.6), 1.6, None),
]
MODES = {
    "negative": dict(storage="continuous", stype="profile", pol="negative", lo=600.0, hi=950.0, R=4200.0,
                     ions=NEG, matrix=["[4M-H]-"]),
    "positive": dict(storage="processed", stype="centroid", pol="positive", lo=600.0, hi=1000.0, R=None,
                     ions=POS, matrix=["[3M+H]+", "[4M+H]+"]),
}
SEC_H, SEC_W, GAP = 30, 34, 6


def section_areas(rng, scale: float) -> np.ndarray:
    """0 outside, 1 outer, 2 core band, 3 spot; on a SEC_H x SEC_W grid."""
    yy, xx = np.mgrid[0:SEC_H, 0:SEC_W].astype(float)
    cy, cx = SEC_H / 2 + rng.normal(0, 0.5), SEC_W / 2 + rng.normal(0, 0.5)
    ry, rx = SEC_H * 0.42 * scale, SEC_W * 0.44 * scale
    r = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2
    a = np.zeros((SEC_H, SEC_W), np.uint8)
    a[r <= 1] = 1
    band = (r <= 1) & (np.abs(yy - cy + 0.15 * ry) < 0.16 * ry) & (np.abs(xx - cx) < 0.75 * rx)
    a[band] = 2
    spot = ((yy - (cy + 0.45 * ry)) ** 2 + (xx - (cx + 0.35 * rx)) ** 2) <= (0.18 * ry) ** 2
    a[spot & (r <= 1)] = 3
    return a


def ion_list(spec):
    out = []
    for name, f, add, base, w, fold, where in spec["ions"]:
        mz = chem.ion_mz(f, add) if f else float(add)
        n_c = chem.n_carbons(f) if f else int(mz / 14.5)
        for k, ratio in ((0, 1.0), (1, chem.m1_ratio(n_c)), (2, chem.m2_overlap_fraction(n_c))):
            out.append(dict(name=name, adduct=add if f else "", iso=k, mz=mz + k * chem.C13_SHIFT,
                            base=base * ratio, w=w, fold=fold, where=where, matrix=False))
    for a in spec["matrix"]:
        out.append(dict(name=f"DAN {a}", adduct=a, iso=0, mz=chem.ion_mz(MATRIX, a), base=300, w=None,
                        fold=1.0, where=None, matrix=True))
    return out


def write_file(path, spec, areas, sec, case_of_sec, rng, offset_ppm, scale):
    from pyimzml.ImzMLWriter import ImzMLWriter
    lst = ion_list(spec)
    H, W = areas.shape
    name = {1: "outer", 2: "core", 3: "spot"}
    animal = {s: rng.normal(1, 0.08) for s in np.unique(sec[sec > 0])}
    # each lipid also varies on its own from animal to animal (biological variation, ~10%);
    # isotopes follow their monoisotopic ion
    bio = {}
    for d in lst:
        if not d["matrix"]:
            bio.setdefault(d["name"] + d["adduct"], {s: float(np.exp(rng.normal(0, 0.10))) for s in animal})
    I = np.zeros((H * W, len(lst)), np.float32)
    af, sf = areas.ravel(), sec.ravel()
    for j, ion in enumerate(lst):
        if ion["matrix"]:
            val = np.where(sf > 0, 0.25, 1.0) * ion["base"]
        else:
            val = np.array([ion["w"][name[a]] if a else 0.0 for a in af]) * ion["base"]
            for s in animal:
                sel = sf == s
                if case_of_sec[s] and ion["fold"] != 1.0:
                    hit = sel & ((af == 2) if ion["where"] == "core" else True)
                    val[hit] *= ion["fold"]
                val[sel] *= animal[s] * bio[ion["name"] + ion["adduct"]][s]
        I[:, j] = val * rng.gamma(20.0, 1 / 20.0, H * W) * scale
    obs = np.array([d["mz"] for d in lst]) * (1 + offset_ppm * 1e-6)
    lo, hi = spec["lo"], spec["hi"]
    if spec["storage"] == "continuous":
        step = np.log1p(60e-6)
        axis = lo * np.exp(np.arange(int(np.log(hi / lo) / step)) * step)
    with ImzMLWriter(str(path), mode=spec["storage"], spec_type=spec["stype"], polarity=spec["pol"],
                     mz_dtype=np.float64, intensity_dtype=np.float32) as w:
        k = 0
        for r in range(H):
            for c in range(W):
                it_all = I[k]
                k += 1
                jit = obs * (1 + rng.normal(0, 1.0, len(obs)) * 1e-6)
                keep = (jit > lo) & (jit < hi)
                if spec["stype"] == "centroid":
                    m = np.concatenate([jit[keep], np.sort(rng.uniform(lo, hi, 12))])
                    it = np.concatenate([it_all[keep], rng.gamma(1.0, 2.0, 12)]).astype(np.float32)
                    o = np.argsort(m)
                    m, it = m[o], it[o]
                    sel = it > 0.5
                    w.addSpectrum(m[sel], it[sel], (c + 1, r + 1, 1))
                else:
                    sig = jit / spec["R"] / 2.3548
                    y = np.abs(rng.normal(0, 0.4, len(axis))).astype(np.float32)
                    for mu, s, a in zip(jit[keep], sig[keep], it_all[keep]):
                        i0, i1 = np.searchsorted(axis, [mu - 5 * s, mu + 5 * s])
                        y[i0:i1] += a * np.exp(-0.5 * ((axis[i0:i1] - mu) / s) ** 2)
                    w.addSpectrum(axis, y, (c + 1, r + 1, 1))
    return lst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="synthetic_msi")
    ap.add_argument("--n_per_group", type=int, default=4)
    ap.add_argument("--sections_per_file", type=int, default=2)
    ap.add_argument("--modes", default="negative,positive")
    ap.add_argument("--groups", default="control,case")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out).resolve()
    (out / "imzml").mkdir(parents=True, exist_ok=True)
    control, case = a.groups.split(",")
    modes = [m for m in a.modes.split(",") if m]
    k = a.sections_per_file
    n_sec = 2 * a.n_per_group
    # paired layout (k = 2): each slide one control + one case, order random
    # other k: groups alternate through the files, so slides do not pair
    if k == 2:
        groups = []
        for _ in range(a.n_per_group):
            groups += list(rng.permutation([control, case]))
    else:
        groups = [control if i % 2 == 0 else case for i in range(n_sec)]
    n_files = int(np.ceil(n_sec / k))
    rows, truth = [], []
    for fi in range(n_files):
        idx = list(range(fi * k, min(n_sec, (fi + 1) * k)))
        H = len(idx) * SEC_H + (len(idx) + 1) * GAP
        W = SEC_W + 2 * GAP
        areas = np.zeros((H, W), np.uint8)
        sec = np.zeros((H, W), np.uint8)
        for j, si in enumerate(idx):
            scale = 0.93 if groups[si] == case else 1.0
            a_ = section_areas(rng, scale)
            r0 = GAP + j * (SEC_H + GAP)
            areas[r0:r0 + SEC_H, GAP:GAP + SEC_W] = a_
            sec[r0:r0 + SEC_H, GAP:GAP + SEC_W] = np.where(a_ > 0, j + 1, 0)
        slide = f"S{fi + 1}"
        offset = float(rng.uniform(1.5, 4.0))
        scale = float(rng.uniform(0.75, 1.3))
        case_of = {j + 1: groups[si] == case for j, si in enumerate(idx)}
        files = {}
        for m in modes:
            p = out / "imzml" / f"slide{fi + 1}_{m}.imzML"
            lst = write_file(p, MODES[m], areas, sec, case_of, rng, offset + (0.5 if m == "positive" else 0), scale)
            files[m] = f"imzml/{p.name}"
            if fi == 0:
                for d in lst:
                    if d["iso"] == 0:
                        truth.append({"mode": m, "name": d["name"], "adduct": d["adduct"], "mz": round(d["mz"], 5),
                                      "case_fold": d["fold"], "where": d["where"] or "everywhere", "matrix": d["matrix"]})
            print(f"wrote {p.name}")
        for j, si in enumerate(idx):
            rows.append({"sample_id": f"{groups[si]}_{si + 1:02d}", "group": groups[si], "slide": slide,
                         "section": j + 1, "sex": "F" if si % 4 < 2 else "M",
                         **{f"imzml_{m}": files[m] for m in modes}})
    pd.DataFrame(rows).to_csv(out / "sample_sheet.csv", index=False)
    pd.DataFrame(truth).to_csv(out / "truth.csv", index=False)
    params = {"run_name": "synthetic", "sample_sheet": "sample_sheet.csv", "data_dir": ".",
              "modes": {m: {"polarity": MODES[m]["pol"], "analyte": "lipid"} for m in modes},
              "design": {"control": control, "case": case},
              "acquisition": {"pixel_size_um": 50, "matrix_formula": MATRIX}}
    (out / "params.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    print(f"\n{len(rows)} sections in {n_files} files -> {out}")


if __name__ == "__main__":
    main()
