"""The sample sheet: one row per tissue section.

Required columns
  sample_id          a unique name for the section (letters, digits, _ - .)
  group              the condition (the column name can be changed with design.group_column)
  imzml_<mode>       the imzML file holding this section, one column per mode in params `modes`
                     (e.g. imzml_negative). Several sections can share one file.
Optional columns
  section            1..n: which section of a shared file this is, counted along the split axis
                     (top to bottom, or left to right). Needed when a file holds several sections.
  slide              the glass slide; sections on one slide can be compared as pairs
  pair               optional: which sections form a pair (one of each group), e.g. across slides by
                     position; used before slide when every pair is complete
  sex                optional: the tests are repeated within each sex (exploratory, results_*_by_sex.csv)
  animal / donor     set design.replicate_column to it when an animal has several sections
  sex, batch, age, … anything else; kept and shown, not used in the model

Every check returns plain sentences, so the website can show them as they are.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ID_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


def load(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    sep = "\t" if p.suffix.lower() in (".tsv", ".txt") else ","
    df = pd.read_csv(p, sep=sep, dtype=str, keep_default_na=False)
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        df[c] = df[c].str.strip()
    return df


def file_column(mode: str) -> str:
    return f"imzml_{mode}"


def check(df: pd.DataFrame, modes: list[str], group_col: str) -> tuple[list[str], list[str]]:
    """(errors, warnings). Errors stop the run."""
    err, warn = [], []
    for c in ("sample_id", group_col):
        if c not in df.columns:
            err.append(f"The sample sheet needs a column '{c}'.")
    have = [m for m in modes if file_column(m) in df.columns]
    if not have:
        err.append("The sample sheet needs a file column for at least one mode: "
                   + ", ".join(file_column(m) for m in modes) + ".")
    if err:
        return err, warn
    dup = df["sample_id"][df["sample_id"].duplicated()].unique()
    if len(dup):
        err.append(f"sample_id must be unique; repeated: {', '.join(dup)}.")
    bad = [s for s in df["sample_id"] if not ID_RE.match(s)]
    if bad:
        err.append(f"sample_id may only use letters, digits, _ - . ; check: {', '.join(bad[:5])}.")
    if (df[group_col] == "").any():
        err.append(f"Every section needs a value in '{group_col}'.")
    groups = sorted(df[group_col].unique())
    if len(groups) < 2:
        warn.append(f"Only one group ({', '.join(groups)}): the run will describe the data but not compare groups.")
    elif len(groups) > 2:
        warn.append(f"{len(groups)} groups ({', '.join(groups)}): only design.control vs design.case are compared.")
    for m in modes:
        col = file_column(m)
        if col not in df.columns:
            warn.append(f"No column {col}: mode '{m}' is skipped.")
            continue
        missing = df["sample_id"][df[col] == ""].tolist()
        if missing:
            warn.append(f"{len(missing)} section(s) have no {m} file ({', '.join(missing[:5])}); they are left out of that mode.")
        shared = df[df[col] != ""].groupby(col)
        for f, g in shared:
            if len(g) > 1:
                if "section" not in df.columns or (g["section"] == "").any():
                    err.append(f"{len(g)} sections share {Path(f).name} ({m}): add a 'section' column (1..{len(g)}) "
                               "saying which is which, counted along the slide.")
                    continue
                s = pd.to_numeric(g["section"], errors="coerce")
                if s.isna().any() or sorted(s.astype(int)) != list(range(1, len(g) + 1)):
                    err.append(f"Sections in {Path(f).name} must be numbered 1..{len(g)}; found {', '.join(g['section'])}.")
    return err, warn


def design(df: pd.DataFrame, D: dict) -> dict:
    """Which groups, which pairing, which replicate unit. Plain-language notes included."""
    gc = D.get("group_column") or "group"
    groups = sorted(df[gc].unique())
    control = D.get("control") or (groups[0] if groups else None)
    others = [g for g in groups if g != control]
    case = D.get("case") or (others[0] if others else None)
    notes = []
    if control not in groups:
        raise ValueError(f"design.control '{control}' is not a group in the sheet ({', '.join(groups)}).")
    if case is not None and case not in groups:
        raise ValueError(f"design.case '{case}' is not a group in the sheet ({', '.join(groups)}).")
    rep = D.get("replicate_column")
    if rep and rep not in df.columns:
        raise ValueError(f"design.replicate_column '{rep}' is not a column of the sheet.")
    unit = rep or "sample_id"
    sub = df[df[gc].isin([control, case])]
    units = sub.groupby(unit)[gc].agg(lambda s: sorted(set(s)))
    mixed = [u for u, g in units.items() if len(g) > 1]
    if mixed:
        raise ValueError(f"{unit} {', '.join(map(str, mixed[:5]))} appear in both groups.")

    pair_by = D.get("pair_by", "auto")
    pairs = None
    if pair_by == "auto":
        if "pair" in df.columns and _complete_pairs(sub, "pair", gc, control, case, unit):
            pair_by = "pair"          # pairs given in the sheet (e.g. across slides, by position)
            notes.append("The sheet's pair column pairs each section of one group with one of the other, so groups are "
                         "compared within those pairs (paired test).")
        else:
            pair_by = "slide" if "slide" in df.columns and _complete_pairs(sub, "slide", gc, control, case, unit) else "none"
        if pair_by == "slide":
            notes.append("Every slide carries one section of each group, so groups are compared within slides "
                         "(paired test): differences between slides cancel out.")
        elif "slide" in df.columns:
            notes.append("Slides do not each carry one section of each group, so the comparison is unpaired "
                         "(Welch test); slide differences stay in the noise.")
    elif pair_by != "none":
        if pair_by not in df.columns:
            raise ValueError(f"design.pair_by '{pair_by}' is not a column of the sheet.")
        if not _complete_pairs(sub, pair_by, gc, control, case, unit):
            raise ValueError(f"design.pair_by = {pair_by}, but not every {pair_by} has exactly one {unit} of "
                             f"'{control}' and one of '{case}'.")
    if pair_by != "none":
        pairs = {k: {g: str(v[v[gc] == g][unit].iloc[0]) for g in (control, case)}
                 for k, v in sub.groupby(pair_by)}
    n = units.apply(lambda g: g[0]).value_counts().to_dict()
    if rep:
        notes.append(f"Sections are averaged per {rep}: the {rep} is the replicate.")
    return {"group_column": gc, "groups": groups, "control": control, "case": case, "unit": unit,
            "pair_by": pair_by, "paired": pair_by != "none", "pairs": pairs,
            "n_per_group": {str(k): int(v) for k, v in n.items()}, "notes": notes}


def _complete_pairs(sub, col, gc, control, case, unit) -> bool:
    if (sub[col] == "").any():
        return False
    for _, g in sub.groupby(col):
        u = g.drop_duplicates(unit)
        if sorted(u[gc]) != sorted([control, case]):
            return False
    return sub[col].nunique() >= 2


SPECIES = {"mouse": "mouse", "mice": "mouse", "mus musculus": "mouse", "mm": "mouse", "mm10": "mouse", "mm39": "mouse",
           "human": "human", "homo sapiens": "human", "hs": "human", "rat": "rat", "rattus norvegicus": "rat"}
BRAIN = {"brain", "whole brain", "cerebrum", "cortex", "hippocampus", "cerebellum", "striatum", "thalamus",
         "hypothalamus", "midbrain", "brainstem", "forebrain", "olfactory bulb", "spinal cord"}


def _norm(key: str, v: str) -> str:
    v = v.strip().lower()
    if key == "species":
        return SPECIES.get(v, v)
    return "brain" if v in BRAIN or "brain" in v else v


def resolve_context(df: pd.DataFrame, species_param, tissue_param) -> tuple[dict, list[str]]:
    """Species and tissue: the parameter if set, else the sheet's species / tissue column
    (synonyms like 'Mus musculus' and 'mouse', or 'hippocampus' and 'brain', count as one)."""
    notes, out = [], {}
    for key, param, col in (("species", species_param, "species"), ("tissue_type", tissue_param, "tissue")):
        val = None
        if param and str(param).lower() != "auto":
            val, src = _norm(key, str(param)), "parameters"
        elif col in df.columns and (df[col] != "").all():
            vals = sorted({_norm(key, v) for v in df[col]})
            if len(vals) == 1:
                val, src = vals[0], f"sample sheet column '{col}'"
            else:
                notes.append(f"The sheet's '{col}' column has several values ({', '.join(vals)}): {key} left unknown.")
        out[key] = val or "unknown"
        if val:
            notes.append(f"{key.replace('_', ' ').capitalize()}: {val} (from the {src}).")
    return out, notes
