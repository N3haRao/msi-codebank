"""Group comparison with the replicate (section or animal) as the unit, never the pixel.

For each region, every section's pixels are first collapsed to ONE value per feature (the mean
normalised intensity), then sections are averaged per animal if the design says so. Tests run
on log2 of those values.

paired (every slide/pair carries one control and one case unit)
    d = log2(case) - log2(control) per pair; log2FC = mean d with a 95% t interval
    p_t          one-sample t-test of d
    p_moderated  empirical-Bayes moderated paired t (limma): each feature's variance is shrunk
                 towards a prior estimated from all features, which steadies tests with few pairs
                 (needs >= 20 features; with fewer, p_moderated is the plain t-test)
    p_wilcoxon   signed-rank (exact), p_sign  binomial sign test: sanity checks
unpaired
    log2FC = mean log2(case) - mean log2(control)
    p_t          Welch t-test
    p_moderated  moderated two-group t (limma; pooled variance shrunk to the prior)
    p_wilcoxon   Mann-Whitney U
q = Benjamini-Hochberg over one family (one mode, one region, one feature kind).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as st

from .stats import _trigamma_inverse, bh, pseudocount  # noqa: F401


MIN_FEATURES_MODERATED = 20


def squeeze_var(s2: np.ndarray, df: np.ndarray) -> tuple[float, float]:
    """limma's fitFDist: prior df d0 and prior variance s0^2 from all features' variances.
    Needs enough features to estimate a prior (MIN_FEATURES_MODERATED); with fewer, the prior
    collapses onto the pooled variance and p-values come out far too small, so the caller
    falls back to the plain t-test."""
    from scipy.special import digamma, polygamma
    ok = (df >= 1) & np.isfinite(s2) & (s2 > 0)
    if ok.sum() < MIN_FEATURES_MODERATED:
        return np.nan, np.nan
    z = np.log(s2[ok])
    e = z - digamma(df[ok] / 2) + np.log(df[ok] / 2)
    emean = e.mean()
    evar = e.var(ddof=1) - np.mean(polygamma(1, df[ok] / 2))
    if evar > 0:
        d0 = 2 * _trigamma_inverse(evar)
        return float(d0), float(np.exp(emean + digamma(d0 / 2) - np.log(d0 / 2)))
    return np.inf, float(np.exp(emean))


def moderated(effect, s2, df, unscaled, prior=None):
    """t and p with variances shrunk to the prior. unscaled: se^2 = s2 * unscaled.
    prior: boolean mask of the features the prior is estimated from (e.g. no isotope peaks,
    which would count the same variance twice)."""
    pm = np.ones(len(s2), bool) if prior is None else np.asarray(prior, bool)
    d0, s0 = squeeze_var(np.asarray(s2)[pm], np.asarray(df)[pm])
    t = np.full(len(effect), np.nan)
    p = np.full(len(effect), np.nan)
    if not np.isfinite(s0):
        return t, p, d0
    with np.errstate(all="ignore"):
        if np.isinf(d0):
            post, dft = np.full_like(s2, s0), np.full_like(df, 1e6)
        else:
            post = (d0 * s0 + df * np.nan_to_num(s2)) / (d0 + df)
            dft = df + d0
        t = effect / np.sqrt(post * unscaled)
        p = 2 * st.t.sf(np.abs(t), dft)
    bad = ~(df >= 1)
    t[bad], p[bad] = np.nan, np.nan
    return t, p, d0


def compare(L: pd.DataFrame, info: pd.DataFrame, control: str, case: str, pairs: dict | None,
            min_reps: int = 3, prior: np.ndarray | None = None) -> pd.DataFrame:
    """L: units x features (log2). info: index unit, column group. pairs: {key: {group: unit}}.
    prior: features the moderated test's variance prior is estimated from (default: all)."""
    feats = L.columns
    out = pd.DataFrame(index=feats)
    out.index.name = "feature"
    if pairs:
        pr = [(v[control], v[case]) for v in pairs.values() if v[control] in L.index and v[case] in L.index]
        D = np.stack([L.loc[b].to_numpy() - L.loc[a].to_numpy() for a, b in pr]) if pr else np.zeros((0, len(feats)))
        n = np.isfinite(D).sum(axis=0)
        with np.errstate(all="ignore"):
            m = np.nanmean(D, axis=0)
            s2 = np.nanvar(D, axis=0, ddof=1)
        se = np.sqrt(s2 / n)
        tc = st.t.ppf(0.975, np.maximum(n - 1, 1))
        out["test"] = "paired"
        out["n_pairs"] = n
        out["log2fc"], out["ci_low"], out["ci_high"] = m, m - tc * se, m + tc * se
        with np.errstate(all="ignore"):
            t = m / se
        out["p_t"] = np.where(n >= 2, 2 * st.t.sf(np.abs(t), np.maximum(n - 1, 1)), np.nan)
        out.loc[(n >= 2) & (s2 == 0), "p_t"] = np.where(m[(n >= 2) & (s2 == 0)] != 0, 0.0, 1.0)
        tm, pm, d0 = moderated(m, s2, (n - 1).astype(float), 1 / np.maximum(n, 1), prior)
        out["t_moderated"], out["p_moderated"], out["df_prior"] = tm, pm, d0
        pw, ps, up = [], [], []
        for j in range(len(feats)):
            d = D[:, j][np.isfinite(D[:, j])]
            up.append(int((d > 0).sum()))
            try:
                pw.append(float(st.wilcoxon(d, method="exact").pvalue) if len(d) >= 2 and np.any(d != 0) else np.nan)
            except ValueError:
                pw.append(np.nan)
            nz = d[d != 0]
            ps.append(float(st.binomtest(int((nz > 0).sum()), len(nz)).pvalue) if len(nz) else np.nan)
        out["p_wilcoxon"], out["p_sign"], out["n_pairs_up"] = pw, ps, up
        enough = n >= min_reps
    else:
        a = L[info.loc[L.index, "group"] == control].to_numpy()
        b = L[info.loc[L.index, "group"] == case].to_numpy()
        na, nb = np.isfinite(a).sum(axis=0), np.isfinite(b).sum(axis=0)
        with np.errstate(all="ignore"):
            ma, mb = np.nanmean(a, axis=0), np.nanmean(b, axis=0)
            va, vb = np.nanvar(a, axis=0, ddof=1), np.nanvar(b, axis=0, ddof=1)
            m = mb - ma
            se_w = np.sqrt(va / na + vb / nb)
            dfw = se_w ** 4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
            tw = m / se_w
        tc = st.t.ppf(0.975, np.nan_to_num(dfw, nan=1.0).clip(1))
        out["test"] = "unpaired"
        out["n_control"], out["n_case"] = na, nb
        out["log2fc"], out["ci_low"], out["ci_high"] = m, m - tc * se_w, m + tc * se_w
        out["p_t"] = np.where((na >= 2) & (nb >= 2), 2 * st.t.sf(np.abs(tw), np.nan_to_num(dfw, nan=1.0).clip(1)), np.nan)
        dfp = (na + nb - 2).astype(float)
        with np.errstate(all="ignore"):
            s2p = ((na - 1) * va + (nb - 1) * vb) / dfp
        tm, pm, d0 = moderated(m, s2p, dfp, 1 / na + 1 / nb, prior)
        out["t_moderated"], out["p_moderated"], out["df_prior"] = tm, pm, d0
        pw = []
        for j in range(len(feats)):
            x, y = a[:, j][np.isfinite(a[:, j])], b[:, j][np.isfinite(b[:, j])]
            pw.append(float(st.mannwhitneyu(y, x).pvalue) if len(x) >= 2 and len(y) >= 2 else np.nan)
        out["p_wilcoxon"] = pw
        enough = (na >= min_reps) & (nb >= min_reps)
    out["moderated_used"] = out["p_moderated"].notna().any()
    if out["p_moderated"].isna().all():      # too few features to estimate a prior: plain t
        out["p_moderated"] = out["p_t"]
        out["t_moderated"] = np.nan
    out["tested"] = enough
    for c in ("p_t", "p_moderated", "p_wilcoxon"):
        out.loc[~out["tested"], c] = np.nan
    return out


def unit_means(X: np.ndarray, units: np.ndarray, mask: np.ndarray, min_pixels: int, feats,
               divide_by: np.ndarray | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """(units x features) mean over the pixels in mask; NaN where a unit has < min_pixels.
    divide_by: per-pixel size factors to divide by first (only the masked pixels are copied)."""
    u = units[mask]
    Xm = X[mask].astype(np.float64)       # only the masked pixels, in double precision
    if divide_by is not None:
        Xm /= divide_by[mask][:, None]
    df = pd.DataFrame(Xm, index=u, columns=feats).groupby(level=0).mean()
    n = pd.Series(u).value_counts()
    df.loc[n[n < min_pixels].index.intersection(df.index)] = np.nan
    return df, n
