"""Statistics for the analysis notebooks, computed from the tidy tables (processed_results/tidy/).

Conventions
-----------
* A *replicate* is one (pretrain_seed x split_seed) pair (x seed for the regularisation runs);
  it has one fine-tuning run per allocation alpha in {0, .1, ..., 1}.
* alpha is the allocation of group 1. Group 0's own allocation is 1 - alpha.
* Slope of group g = least-squares slope of metric_g against the group's own allocation.
  Attribute slope = mean of the two group slopes (paper §4.1).
* Delta (paper §4.1): metric of group g when trained only on g minus metric when g is absent:
  group 1: m1(alpha=1) - m1(alpha=0); group 0: m0(alpha=0) - m0(alpha=1).
"""
from __future__ import annotations

import itertools
import math
from typing import Callable, Optional

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ("loss", "balanced_acc", "auc", "acc")


# --------------------------------------------------------------------------------------
# Slopes and deltas
# --------------------------------------------------------------------------------------

def _wide(runs: pd.DataFrame, metrics=METRICS, rep_cols=("pretrain_seed", "split_seed")) -> pd.DataFrame:
    """runs (long, one row per run x eval_group) -> one row per run with <metric>_g0/_g1 columns."""
    r = runs[runs["eval_group"].isin(["0", "1"])].copy()
    r["eval_group"] = "g" + r["eval_group"].astype(str)
    keys = ["dataset", "model", "regime", "attribute", "alpha", *rep_cols, "source"]
    w = r.pivot_table(index=keys, columns="eval_group", values=list(metrics), aggfunc="first")
    w.columns = [f"{m}_{g}" for m, g in w.columns]
    return w.reset_index()


def _ols_slope(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2 or np.ptp(x) == 0:
        return np.nan
    xm = x - x.mean()
    return float(np.dot(xm, y - y.mean()) / np.dot(xm, xm))


def replicate_slopes(runs: pd.DataFrame, metrics=METRICS, alpha_range=(0.0, 1.0),
                     rep_cols=("pretrain_seed", "split_seed")) -> pd.DataFrame:
    """One row per (attribute, replicate): slope_g0, slope_g1, slope (mean), delta_g0/g1/mean,
    and the number of allocations used. alpha_range restricts the allocations used for the fit."""
    w = _wide(runs, metrics, rep_cols)
    lo, hi = alpha_range
    w = w[(w["alpha"] >= lo - 1e-9) & (w["alpha"] <= hi + 1e-9)]
    out = []
    gcols = ["dataset", "model", "regime", "attribute", *rep_cols]
    for key, g in w.groupby(gcols, dropna=False):
        rec = dict(zip(gcols, key))
        rec["n_alloc"] = g["alpha"].nunique()
        a = g["alpha"].to_numpy()
        for m in metrics:
            s0 = _ols_slope(1 - a, g[f"{m}_g0"])
            s1 = _ols_slope(a, g[f"{m}_g1"])
            rec[f"{m}_slope_g0"], rec[f"{m}_slope_g1"], rec[f"{m}_slope"] = s0, s1, np.nanmean([s0, s1])
            at1 = g[np.isclose(a, 1.0)]
            at0 = g[np.isclose(a, 0.0)]
            if len(at1) and len(at0):
                d1 = at1[f"{m}_g1"].mean() - at0[f"{m}_g1"].mean()
                d0 = at0[f"{m}_g0"].mean() - at1[f"{m}_g0"].mean()
                rec[f"{m}_delta_g0"], rec[f"{m}_delta_g1"], rec[f"{m}_delta"] = d0, d1, (d0 + d1) / 2
            else:
                rec[f"{m}_delta_g0"] = rec[f"{m}_delta_g1"] = rec[f"{m}_delta"] = np.nan
        out.append(rec)
    return pd.DataFrame(out)


def attribute_summary(rep: pd.DataFrame, value_cols=None) -> pd.DataFrame:
    """Mean, SD (ddof=1) and n over replicates for each attribute."""
    gcols = ["dataset", "model", "regime", "attribute"]
    if value_cols is None:
        value_cols = [c for c in rep.columns if c.endswith(("_slope", "_slope_g0", "_slope_g1",
                                                             "_delta", "_delta_g0", "_delta_g1"))]
    agg = rep.groupby(gcols)[value_cols].agg(["mean", "std", "count"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    return agg.reset_index()


def original_pooled_slopes(runs: pd.DataFrame, metrics=METRICS, n_div: int = 9,
                           alpha_max: Optional[float] = None) -> pd.DataFrame:
    """Faithful re-implementation of analysis_utils.get_slopes_df on the *original* run selection.

    Rows must be the runs with in_original_selection == True. The original code appends runs in
    order (prop ascending, os.listdir order within prop), fits ONE pooled regression over all runs,
    and pairs x with the *reversed* group-0 values ([::-1]). 'std' = linregress stderr / sqrt(9).
    alpha_max mimics the 'extreme allocation' filter (proportion < 15 -> alpha_max=0.15)."""
    w = _wide(runs, metrics, rep_cols=("pretrain_seed", "split_seed", "listdir_rank"))
    if alpha_max is not None:
        w = w[w["alpha"] < alpha_max]
    rows = []
    for (ds, mo, rg, attr), g in w.groupby(["dataset", "model", "regime", "attribute"]):
        g = g.sort_values(["alpha", "listdir_rank"])
        x = g["alpha"].to_numpy()
        rec = dict(dataset=ds, model=mo, regime=rg, attribute=attr, n_runs=len(g))
        for m in metrics:
            y0 = g[f"{m}_g0"].to_numpy()[::-1]
            y1 = g[f"{m}_g1"].to_numpy()
            r0 = stats.linregress(x, y0)
            r1 = stats.linregress(x, y1)
            rec[f"{m}_slope_group_0"], rec[f"{m}_slope_group_1"] = r0.slope, r1.slope
            rec[f"{m}_slope_mean"] = (r0.slope + r1.slope) / 2
            rec[f"{m}_slope_group_0_std"] = r0.stderr / np.sqrt(n_div)
            rec[f"{m}_slope_group_1_std"] = r1.stderr / np.sqrt(n_div)
            rec[f"{m}_slope_std"] = (r0.stderr + r1.stderr) / 2 / np.sqrt(n_div)
            # deltas as in get_slopes_df (element-wise arrays; mean is order independent)
            if np.isclose(x, 0).any() and np.isclose(x, 1).any():
                full0 = g.loc[np.isclose(g["alpha"], 0), f"{m}_g0"].to_numpy()
                zero0 = g.loc[np.isclose(g["alpha"], 1), f"{m}_g0"].to_numpy()
                zero1 = g.loc[np.isclose(g["alpha"], 0), f"{m}_g1"].to_numpy()
                full1 = g.loc[np.isclose(g["alpha"], 1), f"{m}_g1"].to_numpy()
                k0 = min(len(full0), len(zero0))
                k1 = min(len(full1), len(zero1))
                d0 = full0[:k0] - zero0[:k0]
                d1 = full1[:k1] - zero1[:k1]
                rec[f"{m}_diff_group_0"], rec[f"{m}_diff_group_1"] = d0.mean(), d1.mean()
                rec[f"{m}_diff_mean"] = (d0.mean() + d1.mean()) / 2
                s0 = np.std(d0, ddof=1) / np.sqrt(n_div) if len(d0) > 1 else np.nan
                s1 = np.std(d1, ddof=1) / np.sqrt(n_div) if len(d1) > 1 else np.nan
                rec[f"{m}_diff_std"] = (s0 + s1) / 2
        rows.append(rec)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Correlation tests
# --------------------------------------------------------------------------------------

def fisher_ci(r: float, n: int, level: float = 0.95):
    if n <= 3 or not np.isfinite(r):
        return (np.nan, np.nan)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    h = stats.norm.ppf(0.5 + level / 2) / math.sqrt(n - 3)
    return (float(np.tanh(z - h)), float(np.tanh(z + h)))


def _pearson(x, y):
    x = x - x.mean()
    y = y - y.mean()
    d = math.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / d) if d > 0 else np.nan


def _spearman(x, y):
    return _pearson(stats.rankdata(x), stats.rankdata(y))


_PERM_CACHE: dict = {}


def _all_perms(n: int) -> np.ndarray:
    if n not in _PERM_CACHE:
        _PERM_CACHE[n] = np.array(list(itertools.permutations(range(n))), dtype=np.int8)
    return _PERM_CACHE[n]


def permutation_pvalue(x, y, stat: Callable = _pearson, n_mc: int = 100_000, exact_max_n: int = 9,
                       rng: Optional[np.random.Generator] = None):
    """Two-sided permutation p-value of |stat(x, y)| under random pairing.
    Exact enumeration for n <= exact_max_n, else Monte Carlo with n_mc permutations
    (p = (1 + #{|T*| >= |T|}) / (1 + n_mc))."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    t0 = abs(stat(x, y))
    tol = 1e-12
    if n <= exact_max_n:
        perms = _all_perms(n)
        if stat is _spearman:
            x, y = stats.rankdata(x), stats.rankdata(y)
        if stat in (_pearson, _spearman):
            xc = x - x.mean()
            xc = xc / np.linalg.norm(xc)
            yc = y - y.mean()
            yc = yc / np.linalg.norm(yc)
            t = np.abs(yc[perms] @ xc)
        else:
            t = np.array([abs(stat(x, y[p])) for p in perms])
        return float(np.mean(t >= t0 - tol)), "exact", len(perms)
    rng = rng or np.random.default_rng(0)
    if stat is _spearman:
        x, y = stats.rankdata(x), stats.rankdata(y)
    if stat in (_pearson, _spearman):  # vectorised
        xc = (x - x.mean()) / np.linalg.norm(x - x.mean())
        yc = y - y.mean()
        yc = yc / np.linalg.norm(yc)
        cnt = 0
        for start in range(0, n_mc, 20_000):
            b = min(20_000, n_mc - start)
            idx = np.argsort(rng.random((b, n)), axis=1)
            cnt += int((np.abs(yc[idx] @ xc) >= t0 - tol).sum())
    else:
        cnt = sum(abs(stat(x, rng.permutation(y))) >= t0 - tol for _ in range(n_mc))
    return (1 + cnt) / (1 + n_mc), "mc", n_mc


def bootstrap_corr(units: pd.DataFrame, x_col: str, y_col: str, attr_col: str = "attribute",
                   x_unit_col: Optional[str] = None, n_boot: int = 10_000, seed: int = 0,
                   level: float = 0.95) -> dict:
    """Bootstrap CI for Pearson r / Spearman rho between per-attribute means.

    units: one row per (attribute, replicate) with the replicate's slope in y_col and the TV of the
    replicate's checkpoint in x_col. Within each attribute, replicates are resampled with replacement
    and per-attribute means recomputed, so both TV and slope noise propagate. If x_unit_col is
    given (e.g. 'pretrain_seed'), the TV mean is over the distinct-with-multiplicity checkpoints of the
    resampled replicates (identical to the mean of x_col over resampled rows)."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in units.groupby(attr_col, sort=True)]
    xs = [g[x_col].to_numpy(float) for g in groups]
    ys = [g[y_col].to_numpy(float) for g in groups]
    rs, rhos = np.empty(n_boot), np.empty(n_boot)
    for b in range(n_boot):
        mx = np.empty(len(groups))
        my = np.empty(len(groups))
        for i, (xa, ya) in enumerate(zip(xs, ys)):
            k = rng.integers(0, len(ya), len(ya))
            mx[i] = np.nanmean(xa[k])
            my[i] = np.nanmean(ya[k])
        rs[b] = _pearson(mx, my) if np.ptp(mx) > 0 else np.nan
        rhos[b] = _spearman(mx, my) if np.ptp(mx) > 0 else np.nan
    a = (1 - level) / 2
    return dict(boot_r_lo=float(np.nanquantile(rs, a)), boot_r_hi=float(np.nanquantile(rs, 1 - a)),
                boot_rho_lo=float(np.nanquantile(rhos, a)), boot_rho_hi=float(np.nanquantile(rhos, 1 - a)),
                boot_r_median=float(np.nanmedian(rs)), n_boot=n_boot)


def correlation_test(x, y, n_mc: int = 100_000, seed: int = 0) -> dict:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    r, p_r = stats.pearsonr(x, y)
    rho, p_rho = stats.spearmanr(x, y)
    lo, hi = fisher_ci(r, n)
    rho_lo, rho_hi = fisher_ci(rho, n)  # approximate (Fisher z on rho)
    p_perm, kind, nperm = permutation_pvalue(x, y, _pearson, n_mc, rng=np.random.default_rng(seed))
    p_perm_rho, _, _ = permutation_pvalue(x, y, _spearman, n_mc if n > 9 else n_mc,
                                          rng=np.random.default_rng(seed + 1))
    return dict(n=n, r=r, r2=r * r, p_t=p_r, r_fisher_lo=lo, r_fisher_hi=hi, rho=rho, p_rho_t=p_rho,
                rho_fisher_lo=rho_lo, rho_fisher_hi=rho_hi, p_perm=p_perm, p_perm_rho=p_perm_rho,
                perm_kind=kind, n_perm=nperm)


# --------------------------------------------------------------------------------------
# Multiple comparisons
# --------------------------------------------------------------------------------------

def holm(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def bh(p):
    p = np.asarray(p, float)
    m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m)
    running = 1.0
    for k, i in enumerate(order):
        rank = m - k
        running = min(running, p[i] * m / rank)
        adj[i] = running
    return adj


# --------------------------------------------------------------------------------------
# Pooling across datasets
# --------------------------------------------------------------------------------------

def dersimonian_laird(r, n, level: float = 0.95) -> dict:
    """Random-effects meta-analysis of correlations on the Fisher-z scale."""
    r = np.asarray(r, float)
    n = np.asarray(n, float)
    z = np.arctanh(np.clip(r, -0.999999, 0.999999))
    v = 1.0 / (n - 3)
    w = 1 / v
    zf = np.sum(w * z) / np.sum(w)
    Q = float(np.sum(w * (z - zf) ** 2))
    k = len(z)
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - (k - 1)) / c) if k > 1 else 0.0
    ws = 1 / (v + tau2)
    zr = np.sum(ws * z) / np.sum(ws)
    se = math.sqrt(1 / np.sum(ws))
    q = stats.norm.ppf(0.5 + level / 2)
    I2 = max(0.0, (Q - (k - 1)) / Q) if Q > 0 else 0.0
    p = 2 * stats.norm.sf(abs(zr / se))
    return dict(k=k, r_pooled=float(np.tanh(zr)), ci_lo=float(np.tanh(zr - q * se)),
                ci_hi=float(np.tanh(zr + q * se)), p=float(p), tau2=tau2, Q=Q,
                p_Q=float(stats.chi2.sf(Q, k - 1)) if k > 1 else np.nan, I2=I2)


def mixed_model_check(df: pd.DataFrame, y: str, x: str, group: str = "dataset") -> dict:
    """slope ~ TV + (1 | dataset) on within-dataset standardised variables (statsmodels MixedLM)."""
    import statsmodels.formula.api as smf
    d = df[[y, x, group]].dropna().copy()
    for c in (y, x):
        d[c + "_z"] = d.groupby(group)[c].transform(lambda s: (s - s.mean()) / s.std(ddof=1))
    try:
        res = smf.mixedlm(f"{y}_z ~ {x}_z", d, groups=d[group]).fit(reml=True)
        b = res.params[f"{x}_z"]
        lo, hi = res.conf_int().loc[f"{x}_z"]
        return dict(beta=float(b), ci_lo=float(lo), ci_hi=float(hi), p=float(res.pvalues[f"{x}_z"]),
                    n=len(d), converged=bool(res.converged))
    except Exception as e:  # pragma: no cover
        return dict(beta=np.nan, ci_lo=np.nan, ci_hi=np.nan, p=np.nan, n=len(d), error=repr(e))


# --------------------------------------------------------------------------------------
# Per-attribute tests
# --------------------------------------------------------------------------------------

def per_attribute_tests(rep: pd.DataFrame, col: str = "loss_slope", random_attr: str = "Random") -> pd.DataFrame:
    """One-sample t-test of replicate slopes vs 0, and Welch t-test vs the Random attribute,
    with BH correction within each (dataset, model, regime)."""
    rows = []
    for key, g in rep.groupby(["dataset", "model", "regime"]):
        rnd = g.loc[g["attribute"] == random_attr, col].dropna().to_numpy()
        for attr, ga in g.groupby("attribute"):
            v = ga[col].dropna().to_numpy()
            t, p = stats.ttest_1samp(v, 0.0) if len(v) > 1 else (np.nan, np.nan)
            if len(rnd) > 1 and attr != random_attr and len(v) > 1:
                tr, pr = stats.ttest_ind(v, rnd, equal_var=False)
            else:
                tr, pr = np.nan, np.nan
            rows.append(dict(dataset=key[0], model=key[1], regime=key[2], attribute=attr, metric=col,
                             n=len(v), mean=v.mean() if len(v) else np.nan,
                             sd=v.std(ddof=1) if len(v) > 1 else np.nan,
                             ci_lo=(v.mean() - stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else np.nan,
                             ci_hi=(v.mean() + stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else np.nan,
                             t_vs0=t, p_vs0=p, random_mean=rnd.mean() if len(rnd) else np.nan,
                             t_vs_random=tr, p_vs_random=pr))
    out = pd.DataFrame(rows)
    for pcol in ("p_vs0", "p_vs_random"):
        out[pcol + "_bh"] = np.nan
        for key, g in out.groupby(["dataset", "model", "regime"]):
            ok = g[pcol].notna()
            if ok.any():
                out.loc[g.index[ok], pcol + "_bh"] = bh(g.loc[ok, pcol].to_numpy())
    return out


# --------------------------------------------------------------------------------------
# Phase 2 additions (2026-11-29): vectorised bootstrap, block permutation, extreme slopes
# --------------------------------------------------------------------------------------

def _rowwise_pearson(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Pearson r of each row of X with the same row of Y (NaN where a row is constant)."""
    Xc = X - X.mean(axis=1, keepdims=True)
    Yc = Y - Y.mean(axis=1, keepdims=True)
    den = np.sqrt((Xc ** 2).sum(axis=1) * (Yc ** 2).sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (Xc * Yc).sum(axis=1) / den
    r[~(den > 1e-300)] = np.nan
    return r


def bootstrap_corr_clustered(units: pd.DataFrame, x_col: str, y_col: str, point_col: str = "attribute",
                             cluster_col: str = "attribute", rep_col: str = "rep", n_boot: int = 10_000,
                             seed: int = 0, level: float = 0.95, abs_means: bool = False) -> dict:
    """Vectorised replicate bootstrap of Pearson r / Spearman rho between per-point means.

    units: one row per (point, replicate) with the replicate's y (e.g. slope) and x (e.g. the TV of
    the replicate's checkpoint). Points are grouped into clusters (e.g. the two groups of one
    attribute); within each cluster the *replicate ids* are resampled with replacement, and every
    point of that cluster uses the same resampled replicates (so paired groups stay paired).
    With point_col == cluster_col == 'attribute' this is the same procedure as bootstrap_corr
    (different random stream). Missing (point, replicate) values are ignored (nanmean).
    abs_means: correlate |mean x| with |mean y| (absolute value taken after averaging)."""
    rng = np.random.default_rng(seed)
    MX, MY = [], []
    for _, g in units.groupby(cluster_col, sort=True):
        reps = np.array(sorted(g[rep_col].astype(str).unique()))
        pts = sorted(g[point_col].unique())
        X = np.full((len(pts), len(reps)), np.nan)
        Y = np.full((len(pts), len(reps)), np.nan)
        pi = {p: i for i, p in enumerate(pts)}
        ri = {r: j for j, r in enumerate(reps)}
        for p, r, xv, yv in zip(g[point_col], g[rep_col].astype(str), g[x_col], g[y_col]):
            X[pi[p], ri[r]] = xv
            Y[pi[p], ri[r]] = yv
        k = rng.integers(0, len(reps), (n_boot, len(reps)))
        with np.errstate(invalid="ignore"), np.testing.suppress_warnings() as sup:
            sup.filter(RuntimeWarning)
            MX.append(np.nanmean(X[:, k], axis=2).T)   # (n_boot, n_pts)
            MY.append(np.nanmean(Y[:, k], axis=2).T)
    MX = np.concatenate(MX, axis=1)
    MY = np.concatenate(MY, axis=1)
    if abs_means:
        MX, MY = np.abs(MX), np.abs(MY)
    ok = np.isfinite(MX).all(axis=1) & np.isfinite(MY).all(axis=1)
    rs = np.full(n_boot, np.nan)
    rhos = np.full(n_boot, np.nan)
    rs[ok] = _rowwise_pearson(MX[ok], MY[ok])
    rhos[ok] = _rowwise_pearson(stats.rankdata(MX[ok], axis=1), stats.rankdata(MY[ok], axis=1))
    a = (1 - level) / 2
    return dict(boot_r_lo=float(np.nanquantile(rs, a)), boot_r_hi=float(np.nanquantile(rs, 1 - a)),
                boot_rho_lo=float(np.nanquantile(rhos, a)), boot_rho_hi=float(np.nanquantile(rhos, 1 - a)),
                boot_r_median=float(np.nanmedian(rs)), n_boot=n_boot, n_boot_valid=int(np.isfinite(rs).sum()))


def block_permutation_pvalue(x, y, block, rank: bool = False, n_mc: int = 100_000, seed: int = 0):
    """Two-sided permutation p-value of |r| (or |rho| if rank) for clustered points (e.g. the two
    groups of each attribute). Null: blocks of y are exchangeable between blocks and points are
    exchangeable within a block. Each draw permutes the blocks of equal size among themselves and
    shuffles points within blocks. Monte Carlo, p = (1 + #{|T*| >= |T|}) / (1 + n_mc)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    block = np.asarray(block)
    if rank:
        x, y = stats.rankdata(x), stats.rankdata(y)
    xc = x - x.mean()
    xc = xc / np.linalg.norm(xc)
    yc = y - y.mean()
    yc = yc / np.linalg.norm(yc)
    t0 = abs(float(xc @ yc))
    rng = np.random.default_rng(seed)
    ub = list(dict.fromkeys(block.tolist()))
    idx_of = {b: np.flatnonzero(block == b) for b in ub}
    sizes = {}
    for b in ub:
        sizes.setdefault(len(idx_of[b]), []).append(b)
    cnt = 0
    for start in range(0, n_mc, 10_000):
        nb = min(10_000, n_mc - start)
        P = np.empty((nb, len(y)), dtype=np.int64)
        for s, bl in sizes.items():
            src = np.stack([idx_of[b] for b in bl])            # (n_blocks_s, s)
            perm_b = np.argsort(rng.random((nb, len(bl))), axis=1)
            within = np.argsort(rng.random((nb, len(bl), s)), axis=2)
            chosen = src[perm_b]                               # (nb, n_blocks_s, s)
            chosen = np.take_along_axis(chosen, within, axis=2)
            dest = src[None, :, :].repeat(nb, axis=0)
            P[np.arange(nb)[:, None, None], dest] = chosen
        cnt += int((np.abs(yc[P] @ xc) >= t0 - 1e-12).sum())
    return (1 + cnt) / (1 + n_mc), "block_mc", n_mc


def extreme_replicate_slopes(runs: pd.DataFrame, metrics=("loss", "balanced_acc"),
                             rep_cols=("pretrain_seed", "split_seed")) -> pd.DataFrame:
    """Per-replicate extreme-allocation slopes on each group's OWN allocation (the paper's intended
    definition, not the buggy 0-10 %-only version):
      <m>_ext_low  = mean(slope of g1 over alpha in [0, .1], slope of g0 over alpha in [.9, 1])  (own 0-10 %)
      <m>_ext_high = mean(slope of g1 over alpha in [.9, 1], slope of g0 over alpha in [0, .1])  (own 90-100 %)
      <m>_ext_both = mean of the four."""
    lo = replicate_slopes(runs, metrics, (0.0, 0.1), rep_cols)
    hi = replicate_slopes(runs, metrics, (0.9, 1.0), rep_cols)
    keys = ["dataset", "model", "regime", "attribute", *rep_cols]
    m = lo.merge(hi, on=keys, suffixes=("_lo", "_hi"))
    out = m[keys].copy()
    for k in metrics:
        out[f"{k}_ext_low"] = (m[f"{k}_slope_g1_lo"] + m[f"{k}_slope_g0_hi"]) / 2
        out[f"{k}_ext_high"] = (m[f"{k}_slope_g1_hi"] + m[f"{k}_slope_g0_lo"]) / 2
        out[f"{k}_ext_both"] = (m[f"{k}_slope_lo"] + m[f"{k}_slope_hi"]) / 2
    return out


# --------------------------------------------------------------------------------------
# Phase 3: one covariate added to a linear model with controls (Freedman-Lane etc.)
# --------------------------------------------------------------------------------------

def strata_permutations(strata, n_perm: int, seed: int = 0) -> np.ndarray:
    """(n_perm, n) index matrix; each row permutes positions only within their stratum."""
    strata = np.asarray(strata)
    n = len(strata)
    rng = np.random.default_rng(seed)
    P = np.tile(np.arange(n), (n_perm, 1))
    for s in pd.unique(strata):
        ix = np.flatnonzero(strata == s)
        if len(ix) > 1:
            P[:, ix] = ix[np.argsort(rng.random((n_perm, len(ix))), axis=1)]
    return P


def _t_added(Q0: np.ndarray, Yr: np.ndarray, Xr: np.ndarray, df: int) -> np.ndarray:
    """t of the added column given residualised y (rows) and residualised x (rows, or one row)."""
    sxx = np.sum(Xr * Xr, axis=1)
    sxy = np.sum(Xr * Yr, axis=1)
    rss = np.sum(Yr * Yr, axis=1) - sxy ** 2 / sxx
    se = np.sqrt(np.maximum(rss, 0) / df / sxx)
    return (sxy / sxx) / se


def added_variable_permutation(y, X0, x, strata=None, n_perm: int = 10_000, seed: int = 0) -> dict:
    """Permutation p-values for the t-statistic of covariate x in OLS y ~ X0 + x.

    X0 must contain the intercept / fixed-effect columns. Two schemes:
      freedman_lane : permute the residuals of the reduced model y ~ X0 (within strata), add back the
                      reduced-model fit, refit the full model (Freedman & Lane 1983).
      permute_x     : permute x within strata, refit (simple check; ignores x-control correlation).
    p = (1 + #{|t*| >= |t_obs|}) / (1 + n_perm)."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    X0 = np.asarray(X0, float)
    n, k0 = X0.shape
    df = n - k0 - 1
    Q0, _ = np.linalg.qr(X0)
    res = lambda M: M - (M @ Q0) @ Q0.T  # noqa: E731  (rows are vectors)
    yr = res(y[None, :])
    xr = res(x[None, :])
    t_obs = float(_t_added(Q0, yr, xr, df)[0])
    P = strata_permutations(np.zeros(n) if strata is None else strata, n_perm, seed)
    e0 = yr[0]
    t_fl = _t_added(Q0, res(e0[P]), xr, df)
    t_px = _t_added(Q0, yr, res(x[P]), df)
    tol = 1e-10 * max(1.0, abs(t_obs))
    return dict(t_obs=t_obs, df=df, n_perm=n_perm,
                p_freedman_lane=(1 + int(np.sum(np.abs(t_fl) >= abs(t_obs) - tol))) / (1 + n_perm),
                p_permute_x=(1 + int(np.sum(np.abs(t_px) >= abs(t_obs) - tol))) / (1 + n_perm))


def partial_corr(y, x, Z=None) -> dict:
    """Partial Pearson r of x and y given the columns of Z (an intercept is always included),
    with the t-test p-value on n - k - 2 df (k = number of Z columns). NaN if df < 1."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    n = len(y)
    Z = np.ones((n, 1)) if Z is None else np.column_stack([np.ones(n), np.asarray(Z, float)])
    Q, _ = np.linalg.qr(Z)
    k = np.linalg.matrix_rank(Z)
    ry = y - Q @ (Q.T @ y)
    rx = x - Q @ (Q.T @ x)
    df = n - k - 1
    if df < 1 or np.allclose(rx, 0) or np.allclose(ry, 0):
        return dict(r=np.nan, p=np.nan, df=df, n=n)
    r = float(np.dot(rx, ry) / np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    t = r * math.sqrt(df / max(1e-300, 1 - r * r))
    return dict(r=r, p=float(2 * stats.t.sf(abs(t), df)), df=df, n=n)


def loo_predictions(y, X) -> np.ndarray:
    """Exact leave-one-out OLS predictions via the hat matrix: yhat_(-i) = y_i - e_i / (1 - h_ii)."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    H = X @ np.linalg.pinv(X)
    e = y - H @ y
    h = np.clip(np.diag(H), None, 1 - 1e-12)
    return y - e / (1 - h)


def vif(X: pd.DataFrame, cols=None) -> pd.Series:
    """Variance inflation factors of `cols` (default: all) in design X (which should include the
    intercept / fixed-effect columns): VIF_j = 1 / (1 - R^2_j), R^2_j from regressing column j on the rest."""
    cols = list(X.columns) if cols is None else list(cols)
    out = {}
    for c in cols:
        others = X.drop(columns=[c]).to_numpy(float)
        v = X[c].to_numpy(float)
        fit = others @ np.linalg.lstsq(others, v, rcond=None)[0]
        ss = np.sum((v - v.mean()) ** 2)
        r2 = 1 - np.sum((v - fit) ** 2) / ss if ss > 0 else np.nan
        out[c] = 1 / (1 - r2) if r2 < 1 else np.inf
    return pd.Series(out)


# --------------------------------------------------------------------------------------
# Notebook adapters: tidy tables -> the data frames the analysis notebooks already use
# (get_summary_df / get_slopes_df / distance CSV layouts), on the deduplicated design
# (one run per pre-training checkpoint x data split x allocation).
# --------------------------------------------------------------------------------------

def _tidy_dir(tidy_dir: Optional[str] = None) -> str:
    if tidy_dir is not None:
        return tidy_dir
    import os
    return os.path.join(os.getcwd(), "processed_results", "tidy")


def _short(attr: str) -> str:
    return str(attr).replace("_binary", "")


def load_tidy_runs(table: str, attributes=None, tidy_dir: Optional[str] = None,
                   rep_cols=("pretrain_seed", "split_seed")):
    """Read processed_results/tidy/runs_<table>.parquet and return (all_runs_df, summary_df) in the
    layout of analysis_utils.get_summary_df, restricted to the selected (deduplicated) runs.
    all_runs_df also carries the replicate ids (rep_cols), needed for per-replicate slopes."""
    import os
    r = pd.read_parquet(os.path.join(_tidy_dir(tidy_dir), f"runs_{table}.parquet"))
    if "selected" in r.columns:
        r = r[r["selected"].astype(bool)]
    r = r.copy()
    code = r["attr_code"] if "attr_code" in r.columns else r["attribute"]
    r["subgroup"] = code.astype(str)
    if attributes is not None:
        r = r[r["subgroup"].isin(list(attributes))]
    r["proportion"] = np.rint(r["alpha"].astype(float) * 100).astype(int)
    fam = r["family"].astype(str) if "family" in r.columns else pd.Series("tidy", index=r.index)
    r["experiment"] = fam + "_alloc_" + r["subgroup"] + "_" + r["proportion"].astype(str)
    keys = ["experiment", "subgroup", "proportion", *rep_cols, "source"]
    for c in (*rep_cols, "source"):  # FM tables have no checkpoint id: keep those rows in the pivot
        r[c] = r[c].astype(object).where(r[c].notna(), "")
    r["eval_group"] = r["eval_group"].astype(str)
    w = r.pivot_table(index=keys, columns="eval_group", values=list(METRICS), aggfunc="first")
    out = pd.DataFrame(index=w.index)
    for m in METRICS:
        out[f"{m}_group_0"] = w[(m, "0")]
        out[f"{m}_group_1"] = w[(m, "1")]
        if m != "loss":
            out[f"{m}_mean"] = w[(m, "all")] if (m, "all") in w.columns else np.nan
    all_runs_df = out.reset_index().sort_values(["subgroup", "proportion", *rep_cols]).reset_index(drop=True)
    if attributes is not None:  # keep the order of `attributes`, as get_summary_df did (the plots' x order follows it)
        rank = {a: i for i, a in enumerate(dict.fromkeys(attributes))}
        all_runs_df = all_runs_df.sort_values("subgroup", key=lambda s: s.map(rank), kind="stable").reset_index(drop=True)
    all_runs_df["run_id"] = all_runs_df.groupby(["subgroup", "proportion"]).cumcount()
    summary_df = all_runs_df.groupby("experiment").agg({
        "balanced_acc_group_0": ["mean", "std"], "balanced_acc_group_1": ["mean", "std"],
        "balanced_acc_mean": ["mean", "std"], "acc_group_0": ["mean", "std"], "acc_group_1": ["mean", "std"],
        "acc_mean": ["mean", "std"], "loss_group_0": ["mean", "std"], "loss_group_1": ["mean", "std"],
        "auc_mean": ["mean", "std", "count"], "auc_group_0": ["mean", "std"], "auc_group_1": ["mean", "std"],
    })
    summary_df["experiment"] = summary_df.index
    summary_df["subgroup"] = summary_df["experiment"].str.extract(r"alloc_(.+)_\d+$")[0]
    summary_df["proportion"] = summary_df["experiment"].str.split("_").str[-1].astype(int)
    summary_df["count"] = summary_df[("auc_mean", "count")]
    summary_df = summary_df.drop(columns=[("auc_mean", "count")])
    return all_runs_df, summary_df


def _all_runs_wide(all_runs_df: pd.DataFrame, metrics, rep_cols) -> pd.DataFrame:
    w = pd.DataFrame({"dataset": "", "model": "", "regime": "", "attribute": all_runs_df["subgroup"],
                      "alpha": all_runs_df["proportion"].astype(float) / 100})
    for c in rep_cols:
        w[c] = all_runs_df[c].to_numpy()
    for m in metrics:
        w[f"{m}_g0"] = all_runs_df[f"{m}_group_0"].astype(float).to_numpy()
        w[f"{m}_g1"] = all_runs_df[f"{m}_group_1"].astype(float).to_numpy()
    return w


def _replicate_rows(w: pd.DataFrame, metrics, alpha_range, rep_cols) -> pd.DataFrame:
    """Same computation as replicate_slopes(), on an already-wide frame."""
    lo, hi = alpha_range
    w = w[(w["alpha"] >= lo - 1e-9) & (w["alpha"] <= hi + 1e-9)]
    out = []
    gcols = ["attribute", *rep_cols]
    for key, g in w.groupby(gcols, dropna=False):
        rec = dict(zip(gcols, key))
        a = g["alpha"].to_numpy()
        for m in metrics:
            s0 = _ols_slope(1 - a, g[f"{m}_g0"])
            s1 = _ols_slope(a, g[f"{m}_g1"])
            rec[f"{m}_slope_g0"], rec[f"{m}_slope_g1"], rec[f"{m}_slope"] = s0, s1, np.nanmean([s0, s1])
            at1, at0 = g[np.isclose(a, 1.0)], g[np.isclose(a, 0.0)]
            if len(at1) and len(at0):
                d1 = at1[f"{m}_g1"].mean() - at0[f"{m}_g1"].mean()
                d0 = at0[f"{m}_g0"].mean() - at1[f"{m}_g0"].mean()
                rec[f"{m}_delta_g0"], rec[f"{m}_delta_g1"], rec[f"{m}_delta"] = d0, d1, (d0 + d1) / 2
            else:
                rec[f"{m}_delta_g0"] = rec[f"{m}_delta_g1"] = rec[f"{m}_delta"] = np.nan
        out.append(rec)
    return pd.DataFrame(out)


def get_replicate_slopes_df(all_runs_df: pd.DataFrame, metrics, subgroups=None,
                            rep_cols=("pretrain_seed", "split_seed"), alpha_range=(0.0, 1.0),
                            return_replicates: bool = False):
    """Drop-in replacement for analysis_utils.get_slopes_df on the deduplicated design.

    Slopes are fitted per replicate (checkpoint x split) against each group's own allocation and then
    averaged over replicates; *_std columns are the SD (ddof=1) across replicates (not a regression
    stderr). Column names are those of get_slopes_df ('subgroup' without '_binary')."""
    df = all_runs_df if subgroups is None else all_runs_df[all_runs_df["subgroup"].isin(list(subgroups))]
    rep = _replicate_rows(_all_runs_wide(df, metrics, rep_cols), metrics, alpha_range, rep_cols)
    rows = []
    for attr, g in rep.groupby("attribute", sort=False):
        row = {"subgroup": attr, "n_replicates": len(g)}
        for m in metrics:
            for src, dst in ((f"{m}_slope_g0", f"{m}_slope_group_0"), (f"{m}_slope_g1", f"{m}_slope_group_1"),
                             (f"{m}_slope", f"{m}_slope_mean"),
                             (f"{m}_delta_g0", f"{m}_diff_group_0"), (f"{m}_delta_g1", f"{m}_diff_group_1"),
                             (f"{m}_delta", f"{m}_diff_mean")):
                row[dst] = g[src].mean()
            row[f"{m}_slope_group_0_std"] = g[f"{m}_slope_g0"].std(ddof=1)
            row[f"{m}_slope_group_1_std"] = g[f"{m}_slope_g1"].std(ddof=1)
            row[f"{m}_slope_std"] = g[f"{m}_slope"].std(ddof=1)
            row[f"{m}_diff_group_0_std"] = g[f"{m}_delta_g0"].std(ddof=1)
            row[f"{m}_diff_group_1_std"] = g[f"{m}_delta_g1"].std(ddof=1)
            row[f"{m}_diff_std"] = g[f"{m}_delta"].std(ddof=1)
        rows.append(row)
    slopes_df = pd.DataFrame(rows)
    order = list(dict.fromkeys(df["subgroup"]))
    slopes_df["_o"] = slopes_df["subgroup"].map({s: i for i, s in enumerate(order)})
    slopes_df = slopes_df.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    slopes_df["subgroup"] = slopes_df["subgroup"].str.replace("_binary", "", regex=False)
    if return_replicates:
        rep["subgroup"] = rep["attribute"].str.replace("_binary", "", regex=False)
        return slopes_df, rep
    return slopes_df


def get_extreme_slopes_df(all_runs_df: pd.DataFrame, metrics, subgroups=None,
                          rep_cols=("pretrain_seed", "split_seed")) -> pd.DataFrame:
    """Extreme-allocation sensitivity on each group's OWN allocation: the mean of the slopes fitted over
    own allocation 0-10 % and 90-100 % (group 1: alpha in [0, .1] and [.9, 1]; group 0: the mirror).
    Per replicate, then averaged; *_std = SD across replicates. Same columns as get_replicate_slopes_df
    for <m>_slope_mean / <m>_slope_std, plus <m>_slope_low_* (own 0-10 %) and <m>_slope_high_* (90-100 %)."""
    df = all_runs_df if subgroups is None else all_runs_df[all_runs_df["subgroup"].isin(list(subgroups))]
    w = _all_runs_wide(df, metrics, rep_cols)
    lo = _replicate_rows(w, metrics, (0.0, 0.1), rep_cols)
    hi = _replicate_rows(w, metrics, (0.9, 1.0), rep_cols)
    m_ = lo.merge(hi, on=["attribute", *rep_cols], suffixes=("_lo", "_hi"))
    rows = []
    for attr, g in m_.groupby("attribute", sort=False):
        row = {"subgroup": attr, "n_replicates": len(g)}
        for m in metrics:
            low = (g[f"{m}_slope_g1_lo"] + g[f"{m}_slope_g0_hi"]) / 2   # own 0-10 %
            high = (g[f"{m}_slope_g1_hi"] + g[f"{m}_slope_g0_lo"]) / 2  # own 90-100 %
            both = (g[f"{m}_slope_lo"] + g[f"{m}_slope_hi"]) / 2
            for name, v in (("", both), ("_low", low), ("_high", high)):
                row[f"{m}_slope{name}_mean"] = v.mean()
                row[f"{m}_slope{name}_std"] = v.std(ddof=1)
        rows.append(row)
    out = pd.DataFrame(rows)
    out["subgroup"] = out["subgroup"].str.replace("_binary", "", regex=False)
    return out


# REVISION N31: error bars as in the paper (pooled-regression stderr / sqrt(n_runs))
PAPER_ERR_DIV = 9  # analysis_utils.get_slopes_df divided by sqrt(max_count) with max_count = 9 in every regime


def pooled_slope_errorbars(runs: pd.DataFrame, metric: str = "loss", rep_cols=("pretrain_seed", "split_seed"),
                           alpha_ranges=((0.0, 1.0),), n_div: int = PAPER_ERR_DIV) -> pd.DataFrame:
    """y error bars of the original submission (analysis_utils.get_slopes_df), computed on the given run set.

    For each attribute and group: ONE least-squares fit of the per-run metric on the group's own allocation
    (group 1: alpha; group 0: 1 - alpha, what get_slopes_df's reversed group-0 values amount to on a complete
    allocation grid), pooled over all runs (every replicate x allocation); bar = stderr of that slope / sqrt(n_div).
    The paper used n_div = 9 in every regime (also for the 3-replicate from-scratch runs). The attribute-level bar
    (attribute slope = mean of the two group slopes, Fig 4 / Fig 8 / distance scatters) is the mean of the two group
    bars, as in the paper. With several alpha_ranges (extreme allocations: ((0, .1), (.9, 1))) the fits are done
    per range and the bars averaged, as the plotted slope is the mean of the per-range slopes.

    runs: tidy runs table (long, one row per run x eval_group) or all_runs_df from load_tidy_runs.
    Returns one row per attribute ('subgroup', without '_binary'): n_runs, n_replicates, the pooled slopes
    <metric>_pooled_slope_group_0/1 (for checking), <metric>_slope_group_0_err, <metric>_slope_group_1_err and
    <metric>_slope_err."""
    if "eval_group" in runs.columns:  # long tidy runs
        r = runs[runs["eval_group"].astype(str).isin(["0", "1"])].copy()
        r["eval_group"] = "g" + r["eval_group"].astype(str)
        for c in rep_cols:  # scratch / FM tables have no checkpoint id: keep those rows in the pivot
            r[c] = r[c].astype(object).where(r[c].notna(), "")
        w = r.pivot_table(index=["attribute", "alpha", *rep_cols], columns="eval_group", values=metric,
                          aggfunc="first")
        w.columns = [f"{metric}_{g}" for g in w.columns]
        w = w.reset_index()
    else:  # all_runs_df layout
        w = _all_runs_wide(runs, (metric,), rep_cols)
    w["alpha"] = w["alpha"].astype(float)
    rows = []
    for attr, g in w.groupby("attribute", sort=False):
        row = {"subgroup": _short(attr), "n_runs": len(g),
               "n_replicates": g[list(rep_cols)].astype(str).drop_duplicates().shape[0]}
        fits = {0: [], 1: []}
        for lo, hi in alpha_ranges:
            s = g[(g["alpha"] >= lo - 1e-9) & (g["alpha"] <= hi + 1e-9)]
            a = s["alpha"].to_numpy()
            for k, x in ((0, 1 - a), (1, a)):
                y = s[f"{metric}_g{k}"].to_numpy(float)
                ok = np.isfinite(y)
                fits[k].append(stats.linregress(x[ok], y[ok]))
        for k in (0, 1):
            row[f"{metric}_pooled_slope_group_{k}"] = np.mean([f.slope for f in fits[k]])
            row[f"{metric}_slope_group_{k}_err"] = np.mean([f.stderr for f in fits[k]]) / np.sqrt(n_div)
        row[f"{metric}_slope_err"] = (row[f"{metric}_slope_group_0_err"] + row[f"{metric}_slope_group_1_err"]) / 2
        rows.append(row)
    return pd.DataFrame(rows)


_DIST_NAMES ={"TV": "TVD", "FD": "FID", "WD": "WD", "MMD": "MMD"}


def load_tidy_distances(table: str, metrics=("TV", "WD", "FD"), tidy_dir: Optional[str] = None,
                        attributes=None) -> pd.DataFrame:
    """Read processed_results/tidy/distances_<table>.parquet (full feature space, one value per checkpoint)
    and return the layout of the *_mean_distances*.csv files: column 'Unnamed: 0' = attribute (without
    '_binary'), <TVD|WD|FID|MMD>_g0_vs_g1_mean / _std, mean and SD (ddof=1) over checkpoints."""
    import os
    d = pd.read_parquet(os.path.join(_tidy_dir(tidy_dir), f"distances_{table}.parquet"))
    d = d[(d["comparison"] == "g0_vs_g1") & (d["y"].astype(str) == "mean")]
    if "is_ckpt_value" in d.columns:
        d = d[d["is_ckpt_value"].astype(bool)]
    d = d.assign(attr=d["attribute"].map(_short))
    if attributes is not None:
        d = d[d["attr"].isin([_short(a) for a in attributes])]
    out = pd.DataFrame(index=pd.Index(list(dict.fromkeys(d["attr"])), name="Unnamed: 0"))
    for m in metrics:
        g = d[d["metric"] == m].groupby("attr")["value"]
        name = _DIST_NAMES.get(m, m)
        out[f"{name}_g0_vs_g1_mean"] = g.mean()
        out[f"{name}_g0_vs_g1_std"] = g.std(ddof=1)
    return out.reset_index()


# --------------------------------------------------------------------------------------
# Legend text and adjusted p-values (from final_notebooks/statistics.ipynb)
# --------------------------------------------------------------------------------------

def format_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "p = n/a"
    if p < 0.001:
        return "p < 0.001"
    if p < 0.1:
        return f"p = {p:.3f}"
    return f"p = {p:.2f}"


def corr_label(r: float, p: float) -> str:
    """Scatter-legend text: signed Pearson r and the (adjusted) p-value, e.g. 'r = −0.80, p = 0.049'."""
    return f"r = {r:.2f}, {format_p(p)}".replace("-", "−")


def load_tests(path: Optional[str] = None) -> pd.DataFrame:
    """The test table written by final_notebooks/statistics.ipynb (one row per correlation test)."""
    import os
    path = path or os.path.join(os.getcwd(), "processed_results", "stats", "tests.csv")
    return pd.read_csv(path)


def adjusted_p(tests: pd.DataFrame, setting: str, x: str = "TV", y: str = "loss_slope",
               attr_set: Optional[str] = None) -> float:
    """Adjusted p of one test: Benjamini-Hochberg within each family, the primary family included (REVISION N30;
    the column 'p_adj' of tests.csv). attr_set: None = the set used in the figures (MIMIC DenseNet without PatientOrientation)."""
    q = tests[(tests["setting"] == setting) & (tests["x"] == x) & (tests["y"] == y)]
    if attr_set is not None:
        q = q[q["attr_set"] == attr_set]
    elif "figure_set" in q.columns:
        q = q[q["figure_set"].astype(bool)]
    if len(q) != 1:
        raise KeyError(f"{len(q)} tests match {setting} {x} {y} {attr_set}")
    return float(q["p_adj"].iloc[0])
