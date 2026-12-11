"""Summary tables and paired statistics (Wilcoxon signed-rank, Holm, rank-biserial r)."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PAIRS = [("SIFT_1024", "SP_SuperGlue_subpix"), ("SIFT_1024", "SP_RANSAC_subpix"),
         ("SP_RANSAC_subpix", "SP_SuperGlue_subpix")]


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx])
        adj[idx] = min(1.0, run)
    return adj


def rank_biserial(d):
    """Matched-pairs rank-biserial correlation; negative = first method lower (better)."""
    rk = d.abs().rank()
    return (rk[d > 0].sum() - rk[d < 0].sum()) / rk.sum()


def paired(df, a, b, index, value="tre_corr"):
    """Paired Wilcoxon of methods a vs b over units defined by `index`. Failures (NaN) dropped pairwise."""
    w = df.pivot_table(index=index, columns="method", values=value)[[a, b]].dropna()
    d = w[a] - w[b]
    if len(d) < 6 or (d == 0).all():
        return {"n": len(d), "median_diff": d.median() if len(d) else np.nan, "p": np.nan, "r": np.nan}
    return {"n": len(d), "median_diff": d.median(), "p": wilcoxon(w[a], w[b])[1], "r": rank_biserial(d)}


def test_table(df, unit_index, group_cols, pairs=PAIRS, value="tre_corr"):
    """One paired test per (pair, group); Holm across all tests in the table."""
    rows = []
    for a, b in pairs:
        for keys, sub in df.groupby(group_cols, sort=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            rows.append({"A": a, "B": b, **dict(zip(group_cols, keys)), **paired(sub, a, b, unit_index, value)})
    t = pd.DataFrame(rows)
    ok = t.p.notna()
    t.loc[ok, "p_holm"] = holm(t.loc[ok, "p"])
    t["sig_holm"] = t.p_holm < 0.05
    return t


def summary(df, conditions):
    return df.groupby(["condition", "method"]).agg(
        median_corr=("tre_corr", "median"), median_raw=("tre_raw", "median"),
        p90=("tre_corr", lambda x: np.nanpercentile(x, 90)),
        fail=("success", lambda s: int((~s.astype(bool)).sum())),
        success_lt2px=("tre_corr", lambda x: np.mean(np.nan_to_num(x, nan=np.inf) < 2)),
        n=("tre_corr", "size")).reindex(conditions, level=0)
