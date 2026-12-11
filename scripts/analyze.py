"""Reproduce the paper's tables and tests from the saved CSVs (seconds; nothing is re-registered).

    python scripts/analyze.py --dataset plism
    python scripts/analyze.py --dataset canine
"""
import argparse

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage

from common import DATASETS, path, read_csv
from xdevreg.reference import add_plausibility_columns
from xdevreg.stats import PAIRS, paired, summary, test_table

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def retained_results(cfg, scale_bound=0.02, max_rot=1.0):
    off = add_plausibility_columns(read_csv(cfg["offset"]), scale_bound, max_rot)
    res = read_csv(cfg["results"])
    key = cfg["unit"] + ["condition"]
    keep = set(map(tuple, off.loc[off.plausible, key].values))
    mask = (res.condition == cfg["control"]).values | np.array([tuple(k) in keep for k in res[key].values])
    return res[mask].copy(), res, off


def core_labels(res):
    """PLISM: TMA cores = single-linkage clusters of tile centres (5,000 px cut), per stain."""
    c = res.filename.str.replace(".png", "", regex=False).str.split("_", expand=True).astype(float)
    res = res.assign(cx=(c[0] + c[2]) / 2, cy=(c[1] + c[3]) / 2)
    lab = {}
    for s, u in res.drop_duplicates(["stain", "filename"]).groupby("stain"):
        cl = fcluster(linkage(u[["cx", "cy"]].values, "single"), 5000, "distance")
        lab.update({(s, f): f"{s}_{k}" for f, k in zip(u.filename, cl)})
    return res.assign(core=[lab[(s, f)] for s, f in zip(res.stain, res.filename)])


def main(name):
    cfg = DATASETS[name]
    conds = cfg["conditions"]
    res, res_all, off = retained_results(cfg)

    print(f"===== {name.upper()} =====")
    qc = off.groupby("condition").agg(pairs=("ecc_ok", "size"),
                                      not_converged=("ecc_ok", lambda s: int((~s.astype(bool)).sum())),
                                      kept=("plausible", "sum"))
    qc["implausible"] = qc.pairs - qc.not_converged - qc.kept
    print("\nReference QC:\n", qc[["pairs", "not_converged", "implausible", "kept"]])
    print("Tasks in corrected analysis:", res.drop_duplicates(cfg["unit"] + ["condition"]).shape[0])

    k = off[off.plausible]
    print("\nResidual device offset on retained pairs (median grid displacement, px):")
    print(k.groupby("condition").agg(ecc=("ecc_px", "median"), sift=("sift_px", "median"),
                                     tx=("N02", "median"), ty=("N12", "median")).round(2))

    sm = summary(res, conds)
    print("\nTable 1 (median TRE, px):\n", sm.round(3))
    sm.round(4).to_csv(path(f"results/{name}/summary_table1.csv"))

    groups = cfg["group"] + ["condition"]
    t = test_table(res, cfg["unit"], groups)
    t.to_csv(path(f"results/{name}/wilcoxon_holm_tiles.csv"), index=False)
    print(f"\nPer-tile paired Wilcoxon, Holm over {len(t)} tests:")
    print(t.round(4).to_string(index=False))

    if name == "plism":
        r = core_labels(res)
        per = r.groupby(["core", "condition", "method"]).tre_corr.median().reset_index()
        tc = test_table(per, ["core"], ["condition"], pairs=PAIRS[:2])
        print("\nPer-core medians (independent units):\n", tc.round(4).to_string(index=False))
    else:
        per = res.groupby(["sample_id", "condition", "method"]).tre_corr.median().reset_index()
        ts = test_table(per, ["sample_id"], ["condition"])
        print("\nPer-specimen medians (independent units):\n", ts.round(4).to_string(index=False))
        w = per.pivot_table(index=["sample_id", "condition"], columns="method", values="tre_corr")
        print("Specimens where SIFT < SP+SuperGlue:\n",
              (w.SIFT_1024 < w.SP_SuperGlue_subpix).groupby(level=1).agg(["sum", "size"]).reindex(conds))

    print("\nRobustness: raw reference (no correction, no exclusion)")
    if name == "plism":   # Holm family: all 45 per-stain tests, all tiles
        tr = test_table(res_all, cfg["unit"], groups, value="tre_raw")
    else:                 # Holm family: 8 tests (SIFT vs each learned pipeline x 4 scanners)
        tr = test_table(res[res.condition != cfg["control"]], cfg["unit"], groups, pairs=PAIRS[:2], value="tre_raw")
    for a, b in PAIRS[:2]:
        x = tr[(tr.A == a) & (tr.B == b)]
        xs = x[x.condition != cfg["control"]]
        win = lambda d: int((d.sig_holm & (d.median_diff < 0)).sum())  # noqa: E731
        print(f"  {a} significantly better than {b}: {win(x)} of {len(x)} (all conditions), "
              f"{win(xs)} of {len(xs)} (device-shift only)")

    print("\nRobustness: plausibility bound (SIFT lead over SP+SuperGlue, % of median)")
    for label, b, rmax in [("no rule", 99, 999), ("2% (used)", 0.02, 1.0), ("1%", 0.01, 1.0)]:
        r_, _, _ = retained_results(cfg, b, rmax)
        md = r_.groupby(["condition", "method"]).tre_corr.median().unstack()
        lead = ((md.SP_SuperGlue_subpix - md.SIFT_1024) / md.SP_SuperGlue_subpix * 100).reindex(conds[1:]).round(1)
        print(f"  {label:10s}", lead.to_dict())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), required=True)
    main(ap.parse_args().dataset)
