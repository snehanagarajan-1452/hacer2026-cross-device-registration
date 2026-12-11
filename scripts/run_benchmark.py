"""Step 3: deform every moving tile with its seeded warp, register with all three pipelines,
and score TRE under the raw and the reference-corrected ground truth. Resume-safe.
(~2.3 s per task on a 4-core CPU; PLISM ~3 h, canine ~6-7 h.)

    git clone https://github.com/magicleap/SuperGluePretrainedNetwork
    python scripts/run_benchmark.py --dataset plism --data-root data
"""
import argparse
import os
import time

import cv2
import numpy as np
import pandas as pd

from common import DATASETS, path, read_csv, read_plan
from xdevreg.deform import SyntheticDeformer
from xdevreg.features import SuperPointSuperGlue, load_rgb, register_all
from xdevreg.metrics import tre_pair


def main(name, data_root, out, sg_repo, limit):
    cfg = DATASETS[name]
    plan = read_plan(name, data_root)
    off = read_csv(cfg["offset"])
    key = cfg["unit"] + ["condition"]
    Nlut = {tuple(r[k] for k in key): np.array([[r.N00, r.N01, r.N02], [r.N10, r.N11, r.N12]])
            for _, r in off[off.ecc_ok.astype(bool)].iterrows()}
    sp = SuperPointSuperGlue(sg_repo)
    g = cv2.cvtColor(load_rgb(plan.iloc[0].fixed_path), cv2.COLOR_RGB2GRAY)
    print("Integer SuperPoint keypoints identical to repository:", sp.check_integer_keypoints(g))

    rows = pd.read_csv(out, dtype={"sample_id": str, "tile_id": str}).to_dict("records") if os.path.exists(out) else []
    done = {tuple(r[k] for k in key) for r in rows}
    todo = plan[[tuple(v) not in done for v in plan[key].values]]
    if limit:
        todo = todo.head(limit)
    print(f"{len(done)} tasks done, {len(todo)} to run"); t0 = time.time()
    for i, r in enumerate(todo.itertuples(index=False), 1):
        k = tuple(getattr(r, c) for c in key)
        if r.condition != cfg["control"] and k not in Nlut:
            continue                                   # ECC did not converge -> excluded
        N = None if r.condition == cfg["control"] else Nlut[k]
        fixed, mov = load_rgb(r.fixed_path), load_rgb(r.moving_path)
        dfm = SyntheticDeformer(mov.shape, seed=int(r.deform_seed))
        defm = dfm.apply(mov)
        for meth, (M, n) in register_all(fixed, defm, sp, rng_seed=r.deform_seed).items():
            raw, corr = tre_pair(M, dfm, defm.shape, N) if M is not None else (np.nan, np.nan)
            rows.append({**dict(zip(key, k)), "method": meth, "n_matches": n, "success": M is not None,
                         "tre_raw": raw, "tre_corr": corr,
                         **({f"M{a}{b}": M[a, b] for a in range(2) for b in range(3)} if M is not None else {})})
        if i % 100 == 0:
            pd.DataFrame(rows).to_csv(out, index=False)
            el = time.time() - t0; print(f"  {i}/{len(todo)} - ETA {el / i * (len(todo) - i) / 60:.1f} min")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Rows:", len(rows), "->", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default=None, help="default: results/<dataset>/tre_results_rerun.csv")
    ap.add_argument("--superglue-repo", default="SuperGluePretrainedNetwork")
    ap.add_argument("--limit", type=int, default=0, help="run only the first N tasks (smoke test)")
    a = ap.parse_args()
    main(a.dataset, a.data_root, a.out or path(f"results/{a.dataset}/tre_results_rerun.csv"), a.superglue_repo, a.limit)
