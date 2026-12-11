"""Step 2: estimate the residual device offset N_d of every undeformed cross-device pair by ECC
(independent of the evaluated pipelines). SIFT on the same pair is stored only for the
ECC-vs-SIFT agreement check. Resume-safe.

    python scripts/device_offset.py --dataset plism --data-root data
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from common import DATASETS, path, read_plan
from xdevreg.features import load_rgb, sift_register
from xdevreg.metrics import identity_tre
from xdevreg.reference import add_plausibility_columns, ecc_offset


def main(name, data_root, out):
    cfg = DATASETS[name]
    levels, iters = cfg["ecc"]
    plan = read_plan(name, data_root)
    test = plan[plan.condition != cfg["control"]]
    key = cfg["unit"] + ["condition"]
    rows = pd.read_csv(out, dtype={"sample_id": str, "tile_id": str}).to_dict("records") if os.path.exists(out) else []
    done = {tuple(r[k] for k in key) for r in rows}
    todo = test[[tuple(v) not in done for v in test[key].values]]
    print(f"{len(done)} done, {len(todo)} to run"); t0 = time.time()
    for i, r in enumerate(todo.itertuples(index=False), 1):
        fixed, mov = load_rgb(r.fixed_path), load_rgb(r.moving_path)
        N, cc = ecc_offset(fixed, mov, levels, iters)
        Ms, _ = sift_register(fixed, mov, nfeatures=0)
        row = {k: getattr(r, k) for k in key}
        row.update({"ecc_ok": N is not None, "ecc_cc": cc,
                    "ecc_px": identity_tre(N, fixed.shape) if N is not None else np.nan,
                    "sift_px": identity_tre(Ms, fixed.shape) if Ms is not None else np.nan,
                    "sift_tx": Ms[0, 2] if Ms is not None else np.nan, "sift_ty": Ms[1, 2] if Ms is not None else np.nan})
        if N is not None:
            row.update({f"N{a}{b}": N[a, b] for a in range(2) for b in range(3)})
        rows.append(row)
        if i % 200 == 0:
            pd.DataFrame(rows).to_csv(out, index=False)
            el = time.time() - t0; print(f"  {i}/{len(todo)} - ETA {el / i * (len(todo) - i) / 60:.1f} min")
    df = add_plausibility_columns(pd.DataFrame(rows))
    df.to_csv(out, index=False)
    print(df.groupby("condition").agg(n=("ecc_ok", "size"), ecc_failed=("ecc_ok", lambda s: int((~s).sum())),
                                      plausible=("plausible", "sum"), ecc_px=("ecc_px", "median")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DATASETS), required=True)
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--out", default=None, help="default: overwrite the CSV in results/<dataset>/")
    a = ap.parse_args()
    main(a.dataset, a.data_root, a.out or path(DATASETS[a.dataset]["offset"]))
