"""Step 1 (PLISM): build the tile inventory, texture filter, and pairing plan.

Expected layout (PLISM-sm, Ochi et al. 2024):  <data_root>/PLISM_sm/<STAIN>/<DEVICE>/<x1_y1_x2_y2>.png

By default this only VERIFIES your copy of the data against results/plism/pairing_plan.csv,
which holds the per-tile warp seeds used in the paper. Use --new-seeds to write a fresh plan
with stable zlib.crc32 seeds instead (results will then differ from the paper by seed noise).

    python scripts/prepare_plism.py --data-root data
"""
import argparse
import os

import pandas as pd

from common import path
from xdevreg.deform import tile_seed
from xdevreg.features import load_rgb
from xdevreg.tiles import texture_fraction

STAINS = ["GIV", "GMH", "HR", "KR", "LM"]
CONDITIONS = {"control_AT2": "AT2", "test_GT450": "GT450", "test_iphone13": "iphone13"}


def main(data_root, new_seeds):
    rows = []
    for s in STAINS:
        dirs = {d: os.path.join(data_root, "PLISM_sm", s, d) for d in CONDITIONS.values()}
        common = set.intersection(*(set(os.listdir(p)) for p in dirs.values()))
        kept = [f for f in sorted(common) if texture_fraction(load_rgb(os.path.join(dirs["AT2"], f))) >= 0.05]
        print(f"[{s}] {len(common)} common tiles, {len(kept)} after texture filter")
        for f in kept:
            for cond, dev in CONDITIONS.items():
                rows.append({"stain": s, "filename": f, "condition": cond, "fixed_device": "AT2", "moving_device": dev,
                             "fixed_path": f"PLISM_sm/{s}/AT2/{f}", "moving_path": f"PLISM_sm/{s}/{dev}/{f}",
                             "deform_seed": tile_seed(s, f)})
    new = pd.DataFrame(rows)
    if new_seeds:
        new.to_csv(path("results/plism/pairing_plan.csv"), index=False)
        print("Wrote new plan:", len(new), "tasks")
        return
    ref = pd.read_csv(path("results/plism/pairing_plan.csv"))
    a = set(zip(ref.stain, ref.filename)); b = set(zip(new.stain, new.filename))
    print(f"Paper plan: {len(a)} tiles | your data: {len(b)} tiles | missing: {len(a - b)} | extra: {len(b - a)}")
    print("OK - the saved plan (with the paper's seeds) will be used." if not (a - b) else
          "Some paper tiles are missing from your copy of PLISM-sm.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--new-seeds", action="store_true")
    a = ap.parse_args()
    main(a.data_root, a.new_seeds)
