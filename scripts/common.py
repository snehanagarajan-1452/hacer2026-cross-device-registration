"""Dataset configuration shared by the scripts."""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from xdevreg.reference import CANINE_ITERS, CANINE_LEVELS, PLISM_ITERS, PLISM_LEVELS  # noqa: E402

DATASETS = {
    "plism": {
        "plan": "results/plism/pairing_plan.csv",
        "unit": ["stain", "filename"],           # one tile location
        "group": ["stain"],                      # tests are run per stain and condition
        "conditions": ["control_AT2", "test_GT450", "test_iphone13"],
        "control": "control_AT2",
        "ecc": (PLISM_LEVELS, PLISM_ITERS),
        "offset": "results/plism/device_offset.csv",
        "results": "results/plism/tre_results.csv",
    },
    "canine": {
        "plan": "results/canine/pairing_plan.csv",
        "unit": ["sample_id", "tile_id"],
        "group": [],
        "conditions": ["control_cs2", "test_gt450", "test_nz20", "test_nz210", "test_p1000"],
        "control": "control_cs2",
        "ecc": (CANINE_LEVELS, CANINE_ITERS),
        "offset": "results/canine/device_offset.csv",
        "results": "results/canine/tre_results.csv",
    },
}


def path(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def read_plan(name, data_root=None):
    cfg = DATASETS[name]
    plan = pd.read_csv(path(cfg["plan"]), dtype={"sample_id": str, "tile_id": str})
    for c in ("fixed_path", "moving_path"):
        plan[c] = plan[c].str.replace("\\", "/", regex=False)
        if data_root:
            plan[c] = plan[c].map(lambda p: os.path.join(data_root, p))
    return plan


def read_csv(p):
    return pd.read_csv(path(p), dtype={"sample_id": str, "tile_id": str})
