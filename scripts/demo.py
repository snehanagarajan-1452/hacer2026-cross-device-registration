"""Conference demo: one tile location, one device change, all three pipelines, in ~5 s on a CPU.

    python scripts/demo.py                                   # bundled LM sample, AT2 vs iPhone 13
    python scripts/demo.py --stain HR --device GT450
    python scripts/demo.py --fixed a.png --moving b.png      # any pair of same-size tiles

Writes figures/demo_<...>.png: reference, deformed target before registration, and red-cyan
overlays after each pipeline, with the reference-corrected TRE in the titles.
"""
import argparse
import os
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import ROOT, path  # noqa: E402
from xdevreg.deform import SyntheticDeformer, tile_seed  # noqa: E402
from xdevreg.features import LABELS, METHODS, SuperPointSuperGlue, load_rgb, register_all  # noqa: E402
from xdevreg.metrics import identity_tre, tre_pair  # noqa: E402
from xdevreg.reference import ecc_offset, is_plausible  # noqa: E402

SAMPLES = {"LM": "64854_57626_67602_61098.png", "HR": "78494_45868_81128_49265.png",
           "KR": "102185_75625_105011_79191.png", "GIV": "20022_3280_22977_6988.png"}


def overlay(a, b):
    ga = cv2.equalizeHist(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY))
    gb = cv2.equalizeHist(cv2.cvtColor(b, cv2.COLOR_RGB2GRAY))
    return np.dstack([ga, gb, gb])   # red = reference, cyan = target; gray where aligned


def main(a):
    if a.fixed:
        fixed_p, moving_p, tag = a.fixed, a.moving, "custom"
    else:
        base = os.path.join(ROOT, "data", "sample", "PLISM_sm", a.stain)
        fixed_p = os.path.join(base, "AT2", SAMPLES[a.stain])
        moving_p = os.path.join(base, a.device, SAMPLES[a.stain])
        tag = f"{a.stain}_{a.device}"
    fixed, mov = load_rgb(fixed_p), load_rgb(moving_p)
    seed = tile_seed(tag) if a.seed is None else a.seed

    N, cc = ecc_offset(fixed, mov)
    print(f"Residual device offset (ECC): {identity_tre(N, fixed.shape):.2f} px, correlation {cc:.3f}, "
          f"plausible: {is_plausible(N)}")

    dfm = SyntheticDeformer(mov.shape, seed=seed)
    defm = dfm.apply(mov)
    sp = SuperPointSuperGlue(a.superglue_repo) if os.path.isdir(a.superglue_repo) else None
    if sp is None:
        print("SuperGluePretrainedNetwork not found -> SIFT only")
    t0 = time.time()
    res = register_all(fixed, defm, sp, rng_seed=seed)
    print(f"Registration time (all pipelines): {time.time() - t0:.1f} s")

    h, w = fixed.shape[:2]
    fig, ax = plt.subplots(1, 2 + len(res), figsize=(4 * (2 + len(res)), 4.4))
    ax[0].imshow(fixed); ax[0].set_title("Reference")
    ax[1].imshow(overlay(fixed, defm)); ax[1].set_title("Target, deformed (before)")
    for j, m in enumerate([m for m in METHODS if m in res], 2):
        M, n = res[m]
        if M is None:
            ax[j].set_title(f"{LABELS[m]}: failed"); continue
        raw, corr = tre_pair(M, dfm, defm.shape, N)
        print(f"  {LABELS[m]:22s} TRE corrected {corr:.2f} px | raw {raw:.2f} px | {n} matches")
        ax[j].imshow(overlay(fixed, cv2.warpAffine(defm, M.astype(np.float32), (w, h), borderMode=cv2.BORDER_REFLECT)))
        ax[j].set_title(f"{LABELS[m]}\nTRE {corr:.2f} px")
    for x in ax:
        x.axis("off")
    plt.tight_layout()
    out = path(f"figures/demo_{tag}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print("Saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stain", default="LM", choices=list(SAMPLES))
    ap.add_argument("--device", default="iphone13", choices=["AT2", "GT450", "iphone13"])
    ap.add_argument("--fixed"); ap.add_argument("--moving")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--superglue-repo", default=os.path.join(ROOT, "SuperGluePretrainedNetwork"))
    main(ap.parse_args())
