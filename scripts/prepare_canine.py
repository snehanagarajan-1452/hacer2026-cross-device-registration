"""Step 1 (Canine): slide-level alignment and matched-tile extraction.

Input: the Multi-Scanner Canine Cutaneous SCC dataset (Wilm et al., BVM 2023) as
<data_root>/canine_scc/scc_<ID>_<scanner>.tif  for scanners cs2, gt450, nz20, nz210, p1000.

Each scan is aligned to the CS2 reference by a similarity transform estimated from ORB
features on 512-px thumbnails, mapped to full resolution, and 512x512 tiles with >=15%
tissue are extracted on a non-overlapping grid. Tiles with any warp padding are dropped.
Excluded after visual review: specimens 02, 08, 29, 44, and the P1000 scan of 06.

    python scripts/prepare_canine.py --data-root data
(Requires OpenSlide; on Windows set OPENSLIDE_DLL_DIR to the openslide-bin \\bin folder.)
"""
import argparse
import os
import re

import cv2
import numpy as np
import pandas as pd
from PIL import Image

if os.environ.get("OPENSLIDE_DLL_DIR") and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(os.environ["OPENSLIDE_DLL_DIR"])
import openslide  # noqa: E402

SCANNERS = ["cs2", "gt450", "nz20", "nz210", "p1000"]
EXCLUDED_SAMPLES = ["02", "08", "29", "44"]
TILE, MIN_TISSUE = 512, 0.15


def thumb_gray(p, size=(512, 512)):
    s = openslide.OpenSlide(p); t = s.get_thumbnail(size); dims = s.dimensions; s.close()
    return cv2.cvtColor(np.array(t), cv2.COLOR_RGB2GRAY), t.size, dims


def coarse_transform(ref_gray, mov_gray):
    orb = cv2.ORB_create(2000)
    k1, d1 = orb.detectAndCompute(ref_gray, None); k2, d2 = orb.detectAndCompute(mov_gray, None)
    m = sorted(cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2), key=lambda x: x.distance)[:200]
    M, inl = cv2.estimateAffinePartial2D(np.float32([k2[x.trainIdx].pt for x in m]),
                                         np.float32([k1[x.queryIdx].pt for x in m]), method=cv2.RANSAC)
    return M, int(inl.sum()) if inl is not None else 0


def full_res(M_thumb, ref_dims, ref_ts, mov_dims, mov_ts):
    """ref_full -> ref_thumb -> mov_thumb -> mov_full."""
    H = np.linalg.inv(np.vstack([M_thumb, [0, 0, 1]]))
    S_ref = np.diag([ref_ts[0] / ref_dims[0], ref_ts[1] / ref_dims[1], 1])
    S_mov = np.diag([mov_dims[0] / mov_ts[0], mov_dims[1] / mov_ts[1], 1])
    return (S_mov @ H @ S_ref)[:2]


def read_warped(mov_path, x, y, M_full, pad=20):
    Mh = np.vstack([M_full, [0, 0, 1]])
    c = Mh @ np.array([[x, x + TILE, x, x + TILE], [y, y, y + TILE, y + TILE], [1, 1, 1, 1]], float)
    x0, y0 = int(np.floor(c[0].min())) - pad, int(np.floor(c[1].min())) - pad
    w, h = int(np.ceil(np.ptp(c[0]))) + 2 * pad, int(np.ceil(np.ptp(c[1]))) + 2 * pad
    s = openslide.OpenSlide(mov_path); crop = np.array(s.read_region((x0, y0), 0, (w, h)).convert("RGB")); s.close()
    M_local = (np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]]) @ Mh @ np.array([[1, 0, x], [0, 1, y], [0, 0, 1]]))[:2]
    return cv2.warpAffine(crop, M_local, (TILE, TILE), flags=cv2.WARP_INVERSE_MAP + cv2.INTER_LINEAR)


def main(data_root):
    src, out = os.path.join(data_root, "canine_scc"), os.path.join(data_root, "canine_registered_tiles")
    pat = re.compile(r"scc_(\d+)_(\w+)\.tif")
    inv = {}
    for f in os.listdir(src):
        m = pat.match(f)
        if m:
            inv.setdefault(m.group(1).zfill(2), {})[m.group(2)] = os.path.join(src, f)
    rows, dropped = [], 0
    for sid in sorted(inv):
        if sid in EXCLUDED_SAMPLES:
            continue
        ref_g, ref_ts, ref_dims = thumb_gray(inv[sid]["cs2"])
        T = {}
        for sc in SCANNERS[1:]:
            g, ts, dims = thumb_gray(inv[sid][sc])
            M, n = coarse_transform(ref_g, g)
            T[sc] = full_res(M, ref_dims, ref_ts, dims, ts)
            print(f"  {sid}/{sc}: {n} ORB inliers")
        mask = ref_g < 200
        sx, sy = ref_dims[0] / ref_ts[0], ref_dims[1] / ref_ts[1]
        n_saved = 0
        for y in range(0, ref_dims[1] - TILE, TILE):
            for x in range(0, ref_dims[0] - TILE, TILE):
                patch = mask[int(y / sy):int((y + TILE) / sy) + 1, int(x / sx):int((x + TILE) / sx) + 1]
                if patch.size == 0 or patch.mean() < MIN_TISSUE:
                    continue
                s = openslide.OpenSlide(inv[sid]["cs2"])
                tiles = {"cs2": np.array(s.read_region((x, y), 0, (TILE, TILE)).convert("RGB"))}; s.close()
                for sc in SCANNERS[1:]:
                    tiles[sc] = read_warped(inv[sid][sc], x, y, T[sc])
                if any(np.all(t < 5, axis=-1).mean() > 0.01 for t in tiles.values()):
                    dropped += 1
                    continue
                tid = f"{x}_{y}"
                for sc, t in tiles.items():
                    os.makedirs(os.path.join(out, sid, sc), exist_ok=True)
                    Image.fromarray(t).save(os.path.join(out, sid, sc, f"{tid}.png"))
                rows.append({"sample_id": sid, "tile_id": tid, "x": x, "y": y,
                             **{f"path_{sc}": f"canine_registered_tiles/{sid}/{sc}/{tid}.png" for sc in SCANNERS}})
                n_saved += 1
        print(f"Sample {sid}: {n_saved} tiles")
    pd.DataFrame(rows).to_csv(os.path.join(out, "tile_inventory.csv"), index=False)
    print(f"Total tiles: {len(rows)} (paper: 2,036) | dropped for padding: {dropped}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    main(ap.parse_args().data_root)
