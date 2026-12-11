import os
import subprocess
import sys

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from xdevreg import SyntheticDeformer, ecc_offset, is_plausible, tile_seed, tre_pair  # noqa: E402
from xdevreg.features import load_rgb, sift_register  # noqa: E402
from xdevreg.stats import holm  # noqa: E402

SAMPLE = os.path.join(ROOT, "data", "sample", "PLISM_sm", "LM")
TILE = "64854_57626_67602_61098.png"


def test_tile_seed_is_stable():
    assert tile_seed("GIV", "a.png") == tile_seed("GIV", "a.png")
    assert tile_seed("GIV", "a.png") != tile_seed("GMH", "a.png")


def test_deformer_is_deterministic():
    a = SyntheticDeformer((512, 512), seed=7); a.generate()
    b = SyntheticDeformer((512, 512), seed=7); b.generate()
    assert np.array_equal(a.map_x, b.map_x) and np.array_equal(a.map_y, b.map_y)


def test_tre_floor_matches_elastic_component():
    """With the exact affine part as the estimate, TRE equals the elastic residual (~0.70 px)."""
    floors = []
    for s in range(20):
        d = SyntheticDeformer((512, 512), seed=s); d.generate()
        p = d.affine_params
        M = cv2.getRotationMatrix2D((256, 256), p["angle"], p["scale"]); M[0, 2] += p["tx"]; M[1, 2] += p["ty"]
        floors.append(tre_pair(cv2.invertAffineTransform(M), d, (512, 512))[0])
    assert 0.55 < np.median(floors) < 0.85


def test_corrected_reference_composes_offset():
    d = SyntheticDeformer((512, 512), seed=1); d.generate()
    N = np.array([[1, 0, 3.0], [0, 1, -2.0]])
    g = np.stack(np.meshgrid(np.arange(0, 512, 32), np.arange(0, 512, 32)), -1).reshape(-1, 2)
    gt = d.true_correspondence(g)
    # an estimate equal to the raw ground truth has zero raw TRE and ~|t| corrected TRE
    from xdevreg.metrics import apply_affine
    A, *_ = np.linalg.lstsq(np.hstack([g, np.ones((len(g), 1))]), gt, rcond=None)
    raw, corr = tre_pair(A.T, d, (512, 512), N)
    assert corr > raw and abs(corr - np.hypot(3, 2)) < 1.0


def test_plausibility_rule():
    assert is_plausible(np.array([[1.01, 0, 2], [0, 0.99, 1]]))
    assert not is_plausible(np.array([[1.05, 0, 0], [0, 1.0, 0]]))
    th = np.radians(2); assert not is_plausible(np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0]]))
    assert not is_plausible(None)


def test_holm_matches_definition():
    p = np.array([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(holm(p), [0.04, 0.09, 0.09, 0.5])


@pytest.mark.skipif(not os.path.exists(os.path.join(SAMPLE, "AT2", TILE)), reason="sample tiles missing")
def test_ecc_recovers_known_shift():
    f = load_rgb(os.path.join(SAMPLE, "AT2", TILE))
    K = np.float32([[1, 0, 2.5], [0, 1, -1.5]])
    m = cv2.warpAffine(f, K, (512, 512), borderMode=cv2.BORDER_REFLECT)
    N, _ = ecc_offset(f, m)
    assert np.abs(N[:, 2] - [-2.5, 1.5]).max() < 0.05


@pytest.mark.skipif(not os.path.exists(os.path.join(SAMPLE, "AT2", TILE)), reason="sample tiles missing")
def test_sift_registers_deformed_tile():
    f = load_rgb(os.path.join(SAMPLE, "AT2", TILE))
    d = SyntheticDeformer(f.shape, seed=3); m = d.apply(f)
    M, n = sift_register(f, m)
    assert M is not None and tre_pair(M, d, f.shape)[0] < 1.2


def test_analysis_reproduces_table1():
    """Paper Table 1, corrected medians (px) and failures, recomputed from results/ CSVs."""
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    from analyze import retained_results
    from common import DATASETS
    from xdevreg.stats import summary
    exp = {"plism": {("test_GT450", "SIFT_1024"): 1.00, ("test_GT450", "SP_SuperGlue_subpix"): 1.19,
                     ("test_iphone13", "SIFT_1024"): 1.37, ("test_iphone13", "SP_RANSAC_subpix"): 1.91,
                     ("test_iphone13", "SP_SuperGlue_subpix"): 1.83},
           "canine": {("test_gt450", "SIFT_1024"): 0.749, ("test_nz20", "SP_SuperGlue_subpix"): 0.853,
                      ("test_p1000", "SIFT_1024"): 0.769, ("test_nz210", "SP_RANSAC_subpix"): 0.744}}
    for name, vals in exp.items():
        cfg = DATASETS[name]
        res, _, _ = retained_results(cfg)
        sm = summary(res, cfg["conditions"])
        for k, v in vals.items():
            assert round(sm.loc[k, "median_corr"], 3 if name == "canine" else 2) == v, (name, k)
    sm = summary(retained_results(DATASETS["plism"])[0], DATASETS["plism"]["conditions"])
    assert list(sm.loc["test_iphone13", "fail"]) == [0, 19, 1]
