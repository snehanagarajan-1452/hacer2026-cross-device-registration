"""Target registration error (TRE) under the raw and the reference-corrected ground truth.

    TRE = 1/N sum_i || N_d(phi(x_i)) - T_hat(x_i) ||_2

phi    : seeded synthetic backward map (exact)
T_hat  : transform estimated by the evaluated pipeline (moving -> fixed)
N_d    : residual device offset of the undeformed pair, estimated by ECC
         (raw reference assumes N_d = I)
x_i    : 32-px grid over the 512x512 tile (N = 256 points)
"""
import numpy as np


def apply_affine(M, pts):
    pts = np.asarray(pts, dtype=float)
    return (M @ np.hstack([pts, np.ones((len(pts), 1))]).T).T


def grid_points(shape, step=32):
    h, w = shape[:2]
    xs, ys = np.meshgrid(np.arange(0, w, step), np.arange(0, h, step))
    return np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)


def identity_tre(M, shape, step=32):
    """Mean grid displacement of M relative to the identity (used to size device offsets)."""
    g = grid_points(shape, step)
    return float(np.linalg.norm(apply_affine(M, g) - g, axis=1).mean())


def tre_pair(M, deformer, shape, N=None, step=32):
    """Return (raw TRE, corrected TRE) for estimated transform M."""
    g = grid_points(shape, step)
    gt = deformer.true_correspondence(g)
    pred = apply_affine(M, g)
    raw = float(np.linalg.norm(gt - pred, axis=1).mean())
    corr = float(np.linalg.norm(apply_affine(N, gt) - pred, axis=1).mean()) if N is not None else raw
    return raw, corr
