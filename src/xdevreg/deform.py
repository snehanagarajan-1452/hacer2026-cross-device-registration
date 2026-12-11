"""Seeded synthetic deformation with exact ground truth.

A random similarity transform (rotation +-10 deg, translation +-15 px, scale 0.95-1.05)
is composed with a smooth elastic field (Gaussian noise x alpha=15, smoothed with sigma=8).
The deformation is stored as a backward map phi: for every pixel of the deformed image,
phi gives its location in the undeformed image, so the true correspondence is exact.
"""
import zlib

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

DEFAULT_AFFINE_RANGE = {"rotation": (-10, 10), "translation": (-15, 15), "scale": (0.95, 1.05)}


def tile_seed(*keys, base_seed=42):
    """Deterministic per-tile seed (stable across Python sessions, unlike hash())."""
    key = "_".join(str(k) for k in (base_seed, *keys))
    return zlib.crc32(key.encode()) % (2 ** 31)


class SyntheticDeformer:
    def __init__(self, image_shape, affine_range=None, elastic_alpha=15, elastic_sigma=8, seed=None):
        self.h, self.w = image_shape[:2]
        self.rng = np.random.RandomState(seed)
        self.affine_range = affine_range or DEFAULT_AFFINE_RANGE
        self.elastic_alpha = elastic_alpha
        self.elastic_sigma = elastic_sigma
        self.map_x = self.map_y = None
        self.affine_params = None

    def generate(self):
        r = self.affine_range
        angle = self.rng.uniform(*r["rotation"])
        tx = self.rng.uniform(*r["translation"])
        ty = self.rng.uniform(*r["translation"])
        scale = self.rng.uniform(*r["scale"])
        M = cv2.getRotationMatrix2D((self.w / 2, self.h / 2), angle, scale)
        M[0, 2] += tx
        M[1, 2] += ty
        Mi = cv2.invertAffineTransform(M)
        x, y = np.meshgrid(np.arange(self.w), np.arange(self.h))
        ax = (Mi[0, 0] * x + Mi[0, 1] * y + Mi[0, 2]).astype(np.float32)
        ay = (Mi[1, 0] * x + Mi[1, 1] * y + Mi[1, 2]).astype(np.float32)
        ex = gaussian_filter(self.rng.randn(self.h, self.w) * self.elastic_alpha, self.elastic_sigma).astype(np.float32)
        ey = gaussian_filter(self.rng.randn(self.h, self.w) * self.elastic_alpha, self.elastic_sigma).astype(np.float32)
        self.affine_params = {"angle": angle, "tx": tx, "ty": ty, "scale": scale}
        self.map_x, self.map_y = ax + ex, ay + ey
        return self.map_x, self.map_y

    def apply(self, image):
        """Warp `image`; returns the deformed image. The backward map is kept on the object."""
        mx, my = self.generate()
        return cv2.remap(image, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def true_correspondence(self, pts):
        """phi(x): location in the undeformed image of each point x of the deformed image."""
        pts = np.asarray(pts)
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, self.w - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, self.h - 1)
        return np.stack([self.map_x[yi, xi], self.map_y[yi, xi]], 1)
