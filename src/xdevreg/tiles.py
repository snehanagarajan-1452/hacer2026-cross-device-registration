"""Tile-level helpers: texture filter used for both datasets."""
import cv2
import numpy as np


def texture_fraction(img_rgb, patch=32, thr=8):
    """Fraction of 32x32 patches whose grayscale std exceeds `thr` (background filter: keep >= 0.05)."""
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(float)
    h, w = g.shape
    tex = tot = 0
    for y in range(0, h - patch, patch):
        for x in range(0, w - patch, patch):
            tex += g[y:y + patch, x:x + patch].std() > thr
            tot += 1
    return tex / tot if tot else 0.0
