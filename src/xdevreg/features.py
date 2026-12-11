"""The three evaluated pipelines. Each estimates a 4-parameter similarity transform
(moving -> fixed) with RANSAC (OpenCV estimateAffinePartial2D, reprojection threshold 3 px,
default 2,000 iterations / confidence 0.99). Fewer than four correspondences = failure.

  SIFT+RANSAC          OpenCV SIFT (1,024 kp), brute-force NN, Lowe ratio 0.75
  SuperPoint+RANSAC    pretrained SuperPoint (NMS 4, threshold 0.005, <=1,024 kp),
                       sub-pixel refined, same NN + ratio matching
  SuperPoint+SuperGlue the same refined keypoints matched by pretrained SuperGlue
                       (20 Sinkhorn iterations, match threshold 0.2)

Consecutive pipelines differ in exactly one component.
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

MAX_KP = 1024
RATIO = 0.75
RANSAC_THRESH = 3.0
METHODS = ("SIFT_1024", "SP_RANSAC_subpix", "SP_SuperGlue_subpix")
LABELS = {"SIFT_1024": "SIFT+RANSAC", "SP_RANSAC_subpix": "SuperPoint+RANSAC",
          "SP_SuperGlue_subpix": "SuperPoint+SuperGlue"}


def load_rgb(path):
    return np.array(Image.open(path).convert("RGB"))


def ransac_similarity(src, dst):
    if len(src) < 4:
        return None
    M, _ = cv2.estimateAffinePartial2D(np.float32(src).reshape(-1, 1, 2), np.float32(dst).reshape(-1, 1, 2),
                                       method=cv2.RANSAC, ransacReprojThreshold=RANSAC_THRESH)
    return M


def ratio_matches(knn):
    return [p[0] for p in knn if len(p) == 2 and p[0].distance < RATIO * p[1].distance]


def sift_register(fixed_rgb, moving_rgb, nfeatures=MAX_KP):
    """Returns (M or None, number of putative matches)."""
    sift = cv2.SIFT_create(nfeatures=nfeatures)
    k1, d1 = sift.detectAndCompute(cv2.cvtColor(fixed_rgb, cv2.COLOR_RGB2GRAY), None)
    k2, d2 = sift.detectAndCompute(cv2.cvtColor(moving_rgb, cv2.COLOR_RGB2GRAY), None)
    if d1 is None or d2 is None or len(k1) < 4 or len(k2) < 4:
        return None, 0
    good = ratio_matches(cv2.BFMatcher().knnMatch(d2, d1, k=2))
    return ransac_similarity([k2[m.queryIdx].pt for m in good], [k1[m.trainIdx].pt for m in good]), len(good)


class SuperPointSuperGlue:
    """Wraps the public SuperGluePretrainedNetwork implementation (Magic Leap).

    The public SuperPoint returns integer-pixel keypoints. Each keypoint is refined by the
    soft-argmax centroid of the detection heatmap in a 5x5 window and its descriptor is
    re-sampled at the refined location. With refine=False the keypoints are bit-identical
    to the repository output (checked by `check_integer_keypoints`).
    """

    def __init__(self, repo_dir="SuperGluePretrainedNetwork", weights="indoor", device="cpu", max_kp=MAX_KP):
        import torch  # noqa: F401  (imported lazily so SIFT-only use needs no torch)
        sys.path.insert(0, os.path.abspath(repo_dir))
        from models.matching import Matching
        from models.superpoint import remove_borders, sample_descriptors, simple_nms, top_k_keypoints
        from models.utils import frame2tensor
        self._simple_nms, self._remove_borders = simple_nms, remove_borders
        self._top_k, self._sample_desc, self._frame2tensor = top_k_keypoints, sample_descriptors, frame2tensor
        self.device, self.max_kp = device, max_kp
        self.matching = Matching({
            "superpoint": {"nms_radius": 4, "keypoint_threshold": 0.005, "max_keypoints": max_kp},
            "superglue": {"weights": weights, "sinkhorn_iterations": 20, "match_threshold": 0.2},
        }).eval().to(device)

    # --- dense SuperPoint forward pass (heatmap + descriptor map) -------------------------
    def _dense(self, t):
        import torch.nn.functional as F
        sp = self.matching.superpoint
        x = sp.relu(sp.conv1a(t)); x = sp.relu(sp.conv1b(x)); x = sp.pool(x)
        x = sp.relu(sp.conv2a(x)); x = sp.relu(sp.conv2b(x)); x = sp.pool(x)
        x = sp.relu(sp.conv3a(x)); x = sp.relu(sp.conv3b(x)); x = sp.pool(x)
        x = sp.relu(sp.conv4a(x)); x = sp.relu(sp.conv4b(x))
        s = F.softmax(sp.convPb(sp.relu(sp.convPa(x))), 1)[:, :-1]
        b, _, h, w = s.shape
        s = s.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8).permute(0, 1, 3, 2, 4).reshape(b, h * 8, w * 8)
        d = F.normalize(sp.convDb(sp.relu(sp.convDa(x))), p=2, dim=1)
        return s[0], d

    @staticmethod
    def _softargmax_refine(heat, kp, r=2):
        import torch
        import torch.nn.functional as F
        hp = F.pad(heat[None, None], (r, r, r, r))[0, 0]
        off = torch.arange(-r, r + 1, dtype=heat.dtype)
        oy, ox = torch.meshgrid(off, off, indexing="ij")
        xi = kp[:, 0].long()[:, None, None] + ox.long() + r
        yi = kp[:, 1].long()[:, None, None] + oy.long() + r
        w = hp[yi, xi]
        w = w / w.sum((1, 2), keepdim=True).clamp_min(1e-12)
        return kp + torch.stack([(w * ox).sum((1, 2)), (w * oy).sum((1, 2))], 1)

    def extract(self, gray, refine=True):
        import torch
        cfg = self.matching.superpoint.config
        t = self._frame2tensor(gray, self.device)
        with torch.no_grad():
            heat, desc = self._dense(t)
            s = self._simple_nms(heat[None], cfg["nms_radius"])[0]
            kp = torch.nonzero(s > cfg["keypoint_threshold"])
            sc = s[tuple(kp.t())]
            kp, sc = self._remove_borders(kp, sc, cfg["remove_borders"], heat.shape[0], heat.shape[1])
            if self.max_kp > 0:
                kp, sc = self._top_k(kp, sc, self.max_kp)
            kp = torch.flip(kp, [1]).float()
            if refine:
                kp = self._softargmax_refine(heat, kp)
            d = self._sample_desc(kp[None], desc, 8)[0]
        return t, kp, sc, d

    def check_integer_keypoints(self, gray):
        """True if refine=False reproduces the repository's own SuperPoint keypoints."""
        import torch
        _, kp, _, _ = self.extract(gray, refine=False)
        ref = self.matching.superpoint({"image": self._frame2tensor(gray, self.device)})["keypoints"][0]
        return bool(torch.allclose(kp.sort(0)[0], ref.sort(0)[0]))

    def register_both(self, fixed_rgb, moving_rgb, refine=True):
        """Returns {"SP_RANSAC_subpix": (M, n), "SP_SuperGlue_subpix": (M, n)} from one extraction."""
        import torch
        t0, kp0, sc0, d0 = self.extract(cv2.cvtColor(fixed_rgb, cv2.COLOR_RGB2GRAY), refine)
        t1, kp1, sc1, d1 = self.extract(cv2.cvtColor(moving_rgb, cv2.COLOR_RGB2GRAY), refine)
        if len(kp0) < 4 or len(kp1) < 4:
            return {"SP_RANSAC_subpix": (None, 0), "SP_SuperGlue_subpix": (None, 0)}
        knn = cv2.BFMatcher().knnMatch(d1.T.numpy().astype(np.float32), d0.T.numpy().astype(np.float32), k=2)
        good = ratio_matches(knn)
        out = {"SP_RANSAC_subpix": (ransac_similarity(kp1.numpy()[[m.queryIdx for m in good]],
                                                      kp0.numpy()[[m.trainIdx for m in good]]), len(good))}
        with torch.no_grad():
            pred = self.matching({"image0": t0, "image1": t1,
                                  "keypoints0": kp0[None], "scores0": sc0[None], "descriptors0": d0[None],
                                  "keypoints1": kp1[None], "scores1": sc1[None], "descriptors1": d1[None]})
        m0 = pred["matches0"][0].numpy()
        v = m0 > -1
        out["SP_SuperGlue_subpix"] = (ransac_similarity(kp1.numpy()[m0[v]], kp0.numpy()[v]), int(v.sum()))
        return out


def register_all(fixed_rgb, moving_rgb, sp=None, rng_seed=None):
    """Run all three pipelines on one pair. `sp` is a SuperPointSuperGlue instance (or None for SIFT only).

    OpenCV's RANSAC draws from a process-global RNG. Pass `rng_seed` (e.g. the tile's warp seed)
    to make every pipeline's result independent of the order in which tasks are run.
    """
    if rng_seed is not None:
        cv2.setRNGSeed(int(rng_seed))
    res = {"SIFT_1024": sift_register(fixed_rgb, moving_rgb)}
    if sp is not None:
        if rng_seed is not None:
            cv2.setRNGSeed(int(rng_seed))
        res.update(sp.register_both(fixed_rgb, moving_rgb, refine=True))
    return res
