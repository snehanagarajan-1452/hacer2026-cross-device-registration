"""Reference correction: estimate the residual device offset N_d independently of the
evaluated pipelines (intensity-based ECC, affine model, blurred grayscale), then apply a
physical plausibility rule that uses only the ECC transform."""
import cv2
import numpy as np

# PLISM: one level at full resolution. Canine: coarse-to-fine 1/4, 1/2, full.
PLISM_LEVELS, PLISM_ITERS = (1,), (200,)
CANINE_LEVELS, CANINE_ITERS = (4, 2, 1), (200, 100, 50)


def ecc_offset(fixed_rgb, moving_rgb, levels=PLISM_LEVELS, iters=PLISM_ITERS, eps=1e-6):
    """Affine N_d mapping moving -> fixed. Returns (N (2x3) or None, ECC correlation)."""
    f0 = cv2.GaussianBlur(cv2.cvtColor(fixed_rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0).astype(np.float32)
    m0 = cv2.GaussianBlur(cv2.cvtColor(moving_rgb, cv2.COLOR_RGB2GRAY), (5, 5), 0).astype(np.float32)
    W = np.eye(2, 3, dtype=np.float32)
    cc = np.nan
    for s, it in zip(levels, iters):
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, it, eps)
        f = cv2.resize(f0, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA) if s > 1 else f0
        m = cv2.resize(m0, None, fx=1 / s, fy=1 / s, interpolation=cv2.INTER_AREA) if s > 1 else m0
        Ws = W.copy()
        Ws[:, 2] /= s
        try:
            cc, Ws = cv2.findTransformECC(f, m, Ws, cv2.MOTION_AFFINE, crit, None, 5)
        except cv2.error:
            return None, np.nan
        W = Ws.copy()
        W[:, 2] *= s
    return cv2.invertAffineTransform(W), float(cc)


def similarity_params(N):
    """Singular values and rotation (deg) of the linear part of a 2x3 affine."""
    A = np.asarray(N)[:, :2]
    s = np.linalg.svd(A, compute_uv=False)
    rot = np.degrees(np.arctan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1]))
    return float(s[0]), float(s[1]), float(rot)


def is_plausible(N, scale_bound=0.02, max_rot_deg=1.0):
    """All devices image the same glass slide, so N_d must be close to the identity:
    both singular values within `scale_bound` of 1 and rotation within `max_rot_deg`."""
    if N is None:
        return False
    s_max, s_min, rot = similarity_params(N)
    return s_max <= 1 + scale_bound and s_min >= 1 - scale_bound and abs(rot) <= max_rot_deg


def add_plausibility_columns(df, scale_bound=0.02, max_rot_deg=1.0):
    """Vectorised rule on a table with columns ecc_ok, N00..N12 (as saved by the scripts)."""
    df = df.copy()
    ok = df["ecc_ok"].values.astype(bool)
    sv = np.full((len(df), 2), np.nan)
    sv[ok] = np.linalg.svd(df.loc[ok, ["N00", "N01", "N10", "N11"]].values.reshape(-1, 2, 2), compute_uv=False)
    df["s_max"], df["s_min"] = sv[:, 0], sv[:, 1]
    df["rot_deg"] = np.degrees(np.arctan2(df.N10 - df.N01, df.N00 + df.N11))
    df["plausible"] = (ok & (df.s_max <= 1 + scale_bound).values & (df.s_min >= 1 - scale_bound).values
                       & (df.rot_deg.abs() <= max_rot_deg).values)
    return df
