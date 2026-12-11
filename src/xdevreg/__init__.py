"""xdevreg: reference-corrected benchmark of classical vs learned local features
for cross-device histopathology registration (HACER 2026, paper 190)."""
from .deform import SyntheticDeformer, tile_seed
from .metrics import apply_affine, grid_points, identity_tre, tre_pair
from .reference import ecc_offset, is_plausible, add_plausibility_columns
from .features import load_rgb, sift_register, register_all, METHODS, LABELS

__all__ = ["SyntheticDeformer", "tile_seed", "apply_affine", "grid_points", "identity_tre", "tre_pair",
           "ecc_offset", "is_plausible", "add_plausibility_columns", "load_rgb", "sift_register",
           "register_all", "METHODS", "LABELS"]
__version__ = "1.0.0"
