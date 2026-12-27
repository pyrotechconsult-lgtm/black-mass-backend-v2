"""Out-of-distribution guard and trust factor."""
from __future__ import annotations
import numpy as np


def trust(x, card):
    """Mahalanobis distance against the training cloud; g=1 inside, 0 outside, linear between."""
    mu = np.array(card["mean"]); Ci = np.array(card["cov_inv"])
    if not np.isfinite(x).all():
        return 0.0, float("inf"), "MISSING_FEATURE"
    d = float(np.sqrt(max((x - mu) @ Ci @ (x - mu), 0))); a, b = card["ood"]["d95"], card["ood"]["d_max"]
    if d >= b:
        return 0.0, d, "OOD"
    return float(np.clip((b - d) / (b - a), 0, 1)), d, "IN_DOMAIN" if d <= a else "EDGE"
