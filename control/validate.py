"""Independent proposal validator: separate limit arithmetic and a half-step re-simulation."""
from __future__ import annotations
import numpy as np
from . import predict


def check(c, s0, prev, sol, t_h, theta=None, q_ml=0.0, block_s=600.0):
    """Returns (ok, findings).  Rejects on range, ramp, non-finite or re-simulated violations."""
    f = []; lim = sol["limits"]; mv = sol.get("sequence")
    if not mv:
        return False, ["NO_SEQUENCE"]
    for k, r in (("power", "power_ramp"), ("o2", "o2_ramp"), ("flux", "flux_ramp"), ("feed", "feed_ramp")):
        x = np.array([prev[k]] + list(mv[k]), float)
        if not np.isfinite(x).all():
            f.append(f"{k}: non-finite")
        lo, hi = lim[k]
        if (x[1:] < lo - 1e-6).any() or (x[1:] > hi + 1e-6).any():
            f.append(f"{k}: outside range")
        if (np.abs(np.diff(x)) > lim[r] + 1e-6).any():
            f.append(f"{k}: ramp exceeded")
    if f:
        return False, f
    N = len(mv["power"]); m = {k: np.array([mv[k]], float) for k in ("power", "o2", "flux", "feed")}; m["carbon"] = np.full((1, N), prev["carbon"])
    r = predict.rollout(predict.make_engine(c, 1, theta, q_ml), s0, c, m, block_s, 30.0, t_h)
    if r["Tmax"].max() > lim["T_max"]:
        f.append("re-simulation: bath above T_max")
    if r["sh_min"].min() < lim["slag_superheat_min"]:
        f.append("re-simulation: slag superheat")
    if (r["Tm"] - r["liq_m"]).min() < lim["alloy_superheat_min"]:
        f.append("re-simulation: alloy superheat")
    if r["roof"].max() > lim["roof_max"]:
        f.append("re-simulation: roof temperature")
    return not f, f
