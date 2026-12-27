"""Bounded hybrid correction.  Loads only the packaged artifact whose SHA-256 matches its card."""
from __future__ import annotations
import datetime as dt
import hashlib
import json
from pathlib import Path
import numpy as np
from .guard import trust

ROOT = Path(__file__).resolve().parent.parent / "model_cards"
_C = {}


def card():
    if "c" not in _C:
        raw = (ROOT / "heat_residual_v1.json").read_text()
        c = json.loads(raw); body = {k: v for k, v in c.items() if k != "sha256"}
        if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != c["sha256"]:
            raise RuntimeError("model artifact hash mismatch: refusing to load")
        _C["c"] = c
    return _C["c"]


def correction(x, chem, power_kw, enabled=True, today=None):
    """Returns (q_ml kW, info).  Physics-only when disabled, expired, unsupported or OOD."""
    if not enabled:
        return 0.0, dict(g=0.0, reason="DISABLED")
    try:
        c = card()
    except FileNotFoundError:
        return 0.0, dict(g=0.0, reason="NO_ARTIFACT")
    if (today or dt.date.today().isoformat()) > c["expires"]:
        return 0.0, dict(g=0.0, reason="EXPIRED")
    if chem not in c["families"]:
        return 0.0, dict(g=0.0, reason="UNSUPPORTED_FAMILY")
    x = np.asarray(x, float); g, d, why = trust(x, c)
    raw = float(np.array(c["coef"]) @ ((x - np.array(c["mean"])) / np.array(c["std"])) + c["intercept"])
    lim = c["bound_frac"] * power_kw; q = float(np.clip(raw * power_kw / c["power_ref"], -lim, lim)) * g
    return q, dict(g=round(g, 3), distance=round(d, 3), reason=why, raw_kw=round(raw, 2), applied_kw=round(q, 2), bound_kw=round(lim, 1), interval_kw=round(c["interval90"] * (2 - g), 1))
