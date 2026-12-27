"""Steady-window data reconciliation: weighted least squares under hard element conservation."""
from __future__ import annotations
import numpy as np
from scipy.stats import chi2


def reconcile(meas, sd, sign, inv=0.0, p_gate=0.01):
    """min sum((x-m)/sd)^2  s.t. sum(sign*x) = inv.   meas, sd, sign: 1-D arrays."""
    m, s, a = np.asarray(meas, float), np.asarray(sd, float), np.asarray(sign, float)
    if not (np.isfinite(m).all() and (s > 0).all()):
        raise ValueError("reconciliation needs finite measurements and positive uncertainties")
    V = s ** 2; r = a @ m - inv; S = (a * a * V).sum()
    x = m - V * a * r / S
    neg = x < 0
    if neg.any():                                                  # one active-set pass on non-negativity
        x2 = x.copy(); x2[neg] = 0; fr = ~neg; r2 = a[fr] @ m[fr] - inv; x2[fr] = m[fr] - V[fr] * a[fr] * r2 / max((a[fr] ** 2 * V[fr]).sum(), 1e-30); x = x2
    stat = r * r / S
    adj = np.abs(x - m) / np.sqrt(np.maximum(V - V * V * a * a / S, 1e-30)) if False else np.abs(x - m) / s
    return dict(x=x, imbalance=float(r), statistic=float(stat), p_value=float(chi2.sf(stat, 1)), gross_error=bool(chi2.sf(stat, 1) < p_gate), adjust_sigma=adj)


def campaign(matrix, seed=7, bias=None):
    """Reconcile element flows for a finished campaign from simulated weighbridge and lab data."""
    rng = np.random.default_rng(seed); out = []
    rel = dict(feed=0.012, alloy_tap=0.010, slag_tap=0.020, mech_dust=0.10, offgas=0.15, stock=0.03)
    for row in matrix:
        if row["element"] not in ("Ni", "Co", "Cu", "Li", "Mn", "Fe", "P", "F"):
            continue
        fin = row["feed"] + row["flux"] + row["carbon"] + row["electrode"] + row["refractory"] + row["gas_in"]
        if fin < 1e-6:
            continue
        true = np.array([fin, row["alloy_tap"], row["slag_tap"], row["mech_dust"], row["offgas"], row["d_alloy"] + row["d_slag"] + row["d_other"]])
        sd = np.array([rel["feed"], rel["alloy_tap"], rel["slag_tap"], rel["mech_dust"], rel["offgas"], rel["stock"]]) * np.maximum(np.abs(true), 0.004 * fin)
        m = true + rng.normal(0, 1, 6) * sd
        if bias and bias.get("stream") == "slag_tap":
            m[2] *= 1 + bias["rel"]
        neg = true[5] < 0
        r = reconcile(np.append(m[:5], abs(m[5])), sd, [1, -1, -1, -1, -1, 1 if neg else -1])
        names = ["feed + additions", "alloy taps", "slag taps", "dust", "off-gas", "stock change"]
        out.append(dict(element=row["element"], streams=[dict(name=n, raw=round(float(a), 4), sd=round(float(s), 4), reconciled=round(float(x), 4), adj_sigma=round(float(q), 3)) for n, a, s, x, q in zip(names, np.append(m[:5], abs(m[5])), sd, r["x"], r["adjust_sigma"])],
                        imbalance=round(r["imbalance"], 4), p_value=round(r["p_value"], 4), gross_error=r["gross_error"]))
    return out
