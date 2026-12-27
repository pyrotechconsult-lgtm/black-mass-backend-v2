"""Equilibrium adapter: mass-action slag/alloy/gas closure on the reduced data set.

`solve` finds the oxygen potential at which every element balance and the oxygen + carbon balance
close (equivalent to a constrained Gibbs minimum for this phase list: one alloy, one slag, ideal
gas, optional graphite at unit activity).  `EquilibriumAdapter` is the seam where a licensed
database client or a validated lookup table can be substituted without touching callers.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from . import thermo as th, species as sp

MET = [("Ni", "NiO", 1), ("Co", "CoO", 1), ("Cu", "Cu2O", 2), ("Fe", "FeO", 1), ("Mn", "MnO", 1), ("Si", "SiO2", 1), ("P", "P2O5", 2)]


def _split(tot, n_former, T, lp, it=80):
    """Moles of each metal in alloy and oxide in slag at log10 pO2 = lp (damped fixed point)."""
    p = 10.0 ** lp; m = {e: tot.get(e, 0.0) * (0.9 if e in ("Ni", "Co", "Cu") else 0.5) for e, *_ in MET}
    for _ in range(it):
        nm = sum(m.values()) + 1e-12; ox = {o: (tot.get(e, 0.0) - m[e]) / k for e, o, k in MET}; ns = sum(ox.values()) + n_former + 1e-12
        for e, o, k in MET:
            N = tot.get(e, 0.0)
            if N <= 0:
                m[e] = 0.0; continue
            Kf = th.K(th.dg_formation(o, T), T); am_c = th.GAMMA_METAL[e] / nm; ao_c = th.GAMMA_SLAG[o] / ns
            g = lambda x: np.log(ao_c * max(N - x, 1e-300) / k) - k * np.log(am_c * max(x, 1e-300)) - np.log(Kf) - th.O2_PER_OXIDE[o] * np.log(p)
            lo, hi = N * 1e-14, N * (1 - 1e-14)
            x = lo if g(lo) < 0 else (hi if g(hi) > 0 else brentq(g, lo, hi, xtol=N * 1e-13))
            m[e] = 0.5 * m[e] + 0.5 * x
    return m, {o: (tot.get(e, 0.0) - m[e]) / k for e, o, k in MET}


def partition_curve(tot, n_former, T, lps):
    out = {e: [] for e, *_ in MET}
    for lp in lps:
        m, _ = _split(tot, n_former, T, lp, 40)
        for e, *_ in MET:
            out[e].append(round(100 * m[e] / tot[e], 4) if tot.get(e, 0) > 0 else None)
    return out


def solve(tot, n_former, n_C, n_O, T, p=1.0):
    """tot: mol metals; n_O: reducible oxygen (mol, excluding fixed oxides); n_C: mol carbon."""
    lp_c = np.log10(th.po2_c_co(T, 1.0, p))                      # graphite saturation limit

    def oxy(lp):
        m, ox = _split(tot, n_former, T, lp, 40)
        r = np.sqrt(10.0 ** lp) * th.K(th.dg_formation("CO2", T) - th.dg_formation("CO", T), T)   # pCO2/pCO
        no = sum(ox[o] * 2 * th.O2_PER_OXIDE[o] for _, o, _ in MET)
        return no + n_C * (1 + 2 * r) / (1 + r) - n_O, m, ox, r
    f0 = oxy(lp_c)[0]
    if f0 > 0:                                                    # not enough oxygen to burn all carbon: graphite remains
        _, m, ox, r = oxy(lp_c); no = sum(ox[o] * 2 * th.O2_PER_OXIDE[o] for _, o, _ in MET)
        gas_c = (n_O - no) * (1 + r) / (1 + 2 * r)
        return dict(log_pO2=lp_c, graphite=n_C - gas_c, metal=m, oxide=ox, CO=gas_c / (1 + r), CO2=gas_c * r / (1 + r), residual=0.0)
    lp = brentq(lambda x: oxy(x)[0], lp_c, 0.0, xtol=1e-10); res, m, ox, r = oxy(lp)
    return dict(log_pO2=lp, graphite=0.0, metal=m, oxide=ox, CO=n_C / (1 + r), CO2=n_C * r / (1 + r), residual=float(res))


class EquilibriumAdapter:
    """Default provider.  Subclass and override `solve` for a licensed database."""
    name = "reduced mass-action set"; licensed = False
    domain = dict(T_K=(1473.0, 2073.0))

    def solve(self, *a, **k):
        T = k.get("T", a[4] if len(a) > 4 else 1773.0)
        if not self.domain["T_K"][0] <= T <= self.domain["T_K"][1]:
            raise ValueError("temperature outside the adapter domain")
        return solve(*a, **k)


def for_feed(c, T_c=None):
    """Equilibrium end-point and partition curves for a resolved scenario, per 1000 kg dry feed."""
    from . import config as cf
    T = (T_c or c["target_c"]) + 273.15; k = 1000.0 / 1.0
    n = (cf.feed_unit(c) * c["feed_kg_h"] + cf.flux_unit(c) * c["flux_kg_h"]) * k / c["feed_kg_h"]
    n = n.copy(); n[sp.BED_SPECIES.index("C")] += c["carbon_kg_h"] / c["feed_kg_h"] * 1000 / 12.011
    if c["cuo_kg_h"]:
        n[sp.BED_SPECIES.index("CuO")] += c["cuo_kg_h"] / c["feed_kg_h"] * 1000 / 79.545
    el = n @ sp.A[sp.IB]; g = lambda e: float(el[sp.EIDX[e]])
    tot = {e: g(e) for e, *_ in MET}
    former = g("Ca") + g("Mg") + g("Al") / 2 + g("Li") / 2 + g("F") / 2 + g("X") / 60
    fixed_O = g("Ca") + g("Mg") + 1.5 * g("Al") + max(g("Li") - g("F") - g("Cl"), 0) / 2 + n[sp.BED_SPECIES.index("H2O")]
    O = g("O") - fixed_O + c["o2_nm3_h"] / 22.414 * 2 / c["feed_kg_h"] * 1000
    s = EquilibriumAdapter().solve(tot, former, g("C"), O, T)
    lps = np.linspace(-15, -5, 41)
    return dict(T_c=T - 273.15, log_pO2=round(float(s["log_pO2"]), 3), graphite_kg=round(s["graphite"] * 12.011, 2), CO_kmol=round(s["CO"], 3), CO2_kmol=round(s["CO2"], 3),
                to_alloy={e: (round(100 * s["metal"][e] / tot[e], 3) if tot[e] > 0 else None) for e in tot}, curve=dict(log_pO2=[round(float(x), 3) for x in lps], to_alloy=partition_curve(tot, former, T, lps)), graphite_limit=round(float(np.log10(th.po2_c_co(T))), 3), provider=EquilibriumAdapter.name)
