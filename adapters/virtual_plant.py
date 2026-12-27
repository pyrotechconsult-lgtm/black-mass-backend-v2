"""Independent virtual plant with parameter mismatch, sensors with noise, lag and lab delay.

The controller never sees the hidden parameters or the true state, only the observations.
"""
from __future__ import annotations
import numpy as np
from twin import config as cf, species as sp, engine as E

J = sp.IDX
MISMATCH = dict(th_loss=1.10, th_kin=0.85, th_c=1.05, th_dust=1.30)


class VirtualPlant:
    def __init__(self, c, seed=7, mismatch=None, structural=True):
        self.c = c; self.rng = np.random.default_rng(seed)
        self.mm = {**MISMATCH, **(mismatch or {})}
        par = cf.params(c)
        for k, v in self.mm.items():
            par[k] = par[k] * v
        self.eng = E.Engine(par, 1); self.structural = structural
        al, sl = cf.heel_guess(c)
        self.s = self.eng.initial(al, sl, c["start_c"] + float(self.rng.normal(0, 6)), c["metal_heel_kg"], c["slag_heel_kg"])
        self.base_loss = self.eng.p["th_loss"].copy(); self.t_bias = float(self.rng.normal(0, 1.5)); self.drift = 0.0; self.lab = []

    def structural_loss(self):
        """Hidden discrepancy the physics model lacks: extra loss with superheat and power density."""
        if not self.structural or not self.s.last:
            return 0.0
        L = self.s.last; Ts = float(self.eng.temps(self.s)[0][0]) - 273.15
        return float(0.45 * (Ts - 1480.0) + 0.05 * (L["P"][0] - self.c["power_kw"] * 0.8) + 18.0 * (L["cov"][0] - 0.35) * 2) * self.c["power_kw"] / 1250.0

    def step(self, u, dt):
        self.drift = 0.995 * self.drift + float(self.rng.normal(0, 0.0012))
        self.eng.p["th_loss"] = self.base_loss * (1 + self.drift)
        self.eng.p["q_ml"] = np.array([self.structural_loss()])
        self.eng._winv = None if self.s.t % 900 < dt else self.eng._winv
        self.eng.advance(self.s, u, dt)

    def measure(self, dead=()):
        """Signals available now.  Units and quality follow examples/tags.csv."""
        r = self.rng; L = self.s.last; og = L["og"][0]
        Ts = float(self.eng.temps(self.s)[0][0]) - 273.15
        g = {k: og[i] for i, k in enumerate(sp.GAS_SPECIES)}
        qc = float(L["q_cool"][0].sum() + L["q_open"][0])
        m = dict(bath_degC=Ts + self.t_bias + r.normal(0, 4.0), cooling_kW=qc * (1 + r.normal(0, 0.015)), carbon_gas_kmol_h=(g["CO"] + g["CO2"]) * 3600 * (1 + r.normal(0, 0.02)),
                 gas_nm3_h=og.sum() * 3600 * 22.414 * (1 + r.normal(0, 0.02)), CO_dry_pct=100 * g["CO"] / (og.sum() - g["H2O"]) * (1 + r.normal(0, 0.01)), active_power_kW=float(L["P"][0]) * (1 + r.normal(0, 0.003)),
                 shell_degC=float(self.s.Tw[0, 0, -1]) - 273.15 + r.normal(0, 1.0))
        return {k: (None if k in dead else float(v)) for k, v in m.items()}

    def tap(self, kind, t_h, delay_h=0.75):
        """Tap with weighing error; the assay is released later and stays attached to its tap."""
        kg, out = self.eng.tap(self.s, kind, True)
        w = float(kg[0]) * (1 + self.rng.normal(0, 0.005)); el = sp.element_masses(np.concatenate([np.zeros(E.MS_.start), out[0], np.zeros(sp.NS - E.MS_.stop)]) if kind == "metal" else np.concatenate([np.zeros(E.SS.start), out[0], np.zeros(sp.NS - E.DS.stop)]))
        tot = max(el.sum() if kind == "metal" else float(kg[0]), 1e-9)
        assay = {e: float(100 * el[sp.EIDX[e]] / tot * (1 + self.rng.normal(0, 0.015))) for e in ("Ni", "Co", "Cu", "Fe", "Mn", "Li", "P")}
        self.lab.append(dict(kind=kind, tap_h=t_h, release_h=t_h + delay_h, kg=w, wt=assay))
        return w
