"""Moving-horizon estimator on the hybrid transition model.

Decision vector z = [initial bath-temperature offset (K), ln heat-loss factor, ln feed-carbon factor].
Cost = arrival cost (P0^-1) + sum of squared standardised residuals of bath temperature,
cooling duty and carbon in off-gas.  States follow the transition model exactly (conservation is
therefore a hard constraint) and z is bounded.  Heat-loss and carbon factors are kept separately
observable by using cooling duty and gas carbon, not temperature alone.
"""
from __future__ import annotations
import numpy as np
from twin import species as sp, engine as E, config as cf

SIG = dict(bath_degC=5.0, cooling_kW=0.02, carbon_gas_kmol_h=0.03)
P0 = np.array([8.0, 0.05, 0.03]); LO = np.array([-40.0, np.log(0.7), np.log(0.8)]); HI = np.array([40.0, np.log(1.45), np.log(1.25)])
EPS = np.array([4.0, 0.03, 0.02])


class MHE:
    def __init__(self, c, s0, window=5, dt=60.0):
        self.c, self.W, self.dt = c, window, dt
        self.z = np.zeros(3); self.arr = s0.copy(); self.hist = []; self.cov = np.diag(P0 ** 2); self.kin = 0.0; self.archive = []; self.innov = 0.0; self.cond = None
        self.log = []

    def theta(self):
        return dict(th_loss=float(np.exp(self.z[1])), th_c=float(np.exp(self.z[2])), th_kin=float(np.exp(self.kin)))

    def _sim(self, Z, s0):
        """Roll B parameter vectors through the stored inputs; returns predictions and states."""
        B = len(Z); par = cf.params(self.c)
        par["th_loss"] = par["th_loss"] * np.exp(Z[:, 1]); par["th_c"] = par["th_c"] * np.exp(Z[:, 2]); par["th_kin"] = np.exp(self.kin)
        eng = E.Engine(par, B); s = s0.tile(B); s.geom_t = s.t
        cp = (s.n[:, E.SS.start:E.DS.stop] * sp.CP[E.SS.start:E.DS.stop]).sum(-1); cpm = (s.n[:, E.MS_] * sp.CP[E.MS_]).sum(-1)
        s.H[:, E.qS] += cp * Z[:, 0]; s.H[:, E.qM] += cpm * Z[:, 0]
        Y = []; mid = None
        for h_i, h in enumerate(self.hist):
            eng.p["q_ml"] = np.full(B, h["q_ml"])
            u = cf.inputs(self.c, B, **h["u"])
            for _ in range(int(round(h["dur"] / self.dt))):
                with np.errstate(all="ignore"):
                    eng.step(s, u, self.dt)
            for kind in h["taps"]:
                eng.tap(s, kind, True)
            L = s.last
            Ts = eng.temps(s)[0] - 273.15
            Y.append(np.stack([Ts, L["q_cool"].sum(1) + L["q_open"], (L["og"][:, 0] + L["og"][:, 1]) * 3600], 1))
            if h_i == 0:
                mid = s.copy()
        return np.array(Y), s, mid                               # [T,B,3]

    def update(self, u, dur, meas, taps, q_ml=0.0):
        """Add one interval, re-solve and return the estimate with its covariance."""
        self.hist.append(dict(u=u, dur=dur, meas=meas, taps=taps, q_ml=q_ml))
        yk = np.array([[h["meas"].get(k) if h["meas"].get(k) is not None else np.nan for k in SIG] for h in self.hist], float)
        sg = np.stack([np.full(len(yk), SIG["bath_degC"]), SIG["cooling_kW"] * np.abs(yk[:, 1]), SIG["carbon_gas_kmol_h"] * np.abs(yk[:, 2])], 1)
        z = self.z.copy(); z[0] = 0.0; zp = z.copy(); Pi = np.linalg.inv(self.cov + np.diag([0.0, 0.012 ** 2, 0.006 ** 2]))
        for it in range(2):
            Z = np.vstack([z] + [z + EPS * np.eye(3)[i] for i in range(3)])
            Y, S, mid = self._sim(Z, self.arr)
            r = (yk - Y[:, 0]) / sg; ok = np.isfinite(r)
            if it == 0:
                self.innov = float(np.nanmax(np.abs(r[-1]))) if ok[-1].any() else None
            Jm = np.stack([(Y[:, i + 1] - Y[:, 0]) / EPS[i] / sg for i in range(3)], -1)[ok]; rr = np.clip(r[ok], -5, 5)
            Hm = Jm.T @ Jm + Pi
            z = np.clip(z + np.linalg.solve(Hm, Jm.T @ rr - Pi @ (z - zp)), LO, HI)
        cov = np.linalg.inv(Hm); info = Jm.T @ Jm
        self.cond = float(np.linalg.cond(info * np.outer(P0, P0) + 1e-9 * np.eye(3)))
        Y, S, mid = self._sim(z[None], self.arr)
        self.z = z
        if len(self.hist) >= self.W:                              # shift the window by one interval
            self.arr = mid; self.hist.pop(0); self.cov = cov * 1.15; self.cov[0, 0] = max(self.cov[0, 0], 9.0)
        est = dict(T=float(Y[-1, 0, 0]), T_sd=float(np.sqrt(cov[0, 0]) * 0.6 + 1.0), **self.theta(), sd_loss=float(np.sqrt(cov[1, 1])), sd_c=float(np.sqrt(cov[2, 2])), innovation=self.innov, cond=round(self.cond, 1))
        self.log.append(est)
        return S, est

    def late_assay(self, lab, pred_loss, now_h):
        """Late slag assay.  Inside the window it nudges the kinetic factor; older ones are archived."""
        age = now_h - lab["tap_h"]
        if age * 3600 > self.W * 600 * 1.5 or pred_loss is None or pred_loss <= 0:
            self.archive.append(lab); return "archived"
        obs = lab["wt"]["Ni"] + lab["wt"]["Co"]
        self.kin = float(np.clip(self.kin - 0.15 * np.clip(np.log(max(obs, 1e-3) / pred_loss), -1, 1), -0.6, 0.4))
        return "applied"
