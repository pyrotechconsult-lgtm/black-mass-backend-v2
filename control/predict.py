"""Batch forecasts with the SAME versioned hybrid transition model used by the simulator."""
from __future__ import annotations
import numpy as np
from twin import species as sp, engine as E, config as cf, slag as sg

J = sp.IDX


def make_engine(c, B, theta=None, q_ml=0.0):
    """Prediction engine: scenario parameters times estimated corrections."""
    par = cf.params(c)
    for k, v in (theta or {}).items():
        par[k] = np.asarray(par[k]) * v
    par["q_ml"] = q_ml
    return E.Engine(par, B)


def rollout(eng: E.Engine, s0: E.State, c: dict, moves: dict, block_s: float, dt: float, t0_h: float, taps=True):
    """moves: dict of arrays [B, N] for power, o2, flux, feed, carbon.  Returns trajectories [B, N]
    at the end of every block plus interval sums and path extremes."""
    B = eng.B; N = moves["power"].shape[1]
    s = s0.copy() if s0.n.shape[0] == B else s0.tile(B)
    # accumulators restart for the forecast window
    keep_cum = s.cum.copy(); wear0 = s.wear_kg.copy()
    eng._winv = None; s.geom_t = s.t
    m = int(round(block_s / dt)); out = {k: np.zeros((B, N)) for k in ("T", "Tm", "liq", "liq_m", "roof", "gas", "z", "char", "bed", "wear", "Tmax", "Tmin", "CoO", "sh_min")}
    y0 = (s.ein.copy(), s.eout.copy())
    for i in range(N):
        u = cf.inputs(c, B, feed=moves["feed"][:, i], power=moves["power"][:, i], flux=moves["flux"][:, i], carbon=moves["carbon"][:, i], o2=moves["o2"][:, i])
        out["Tmax"][:, i] = -1e9; out["Tmin"][:, i] = 1e9; out["sh_min"][:, i] = 1e9
        for k in range(m):
            with np.errstate(all="ignore"):
                eng.step(s, u, dt)
            t = s.t / 3600
            if taps and c["preset"] != "lab":
                if _due(t, c["slag_tap_h"], dt):
                    eng.tap(s, "slag", True)
                if _due(t, c["metal_tap_h"], dt):
                    eng.tap(s, "metal", True)
            T = eng.temps(s)[0] - 273.15
            out["Tmax"][:, i] = np.maximum(out["Tmax"][:, i], T); out["Tmin"][:, i] = np.minimum(out["Tmin"][:, i], T)
            out["sh_min"][:, i] = np.minimum(out["sh_min"][:, i], T - s.last["liq"])
        Ts, Tm, Tb, Tg = eng.temps(s); L = s.last
        mm = s.n[:, E.MS_] * E.MWM; wt = {k: 100 * mm[:, a] / np.maximum(mm.sum(-1), 1e-9) for a, k in enumerate(sp.METAL_SPECIES)}
        out["T"][:, i] = Ts - 273.15; out["Tm"][:, i] = Tm - 273.15; out["liq"][:, i] = L["liq"]; out["liq_m"][:, i] = sg.alloy_liquidus_c(wt)
        out["roof"][:, i] = s.Tw[:, 2, 0] - 273.15; out["gas"][:, i] = L["gas_kmol_s"] * 3600 * 22.414; out["z"][:, i] = L["zs"] + L["zm"]
        out["char"][:, i] = s.n[:, J["B:C"]] * 12.011; out["bed"][:, i] = L["m_bed"]; out["CoO"][:, i] = L["w"]["CoO"]; out["wear"][:, i] = s.wear_kg - wear0
    out["state"] = s; out["d_cum"] = s.cum - keep_cum; out["d_ein"] = s.ein - y0[0]; out["d_eout"] = s.eout - y0[1]
    return out


def _due(t_h, every, dt):
    x = t_h / every
    return abs(x - round(x)) * every * 3600 < dt / 2 and round(x) > 0
