"""Constrained economic receding-horizon optimiser.

Decision vector per block: active power, lance oxygen, flux (feed optional).  The finite move
sets are searched exactly in two stages (power sequence, then material moves around the best
power sequence), every candidate being rolled out under every uncertainty scenario with the
hybrid transition model.  A candidate is feasible only if ALL scenarios satisfy the tightened
hard constraints.  The caller receives the first move, never a plant write.
"""
from __future__ import annotations
import itertools
import time
import numpy as np
from twin import species as sp, engine as E, economics as ec, vessel as vs
from . import predict

EI = sp.EIDX
SCEN = [dict(name="nominal", th_loss=1.0, th_c=1.0, th_kin=1.0), dict(name="higher loss, less carbon", th_loss=1.08, th_c=0.95, th_kin=1.0),
        dict(name="lower loss, slower kinetics", th_loss=0.93, th_c=1.03, th_kin=0.85)]


def limits(c: dict) -> dict:
    """Operating envelope used by the optimiser.  Software-fixture values pending site approval."""
    pmax = vs.PRESETS[c["preset"]]["p_max"] * (0.7 if c["fault"] == "power_limit" else 1.0)
    s = c["feed_kg_h"] / 1000.0
    return dict(power=(0.35 * c["power_kw"], pmax), power_ramp=0.10 * c["power_kw"], o2=(0.7 * c["o2_nm3_h"], 1.4 * c["o2_nm3_h"]), o2_ramp=0.12 * max(c["o2_nm3_h"], 1e-9),
                flux=(0.6 * c["flux_kg_h"], 1.5 * c["flux_kg_h"]), flux_ramp=0.15 * c["flux_kg_h"], feed=(0.5 * c["feed_kg_h"], 1.15 * c["feed_kg_h"]), feed_ramp=0.08 * c["feed_kg_h"],
                T_max=c["target_c"] + 110.0, slag_superheat_min=60.0, alloy_superheat_min=35.0, roof_max=1700.0, gas_max=1100.0 * s ** 0.95 + 5, level_max=0.55 * c["height_m"], char_max=60.0 * vs.areas(c["diameter_m"], c["height_m"])["bath"],
                T_backoff=8.0, source="software fixture, awaiting site approval")


def _cost(r, s0, c, pr, moves, block_h, tgt, prev, w):
    """Objective terms per candidate-scenario row."""
    d = r["d_cum"]; dt_h = block_h * moves["power"].shape[1]
    kwh = (r["d_ein"][:, 0] + r["d_ein"][:, 2]) / 3600
    s1 = r["state"]
    # economic terms: marginal streams controlled by the moves
    alloy = d[:, E.SI["alloy_tap"]].copy()
    alloy[:, E.MS_] += s1.n[:, E.MS_] - s0.n[:, E.MS_] + s1.n[:, E.DS] - s0.n[:, E.DS]   # tapped + stock change
    el = (alloy @ sp.A) * sp.ME
    rev = sum(el[:, EI[e]] * pr["downstream_yield"][e] * pr["payable"][e] * pr["metal_inr_kg"][e] for e in ("Ni", "Co", "Cu"))
    pen = el[:, EI["Fe"]] * 60.0 + el[:, EI["Mn"]] * 70.0 + el[:, EI["P"]] * 400.0
    sl = d[:, E.SI["slag_tap"]].copy(); sl[:, E.SS] += s1.n[:, E.SS] + s1.n[:, E.ZS] - s0.n[:, E.SS] - s0.n[:, E.ZS]
    li = (sl @ sp.A)[:, EI["Li"]] * 6.94
    lp = pr["metal_inr_kg"]["Li"] * pr["payable"]["Li"]
    if c["route"] in ("slag", "both"):
        q = pr["li_slag"]; rev = rev + li * q["leach"] * q["purify"] * q["accept"] * lp
    cost = kwh * c["tariff_inr_kwh"] + moves["o2"].sum(1) * block_h * pr["o2_inr_nm3"] + moves["flux"].sum(1) * block_h * pr["flux_inr_kg"] + r["wear"][:, -1] * pr["refractory_inr_kg"] + moves["feed"].sum(1) * block_h * pr["feed_inr_t"] / 1000
    track = w["T"] * np.mean(((r["T"] - tgt) / 20.0) ** 2, 1)
    dp = np.diff(np.concatenate([np.full((len(kwh), 1), prev["power"]), moves["power"]], 1), axis=1)
    do = np.diff(np.concatenate([np.full((len(kwh), 1), prev["o2"]), moves["o2"]], 1), axis=1)
    dfx = np.diff(np.concatenate([np.full((len(kwh), 1), prev["flux"]), moves["flux"]], 1), axis=1)
    mv = w["dP"] * ((dp / (0.1 * c["power_kw"])) ** 2).sum(1) + w["dO"] * ((do / max(0.12 * c["o2_nm3_h"], 1e-9)) ** 2).sum(1) + w["dF"] * ((dfx / max(0.15 * c["flux_kg_h"], 1e-9)) ** 2).sum(1)
    term = w["term"] * ((r["T"][:, -1] - tgt) / 20.0) ** 2 + w["char"] * (r["char"][:, -1] / (12.0 * np.pi * c["diameter_m"] ** 2 / 4) - 1.0) ** 2
    # soft limit with slack: char bank above 28 kg/m2 (housekeeping target, not a protection limit)
    eps = np.maximum(r["char"] / (np.pi * c["diameter_m"] ** 2 / 4) / 28.0 - 1.0, 0)
    slack = w["soft"] * (eps.sum(1) + 2 * (eps ** 2).sum(1))
    en = w["E"] * kwh / max(c["power_kw"] * dt_h, 1e-9)
    return dict(cost=cost, revenue=rev - pen, tracking=track, movement=mv, terminal=term, energy=en, soft_slack=slack, kwh=kwh)


WEIGHTS = dict(T=1.0, dP=0.05, dO=0.06, dF=0.05, term=1.2, char=0.5, E=0.10, soft=4.0, C_ref=6000.0)


def _check(r, lim):
    """Worst value and margin of every hard constraint per row (positive margin = satisfied)."""
    b = lim["T_backoff"]
    return {"T_max": lim["T_max"] - b - r["Tmax"].max(1), "slag superheat": r["sh_min"].min(1) - lim["slag_superheat_min"] - b,
            "alloy superheat": (r["Tm"] - r["liq_m"]).min(1) - lim["alloy_superheat_min"] - b, "roof": lim["roof_max"] - b - r["roof"].max(1),
            "gas flow": lim["gas_max"] - r["gas"].max(1), "bath level": lim["level_max"] - r["z"].max(1), "char bank": lim["char_max"] - r["char"].max(1)}


def solve(c, s0, prev, t_h, pr, theta=None, q_ml=0.0, N=6, block_s=600.0, dt=60.0, deadline_s=20.0, weights=None, feed_free=False, keep=12):
    t0 = time.perf_counter(); lim = limits(c); w = {**WEIGHTS, **(weights or {})}; ns = len(SCEN); tgt = c["target_c"]
    if c["fault"] == "solver_timeout":
        deadline_s = 0.0

    def evaluate(seqs):
        """seqs: list of dict(power[N], o2[N], flux[N], feed[N])."""
        B = len(seqs) * ns
        mv = {k: np.repeat(np.array([q[k] for q in seqs], float), ns, 0) for k in ("power", "o2", "flux", "feed")}
        mv["carbon"] = np.full((B, N), prev["carbon"])
        th = {k: np.tile([s_[k] for s_ in SCEN], len(seqs)) * (theta or {}).get(k, 1.0) for k in ("th_loss", "th_c", "th_kin")}
        eng = predict.make_engine(c, B, th, q_ml)
        r = predict.rollout(eng, s0, c, mv, block_s, dt, t_h)
        ct = _cost(r, s0, c, pr, mv, block_s / 3600, tgt, prev, w); mg = _check(r, lim)
        J_ = (ct["cost"] - ct["revenue"]) / w["C_ref"] + ct["tracking"] + ct["movement"] + ct["terminal"] + ct["energy"] + ct["soft_slack"]
        J_ = J_.reshape(-1, ns); feas = np.all([m.reshape(-1, ns).min(1) >= 0 for m in mg.values()], 0) & np.isfinite(J_).all(1)
        rows = []
        for i, q in enumerate(seqs):
            a = i * ns
            rows.append(dict(moves=q, J=float(J_[i].mean() + 0.3 * (J_[i].max() - J_[i].mean())), feasible=bool(feas[i]), margins={k: float(m[a:a + ns].min()) for k, m in mg.items()},
                             terms={k: float(np.mean(v[a:a + ns])) for k, v in ct.items()}, T=r["T"][a:a + ns], traj={k: r[k][a].tolist() for k in ("T", "Tm", "liq", "liq_m", "roof", "gas", "char", "CoO")}))
        return rows

    def seq(p1=0., p2=0., o=0., f_=0., fd=0.):
        P, O, F, D = [], [], [], []
        p, ox, fx, fe = prev["power"], prev["o2"], prev["flux"], prev["feed"]
        for i in range(N):
            if i == 0:
                p += p1 * lim["power_ramp"]; ox += o * lim["o2_ramp"]; fx += f_ * lim["flux_ramp"]; fe += fd * lim["feed_ramp"]
            elif i in (1, 2):
                p += p2 * lim["power_ramp"]
            p = float(np.clip(p, *lim["power"])); ox = float(np.clip(ox, *lim["o2"])); fx = float(np.clip(fx, *lim["flux"])); fe = float(np.clip(fe, *lim["feed"]))
            P.append(p); O.append(ox); F.append(fx); D.append(fe)
        return dict(power=P, o2=O, flux=F, feed=D)

    hold = seq()
    s1 = [hold] + [seq(a, b) for a in (-1, -.5, -.2, 0, .2, .5, 1) for b in (-1, -.4, 0, .4, 1) if (a, b) != (0, 0)]
    R1 = evaluate(s1); H = R1[0]
    if time.perf_counter() - t0 > deadline_s:
        return dict(status="TIMEOUT", first=None, hold=_pub(H), reasons=["SOLVER_DEADLINE"], solve_s=time.perf_counter() - t0, candidates=[], limits=lim, n_candidates=len(R1))
    ok = [r for r in R1 if r["feasible"]]
    seed = min(ok or R1, key=lambda r: r["J"] + (0 if r["feasible"] else 1e3 - 10 * min(r["margins"].values())))
    k = s1.index(seed["moves"]); ab = [(0, 0)] + [(a, b) for a in (-1, -.5, -.2, 0, .2, .5, 1) for b in (-1, -.4, 0, .4, 1) if (a, b) != (0, 0)]
    a, b = ab[k]
    s2 = [seq(a, b, o, f_, fd) for o, f_, fd in itertools.product((-1, 0, 1), (-1, 0, 1), ((-1, 0, 1) if feed_free else (0,))) if (o, f_, fd) != (0, 0, 0)]
    R2 = evaluate(s2)
    el = time.perf_counter() - t0
    if el > deadline_s:
        return dict(status="TIMEOUT", first=None, hold=_pub(H), reasons=["SOLVER_DEADLINE"], solve_s=el, candidates=[], limits=lim, n_candidates=len(R1) + len(R2))
    allr = R1 + R2; ok = [r for r in allr if r["feasible"]]
    ranked = sorted(allr, key=lambda r: (not r["feasible"], r["J"]))
    if not ok:
        worst = min(H["margins"], key=H["margins"].get)
        return dict(status="INFEASIBLE", first=None, hold=_pub(H), reasons=["EMPTY_FEASIBLE_SET", f"binding: {worst}"], solve_s=el, candidates=[_pub(r) for r in ranked[:keep]], limits=lim, n_candidates=len(allr))
    best = ranked[0]
    if H["feasible"] and best["J"] > H["J"] - 1e-3:
        best = H
    mv = best["moves"]
    first = {q: round(mv[q][0], 3) for q in ("power", "o2", "flux", "feed")}
    return dict(status="OPTIMAL", first=first, sequence=mv, hold=_pub(H), best=_pub(best), improvement=round(H["J"] - best["J"], 4), candidates=[_pub(r) for r in ranked[:keep]], excluded=[_pub(r) for r in ranked if not r["feasible"]][:keep],
                active=[q for q, m in best["margins"].items() if m < (25 if "level" not in q else 0.05)], limits=lim, solve_s=el, n_candidates=len(allr), scenarios=[s_["name"] for s_ in SCEN], block_s=block_s, horizon=N,
                band=dict(lo=np.min(best["T"], 0).round(2).tolist(), hi=np.max(best["T"], 0).round(2).tolist(), hold_lo=np.min(H["T"], 0).round(2).tolist(), hold_hi=np.max(H["T"], 0).round(2).tolist()), reasons=[])


def _pub(r):
    return dict(first={q: round(r["moves"][q][0], 2) for q in r["moves"]}, moves={q: [round(x, 2) for x in v] for q, v in r["moves"].items()}, J=round(r["J"], 5), feasible=r["feasible"],
                margins={k: round(v, 3) for k, v in r["margins"].items()}, terms={k: round(v, 4) for k, v in r["terms"].items()}, traj={k: [round(x, 3) for x in v] for k, v in r["traj"].items()})
