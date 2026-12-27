"""Closed-loop demonstration: estimator + hybrid model + MPC against the mismatched virtual plant."""
from __future__ import annotations
import numpy as np
from twin import config as cf, assay as asy, economics as ec, timeline as tl, engine as E, vessel as vs
from adapters.virtual_plant import VirtualPlant
from estimation.mhe import MHE
from learning.features import vector
from learning.infer import correction
from . import optimize, validate, fallback


def _loop(c, mode, pr, progress=None, record_s=120.0, dt=30.0, ctrl_s=600.0, base=0.0, span=1.0):
    """mode: hold | pi | mpc.  All modes face the same plant seed, noise and mismatch."""
    c = {**c, "control": mode}
    vp = VirtualPlant(c, seed=c["seed"]); pmax = optimize.limits(c)["power"][1]
    set_ = dict(power=min(c["power_kw"], pmax), o2=c["o2_nm3_h"], flux=c["flux_kg_h"], feed=c["feed_kg_h"], carbon=c["carbon_kg_h"])
    pi = tl.PowerPI(c["target_c"], set_["power"], 0.35 * c["power_kw"], pmax, 0.02 * pmax)
    _, meng, ms = cf.build(c)                                                  # model twin: nominal parameters, nominal heel
    est = MHE(c, ms); sh = ms; e = dict(T=c["start_c"], T_sd=8.0, th_loss=1.0, th_c=1.0, th_kin=1.0, innovation=0.0, sd_loss=.05, sd_c=.03, cond=None)
    fl = asy.flags(c["assay"], c["moisture_pct"], c["chem"]); q = 0.0; info = dict(g=0.0, reason="WARM_UP")
    series, walls, taps, dec, obs, peak = [], [], [], [], [], set_["power"]
    steps = int(round(c["duration_h"] * 3600 / dt)); rec = int(record_s / dt); nc = int(ctrl_s / dt); hist_pred = {}; tm = []
    cs = lambda h: int(round(h * 3600 / dt)); recent = []
    for k in range(steps):
        t_h = k * dt / 3600
        if mode == "mpc" and k % nc == 0 and k:
            m = vp.measure()
            sh, e = est.update(dict(feed=set_["feed"], power=used["power"], flux=used["flux"], carbon=used["carbon"], o2=used["o2"]), ctrl_s, m, recent, q); recent = []
            for lab in [x for x in vp.lab if x["release_h"] <= t_h and not x.get("done")]:
                lab["done"] = True
                if lab["kind"] == "slag":
                    lab["status"] = est.late_assay(lab, hist_pred.get(round(lab["tap_h"], 3)), t_h)
                else:
                    lab["status"] = "recorded"
            if c["hybrid"]:
                q, info = correction(vector(E.Engine({**cf.params(c)}, 1), _one(sh), e["T"])[0] if sh.last else np.full(6, np.nan), c["chem"], set_["power"])
            else:
                q, info = 0.0, dict(g=0.0, reason="DISABLED")
            obs.append(dict(t_h=round(t_h, 4), meas={a: round(b, 3) for a, b in m.items() if b is not None}, est={a: (round(b, 4) if isinstance(b, float) else b) for a, b in e.items()}, true_T=round(float(vp.eng.temps(vp.s)[0][0]) - 273.15, 2), ml=info))
        used = dict(set_)
        if mode == "pi" and k and k % 4 == 0:
            set_["power"] = pi(vp.measure()["bath_degC"], 4 * dt)
        if mode == "mpc" and k % nc == 0 and k:
            why = fallback.guards(c, fl, t_h, e["innovation"] if k > 3 * nc else None); prev = dict(set_)
            if why:
                sol = dict(status="WITHHELD", first=None, reasons=why, solve_s=0.0)
            else:
                th = {a: e[a] for a in ("th_loss", "th_c", "th_kin")}
                sol = optimize.solve(c, _one(sh), prev, t_h, pr, th, q, feed_free=c.get("feed_free", False))
                if sol["first"]:
                    ok, f_ = validate.check(c, _one(sh), prev, sol, t_h, th, q)
                    sol["validator"] = dict(ok=ok, findings=f_)
                    if not ok:
                        sol.update(status="WITHHELD", first=None, reasons=["VALIDATOR_REJECT"] + f_)
                tm.append(sol["solve_s"])
            if sol["first"]:
                set_.update(sol["first"])
            dec.append(dict(t_h=round(t_h, 4), status=sol["status"], first=sol["first"], prev={a: round(b, 2) for a, b in prev.items()}, reasons=sol.get("reasons", []), improvement=sol.get("improvement"), solve_s=round(sol["solve_s"], 3), active=sol.get("active", []),
                            predicted_T=(sol["best"]["traj"]["T"][0] if sol.get("best") else None), band=(sol.get("band") or {}).get("hi", [None])[0] and [sol["band"]["lo"][0], sol["band"]["hi"][0]], n_candidates=sol.get("n_candidates")))
            if sol.get("best"):
                dec[-1]["detail"] = {a: sol[a] for a in ("hold", "best", "candidates", "excluded", "band", "limits", "sequence") if a in sol} if k == nc * max(1, (steps // nc) // 4) else None
        peak = max(peak, set_["power"])
        u = cf.inputs(c, 1, feed=set_["feed"], power=set_["power"], flux=set_["flux"], carbon=set_["carbon"], o2=set_["o2"])
        u["_feed"], u["_flux"], u["_carbon"] = (np.array([set_[x]]) for x in ("feed", "flux", "carbon"))
        vp.step(u, dt); kk = k + 1
        for kind, per in (("slag", c["slag_tap_h"]), ("metal", c["metal_tap_h"])):
            if kk % cs(per) == 0:
                th_ = kk * dt / 3600
                if kind == "slag" and sh.last:
                    hist_pred[round(th_, 3)] = float(sh.last["w"]["CoO"][0] * .786 + sh.last["w"]["NiO"][0] * .786) + 0.35
                T = float(vp.eng.temps(vp.s)[0 if kind == "slag" else 1][0]) - 273.15
                w = vp.tap(kind, th_); L = vp.lab[-1]; recent.append(kind)
                taps.append(dict(id=f"TAP-{len(taps)+1:03d}-{kind[0].upper()}", t_h=round(th_, 4), kind=kind, kg=round(w, 2), T_c=round(T, 1), comp={a: round(b, 4) for a, b in L["wt"].items()}, release_h=round(L["release_h"], 3)))
        if kk % rec == 0 or kk == 1:
            r = tl.snapshot(vp.eng, vp.s, c, u); r["_rates"] = r["_rates"]; r["T_est"] = round(e["T"], 2); r["T_est_sd"] = round(e["T_sd"], 2); r["q_ml"] = round(q, 2); series.append(r)
            walls.append([[round(float(x) - 273.15, 1) for x in w] for w in vp.s.Tw[0]])
        if progress and k % 60 == 0:
            progress(base + span * k / steps, mode)
    R = dict(cfg=c, eng=vp.eng, state=vp.s, series=series, walls=walls, taps=taps, prices=pr, peak=peak)
    S = tl.summarise(R)
    T = np.array([r["T_slag"] for r in series]); tgt = c["target_c"]; P = np.array([r["power_kw"] for r in series])
    S["control"] = dict(iae_c_h=round(float(np.abs(T - tgt).mean() * c["duration_h"]), 2), max_dev_c=round(float(np.abs(T - tgt).max()), 2), above_max_h=round(float((T > optimize.limits(c)["T_max"]).mean() * c["duration_h"]), 3),
                        movement_kw=round(float(np.abs(np.diff(P)).sum()), 1), solve_p50=round(float(np.median(tm)), 3) if tm else None, solve_p95=round(float(np.quantile(tm, .95)), 3) if tm else None, solve_max=round(float(np.max(tm)), 3) if tm else None,
                        advice_available=round(float(np.mean([d["first"] is not None for d in dec])), 3) if dec else None)
    # terminal-equalised contribution: stored heat difference valued as electricity at the furnace efficiency
    return dict(R=R, S=S, decisions=dec, observations=obs, lab=[{a: b for a, b in x.items() if a != "done"} for x in vp.lab], estimator_archive=len(est.archive))


def _one(s):
    return s if s.n.shape[0] == 1 else s


def compare(sc, prices=None, progress=None, modes=("hold", "pi", "mpc")):
    c = cf.resolve(dict(sc)); c["_resolved"] = True; pr = ec.merge(prices)
    if c["fault"] == "low_payability":
        pr["payable"] = {k: v * 0.7 for k, v in pr["payable"].items()}
    out = {}
    for i, m in enumerate(modes):
        out[m] = _loop(c, m, pr, progress, base=i / len(modes), span=1 / len(modes))
    ref = out[modes[0]]; eta = vs.FURNACE_TYPES[c["furnace_type"]]["eta_el"]; tab = []
    for m in modes:
        S = out[m]["S"]; k = S["kpi"]; dE = k["stored_kwh"] - ref["S"]["kpi"]["stored_kwh"]
        adj = S["economics"]["net"] + dE / eta * c["tariff_inr_kwh"]
        tab.append(dict(mode=m, sec=k["sec_kwh_t"], sec_matched=round(k["sec_kwh_t"] - dE / eta / k["dry_feed_t"], 2), T_mean=k["T_mean"], iae=S["control"]["iae_c_h"], max_dev=S["control"]["max_dev_c"], movement=S["control"]["movement_kw"], rec_ni=k["rec"]["Ni"], rec_co=k["rec"]["Co"], li_slag=k["li_to_slag"],
                        refractory=k["refractory_kg"], net_per_t=S["economics"]["net_per_t"], net_matched_per_t=round(adj / k["dry_feed_t"], 2), conversion=S["economics"]["conversion_cost_per_t"], stored_delta_kwh=round(dE, 2), solve_p95=S["control"]["solve_p95"], advice=S["control"]["advice_available"]))
    return dict(cfg=c, runs=out, table=tab)
