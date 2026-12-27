"""Paired scenario studies and batched Monte Carlo with common random numbers."""
from __future__ import annotations
import numpy as np
from . import config as cf, timeline as tl, economics as ec, engine as E, species as sp, slag as sg

CASES = [
    ("Base", {}), ("Graphite +35%", dict(fault="graphite_rich")), ("Carbon -45%", dict(fault="low_carbon")), ("Moisture 2.5%", dict(moisture_pct=2.5)),
    ("No Li credit", dict(route="none")), ("Li via dust", dict(route="dust")), ("Heat loss +25%", dict(fault="heat_loss_rise")), ("Tariff x1.8", dict(fault="tariff_spike")),
    ("Payability x0.7", dict(fault="low_payability")), ("CuO collector 100 kg/h", dict(cuo_kg_h=100.0)), ("Dust x2", dict(dust_base_pct=5.0)), ("Copper-cooled wall", dict(sidewall="copper")),
    ("No MgO in flux", dict(flux_mgo_pct=0.0)), ("Target +75 C", dict(_dt=75.0)), ("Closed roof, 5% open", dict(open_frac=0.05)), ("Early Li recovery, 55%", dict(li_pre_pct=55.0)), ("Half the graphite removed", dict(c_removed_pct=50.0)),
    ("LFP contamination", dict(profile="MIXED", _drop_assay=True)),
]


def cases(sc, prices=None, progress=None):
    out = []
    base = {**sc, "control": "pi", "dt_s": 60.0, "duration_h": min(sc.get("duration_h") or 8.0, 8.0)}
    for i, (n, d) in enumerate(CASES):
        d = dict(d); s = {**base}
        if d.pop("_drop_assay", False):
            s["assay"] = None
        if "_dt" in d:
            s["target_c"] = (s.get("target_c") or 1500.0) + d.pop("_dt")
        if "cuo_kg_h" in d:
            d["cuo_kg_h"] *= (s.get("feed_kg_h") or 1000.0) / 1000
        s.update(d)
        S = tl.summarise(tl.run(s, prices=prices, record_s=600.0)); k = S["kpi"]
        out.append(dict(case=n, sec=k["sec_kwh_t"], rec_ni=k["rec"]["Ni"], rec_co=k["rec"]["Co"], li_slag=k["li_to_slag"], li_saleable=k["li_saleable_pct"], net=k["net_inr_t"], conversion=S["economics"]["conversion_cost_per_t"], refractory=k["refractory_kg"], T_mean=k["T_mean"],
                        alloy_P=S["products"]["alloy"]["wt"].get("P", 0), alloy_Fe=S["products"]["alloy"]["wt"].get("Fe", 0), slag_kg=k["slag_kg"], co2=round((k["co2_direct_kg_t"] or 0) + (k["co2_power_kg_t"] or 0), 1)))
        if progress:
            progress((i + 1) / len(CASES), n)
    for r in out:
        r["d_net"] = round(r["net"] - out[0]["net"], 1)
    return out


def monte_carlo(sc, B=64, seed=11, prices=None, hours=6.0):
    """Hold vs lower-power case on identical parameter draws (common random numbers)."""
    c = cf.resolve(sc); c["_resolved"] = True; pr = ec.merge(prices); rng = np.random.default_rng(seed)
    dr = dict(th_loss=np.clip(rng.normal(1.05, .08, B), .8, 1.4), th_kin=np.clip(rng.lognormal(-.05, .2, B), .4, 1.8), th_c=np.clip(rng.normal(1.0, .035, B), .85, 1.15), th_dust=rng.lognormal(0, .3, B), ni=np.clip(rng.normal(1, .12, B), .6, 1.5), co=np.clip(rng.normal(1, .2, B), .5, 1.7), li_gas=np.clip(rng.lognormal(0, .5, B), .3, 4.0))
    from control import predict
    N = int(hours * 6); res = {}; q = lambda x: [round(float(v), 2) for v in np.quantile(x, [.05, .25, .5, .75, .95])]
    from .vessel import PRESETS
    from control.optimize import limits
    lim = limits(c)
    _, _, s0 = cf.build(c)
    for name, f in (("hold", 1.0), ("reduced power", 0.82)):
        m = dict(power=np.full((B, N), c["power_kw"] * f), o2=np.full((B, N), c["o2_nm3_h"]), flux=np.full((B, N), c["flux_kg_h"]), feed=np.full((B, N), c["feed_kg_h"]), carbon=np.full((B, N), c["carbon_kg_h"]))
        eng = predict.make_engine(c, B, {k: dr[k] for k in ("th_loss", "th_kin", "th_c", "th_dust")}); eng.kin["k_li"] = eng.kin["k_li"] * dr["li_gas"]
        r = predict.rollout(eng, s0, c, m, 600.0, 60.0, 0.0)
        d = r["d_cum"]; al = d[:, E.SI["alloy_tap"]].copy(); al[:, E.MS_] += r["state"].n[:, E.MS_] - s0.n[:, E.MS_]
        el = (al @ sp.A) * sp.ME; inn = (d[:, :6].sum(1) @ sp.A) * sp.ME; kwh = (r["d_ein"][:, 0] + r["d_ein"][:, 2]) / 3600; t = c["feed_kg_h"] * hours / 1000
        rev = sum(el[:, sp.EIDX[e]] * pr["downstream_yield"][e] * pr["payable"][e] * pr["metal_inr_kg"][e] * mult for e, mult in (("Ni", dr["ni"]), ("Co", dr["co"]), ("Cu", 1.0)))
        if c["route"] in ("slag", "both"):
            sl = d[:, E.SI["slag_tap"]].copy(); sl[:, E.SS] += r["state"].n[:, E.SS] + r["state"].n[:, E.ZS] - s0.n[:, E.SS] - s0.n[:, E.ZS]; ls = pr["li_slag"]
            rev = rev + (sl @ sp.A)[:, sp.EIDX["Li"]] * 6.94 * ls["leach"] * ls["purify"] * ls["accept"] * pr["metal_inr_kg"]["Li"] * pr["payable"]["Li"]
        net = (rev - kwh * c["tariff_inr_kwh"] - r["wear"][:, -1] * pr["refractory_inr_kg"]) / t - pr["feed_inr_t"] - pr["refining_inr_t_alloy"] * 0.35
        li_s = 100 * (sl @ sp.A)[:, sp.EIDX["Li"]] * 6.94 / inn[:, sp.EIDX["Li"]] if c["route"] in ("slag", "both") else None
        res[name] = dict(li_slag=q(li_s) if li_s is not None else None, T_band=[q(r["T"][:, i]) for i in range(N)], rec_ni=q(100 * el[:, 0] / inn[:, 0]) if inn[0, 0] > 1e-6 else None, sec=q(kwh / t), net=q(net), p_T_high=round(float((r["Tmax"].max(1) > lim["T_max"]).mean()), 3), p_superheat=round(float((r["sh_min"].min(1) < lim["slag_superheat_min"]).mean()), 3), _n=net)
    dlt = res["reduced power"].pop("_n") - res["hold"].pop("_n")
    cor = {k: round(float(np.corrcoef(v, dlt)[0, 1]), 3) if np.std(dlt) > 0 else 0.0 for k, v in dr.items()}
    return dict(t_h=[round((i + 1) / 6, 3) for i in range(N)], cases=res, paired_delta_net=q(dlt), draws=B, seed=seed, correlation=cor, T_max=lim["T_max"], excludes="flux, oxygen and labour (identical in both cases)")
