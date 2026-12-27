"""Batched harness: one published case, many parameter sets at once (the engine is vectorised).

    python -m validation.identify      uses this module
"""
from __future__ import annotations
import numpy as np
from twin import config as cf, species as sp, engine as E, thermo as th
from . import literature as L, blind as X


def _prep(name):
    """Resolved config, start pools and programme of one case."""
    if name[0] == "A":
        s, cu, *_ = L.SOMM[int(name[1:])]; rate = 3.5 / (100 / 60)
        c = cf.resolve(dict(profile="LAB_LCO", preset="lab", feed_kg_h=rate, flux_kg_h=rate * s / 100, flux_cao_pct=0, flux_sio2_pct=100, flux_al2o3_pct=0, flux_mgo_pct=0, cuo_kg_h=rate * cu / 100, carbon_kg_h=0, o2_nm3_h=0, moisture_pct=0, pelletised=False, d50_um=100,
                            air_ingress_nm3_h=.05, n2_nm3_h=.05, start_c=1550, dust_base_pct=15., feed_delay_s=1, refractory="magnesia", insulation="insulating_brick", open_frac=.10, x_volatile=1.))
        return c, (dict(Cu=60., Co=30., Fe=10.), dict(SiO2=60., Al2O3=40.), 1550, .10, .10), dict(tf=100 / 60, th_=10 / 60, T=1600, dt=5., p0=9., pmax=30., kp=.006, po2=None), dict(slag=dict(SiO2=.06, Al2O3=.04), alloy=.10)
    if name[0] == "E":
        T, lime, *_ = X.EMC[name]; rate = 3.5 / 2
        c = cf.resolve(dict(profile="LAB_LCO", preset="lab", feed_kg_h=rate, flux_kg_h=rate * lime / 100, flux_cao_pct=100, flux_sio2_pct=0, flux_al2o3_pct=0, flux_mgo_pct=0, cuo_kg_h=rate * 1.175, carbon_kg_h=0, o2_nm3_h=0, moisture_pct=0, pelletised=False, d50_um=100,
                            air_ingress_nm3_h=.05, n2_nm3_h=.05, start_c=T - 50, dust_base_pct=15., feed_delay_s=1, refractory="magnesia", insulation="insulating_brick", open_frac=.10, x_volatile=1.))
        return c, (dict(Cu=60., Co=30., Fe=10.), dict(CaO=50., Al2O3=50.), T - 50, .10, .05), dict(tf=2., th_=20 / 60, T=T, dt=5., p0=9., pmax=40., kp=.006, po2=None), dict(slag=dict(CaO=.025, Al2O3=.025), alloy=.10)
    if name == "L1":
        q = X.LUC; r = q["bm"] / q["t_feed"]; fl = q["sio2"] + q["cao"] + q["al2o3"]
        c = cf.resolve(dict(profile="NMC", preset="pilot", diameter_m=.70, height_m=.9, refractory="magnesia_chrome", lining_mm=160, feed_kg_h=r, flux_kg_h=fl / q["t_feed"], flux_cao_pct=q["cao"], flux_sio2_pct=q["sio2"], flux_al2o3_pct=q["al2o3"], flux_mgo_pct=0, cuo_kg_h=q["cuo"] / q["t_feed"],
                            carbon_kg_h=0, moisture_pct=0, start_c=1500, layered=.75, metal_al=.6, metal_heel_kg=0, slag_heel_kg=0, dust_base_pct=1., x_volatile=1., n2_nm3_h=q["flue_nm3"] / (q["t_feed"] + q["t_hold"])))
        c["assay"] = dict(q["feed"]); c["o2_nm3_h"] = cf.auto_oxygen(c); c["o2_auto"] = False
        return c, (dict(Ni=34., Co=27., Cu=24.), dict(SiO2=20., CaO=30., Al2O3=50.), 1500, 2., 3.), dict(tf=q["t_feed"], th_=q["t_hold"], T=1500, dt=20., p0=60., pmax=400., kp=.02, po2=-9.), dict(slag={}, alloy=0.)
    if name == "P3":
        ls, sand, feed, *_ = X.PAT2; T = 1525; rec = 0
        o = dict(flux_kg_h=(ls * .581 + sand) / 3, flux_cao_pct=ls * .533, flux_sio2_pct=ls * .048 + sand, metal_al=.6)
    else:
        ls, sand, rec, feed, *_ = L.PAT[name[2:]]; T = 1475
        o = dict(flux_kg_h=(ls * .581 + sand) / 3 + 1e-9, flux_cao_pct=ls * .533 or 1e-9, flux_sio2_pct=(ls * .048 + sand) or 1e-9, metal_al=.9)
    c = cf.resolve(dict(profile="NMC", preset="pilot", refractory="magnesia_chrome", lining_mm=200, feed_kg_h=500 / 3, flux_al2o3_pct=0, flux_mgo_pct=0, limestone=True, carbon_kg_h=0, moisture_pct=0, start_c=T, layered=.75, metal_heel_kg=0, slag_heel_kg=0, dust_base_pct=1., x_volatile=1., **o))
    c["assay"] = dict(feed); c["o2_nm3_h"] = cf.auto_oxygen(c); c["o2_auto"] = False
    pools = (dict(L.PAT["Ex3"][5]), {**{k: v for k, v in L.PAT["Ex3"][7].items() if k in ("SiO2", "CaO", "Al2O3", "Li2O", "MnO", "MgO")}, "FeO": 3.2, "NiO": .25, "CoO": .63, "Cu2O": .67}, T, 6., rec) if rec else (dict(Ni=feed["Ni"], Co=feed["Co"], Cu=feed["Cu"]), dict(SiO2=40., CaO=40., Al2O3=20.), T, 6., 8.)
    return c, pools, dict(tf=3., th_=1., T=T, dt=20., p0=100. if name == "P3" else 150., pmax=600., kp=.02, po2=-9.), dict(slag={}, alloy=0.)


def observed(name):
    if name[0] == "A":
        s, cu, mm, ms, w = L.SOMM[int(name[1:])]; li, mn = 3.5 * .0224, 3.5 * .0075
        return dict(slag_kg=ms / 1000, metal_kg=mm / 1000, SiO2=w["SiO2"], Al2O3=w["Al2O3"], Li=w["Li"], Li_slagging=ms / 1000 * w["Li"] / li, Mn_slagging=ms / 1000 * w["Mn"] / mn, Co_slag=w["Co"], Ni_slag=w["Ni"], Cu_slag=w["Cu"])
    if name[0] == "E":
        _, _, lis, w = X.EMC[name]
        return dict(Li_slagging=X.LI_1700 if lis is None else lis, CaO=w["CaO"], Al2O3=w["Al2O3"], Li=w["Li"], Mn_in_slag=w["Mn"], Co_slag=w["Co"], Ni_slag=w["Ni"], Cu_slag=w["Cu"], F_in_slag=w["F"])
    if name == "L1":
        q = X.LUC; w = q["slag"]
        return dict(Li_slagging=q["li_slag"], Mn_to_alloy=q["mn_metal"], **{f"alloy_{k}": v for k, v in q["metal"].items()}, SiO2=w["SiO2"], CaO=w["CaO"], Al2O3=w["Al2O3"], Li=w["Li"], Mn_in_slag=w["Mn"], Co_slag=w["Co"], Ni_slag=w["Ni"], Cu_slag=w["Cu"], F_in_slag=w["F"])
    if name == "P3":
        _, _, _, ma, wa, ms, ws = X.PAT2
        return dict(alloy_kg=ma, slag_kg=ms, **{f"alloy_{k}": v for k, v in wa.items()}, alloy_P=.2, **{f"slag_{k}": v for k, v in ws.items()})
    _, _, _, _, ma, wa, ms, ws = L.PAT[name[2:]]
    return dict(alloy_kg=ma, slag_kg=ms, **{f"alloy_{k}": v for k, v in wa.items()}, **{f"slag_{k}": v for k, v in ws.items()})


def simulate(name, kins=({},), full=False):
    """Predictions of one case for a list of parameter dictionaries: {quantity: array(B)}."""
    B = len(kins); keys = sorted({k for d in kins for k in d})
    kin = {k: np.array([d.get(k, E.KIN[k]) for d in kins], float) for k in keys}
    c, pools, pr, start = _prep(name)
    par = cf.params(c); eng = E.Engine(par, B, kin); st = eng.initial(*pools, wall_soak=c["preset"] != "lab")
    ui = cf.inputs(c, B); z = {k: v * 0 for k, v in ui.items()}; I = np.full(B, pr["p0"]); dt = pr["dt"]; o0 = ui["o2_nm3_h"].copy(); lp = []
    for k in range(int(round((pr["tf"] + pr["th_"]) * 3600 / dt))):
        t = k * dt / 3600; Ts = eng.temps(st)[0] - 273.15; e = pr["T"] - Ts
        I = np.clip(I + e * pr["p0"] * 2e-5 * dt, 0, pr["pmax"]); P = np.clip(I + e * pr["p0"] * pr["kp"], 0, pr["pmax"])
        u = {a: b.copy() for a, b in (ui if t < pr["tf"] else z).items()}; u["power_kw"] = P
        if pr["po2"] is not None and k:
            la = st.last; TK = np.maximum(Ts, 900) + 273.15
            l10 = 2 * np.log10(np.maximum(la["a_coo"], 1e-9) / np.maximum(la["a_co"], 1e-6)) + 2 * th.dg_formation("CoO", TK) / (8.314 * TK * np.log(10)); lp.append(l10)
            u["o2_nm3_h"] = o0 * np.clip((1. if t < pr["tf"] else .05) + .25 * (pr["po2"] - l10), 0, 1.35)
        eng.advance(st, u, dt)
    ms = np.maximum((st.n[:, E.SS] + st.n[:, E.ZS]) * E.MWS, 0); md = np.maximum(st.n[:, E.DS] * E.MWM, 0); tot = ms.sum(-1) + md.sum(-1)
    v = np.zeros_like(st.n); v[:, E.SS] = st.n[:, E.SS] + st.n[:, E.ZS]; v[:, E.DS] = st.n[:, E.DS]
    el = np.maximum((v @ sp.A) * sp.ME, 0)
    kg = {k: ms[:, i].copy() for i, k in enumerate(sp.SLAG_SPECIES)}
    for a, b in start["slag"].items():
        kg[a] = kg[a] - b
    t2 = tot - sum(start["slag"].values()); m = np.maximum(st.n[:, E.MS_] * E.MWM, 0); mt = m.sum(-1)
    ox = {k: 100 * x / t2 for k, x in kg.items()}; ew = {e: 100 * el[:, i] / t2 for i, e in enumerate(sp.ELEMENTS)}; al = {k: 100 * m[:, i] / mt for i, k in enumerate(sp.METAL_SPECIES)}
    r = dict(slag_kg=t2, metal_kg=mt - start["alloy"], alloy_kg=mt, Li=ew["Li"], Mn_in_slag=ew["Mn"], F_in_slag=ew["F"], SiO2=ox["SiO2"], Al2O3=ox["Al2O3"], CaO=ox["CaO"], **{f"{e}_slag": ew[e] for e in ("Co", "Ni", "Cu")},
             Li_slagging=100 * el[:, sp.EIDX["Li"]] / (3.5 * .0224), Mn_slagging=100 * el[:, sp.EIDX["Mn"]] / (3.5 * .0075), **{f"alloy_{k}": x for k, x in al.items()}, **{f"slag_{k}": x for k, x in ox.items()}, **{f"slag_{e}": ew[e] for e in ("Ni", "Co", "Cu", "Fe")})
    if name == "L1":
        q = X.LUC; mn = q["bm"] * q["feed"]["Mn"] / 100
        r["Li_slagging"] = 100 * el[:, sp.EIDX["Li"]] / (q["bm"] * q["feed"]["Li"] / 100); r["Mn_to_alloy"] = 100 * m[:, sp.METAL_SPECIES.index("Mn")] / mn
    r["slag_Li2O"] = ew["Li"] * 29.88 / 13.88          # analyses report total lithium as Li2O, including LiF
    r["slag_P2O5"] = ew["P"] * 141.94 / 61.95; r["slag_MnO"] = ew["Mn"] * 70.94 / 54.94
    r["T_end"] = eng.temps(st)[0] - 273.15; r["log_pO2"] = np.mean(lp[-60:], 0) if lp else np.full(B, np.nan); r["char_kg"] = st.n[:, sp.IDX["B:C"]] * 12.011
    return (r, eng, st) if full else r


ALL = ["A1", "A2", "A3", "A4", "A5", "A6", "B-Ex3", "B-Ex4", "B-Ex5", "B-Ex6", "E1", "E2", "E3", "E4", "E5", "E6", "P3", "L1"]
BLIND2 = ["L1"]          # not available when the revision 2 constants were fixed
