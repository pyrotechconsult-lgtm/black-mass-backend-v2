"""Comparison of the reduced model with published trials.

Source data (each value transcribed from the table named):
  A  Sommerfeld et al., Metals 10, 1069 (2020), Tables 1, 3, 4: 3.5 kg pyrolysed black mass,
     80 kW DC crucible furnace, 1600 C, graphite crucible.
  B  US 11,661,638 B2, Tables 3-6: 500 kg battery charges, 1 m furnace, 200 mm chrome-magnesia,
     1450-1500 C, O2 injection at pO2 ~ 1e-9.
  C  Joubert & Kotze, JSAIMM 120 (2020) 97: slag-to-wall film and freeze lining.
  D  Holzer et al., Metals 11, 149 (2021): Li removal through the gas (different reactor, trend only).
Feeding time (B: 3 h) and off-gas/air ingress are not reported and are assumptions here.
"""
from __future__ import annotations
import numpy as np
from twin import config as cf, species as sp, engine as E, thermo as th, slag as sg

SOMM = {  # SiO2, CuO g/100 g; metal g; slag g; slag analysis
    1: (20.0, 95.0, 3462.6, 1015.6, dict(Li=5.53, Cu=.23, Co=.09, Ni=.01, SiO2=56.2, Al2O3=22.0, Mn=2.25 * .7203)),
    2: (20.0, 90.0, 3511.9, 1246.8, dict(Li=5.18, Cu=1.4, Co=1.44, Ni=.05, SiO2=53.4, Al2O3=20.2, Mn=2.23 * .7203)),
    3: (20.0, 80.0, 3080.0, 992.7, dict(Li=5.84, Cu=.39, Co=.41, Ni=.05, SiO2=49.7, Al2O3=27.1, Mn=1.69 * .7203)),
    4: (20.0, 65.0, 2958.3, 851.1, dict(Li=6.24, Cu=.40, Co=.25, Ni=.03, SiO2=46.5, Al2O3=30.2, Mn=.84 * .7203)),
    5: (10.0, 92.3, 3393.8, 742.2, dict(Li=6.77, Cu=.35, Co=.07, Ni=.01, SiO2=43.1, Al2O3=32.2, Mn=2.12 * .7203)),
    6: (10.0, 96.3, 3401.4, 714.0, dict(Li=7.40, Cu=.10, Co=.06, Ni=.01, SiO2=41.8, Al2O3=33.4, Mn=.70 * .7203)),
}
_B1 = dict(Ni=26.3, Co=7.0, Cu=12.3, Fe=3.5, Al=5.0, Li=2.0, Mn=7.0, C=15.0)
_B2 = dict(Ni=10.8, Co=11.3, Cu=11.5, Fe=0.1, Al=6.0, Li=4.4, Mn=9.9, C=25.0)
PAT = {  # limestone kg, sand kg, recycled slag kg, feed, alloy kg, alloy wt%, slag kg, slag wt%
    "Ex3": (80., 20., 0., _B1, 243., dict(Ni=54.3, Co=14.1, Cu=25.0, Fe=5.5, Mn=1.1), 189., dict(Ni=.2, Co=.5, Cu=.6, Fe=2.5, SiO2=12.7, CaO=22.8, Al2O3=25.1, Li2O=11.4, MnO=22.0, MgO=1.2)),
    "Ex4": (50., 50., 0., _B1, 241., dict(Ni=54.6, Co=14.1, Cu=25.2, Fe=5.5, Mn=.6), 220., dict(Ni=.1, Co=.4, Cu=.5, Fe=2.1, SiO2=23.7, CaO=12.3, Al2O3=21.5, Li2O=9.8, MnO=19.7, MgO=9.0)),
    "Ex5": (50., 50., 0., _B2, 164., dict(Ni=32.8, Co=32.9, Cu=33.2, Fe=.4, Mn=.8), 259., dict(Ni=.1, Co=1.2, Cu=.9, Fe=.2, SiO2=20.1, CaO=10.4, Al2O3=21.9, Li2O=18.2, MnO=23.7, MgO=2.8)),
    "Ex6": (0., 0., 189., _B1, 242., dict(Ni=54.2, Co=14.1, Cu=24.9, Fe=5.6, Mn=1.1), 308., dict(Ni=.2, Co=.5, Cu=.7, Fe=2.8, SiO2=7.8, CaO=14.0, Al2O3=30.7, Li2O=14.0, MnO=26.9, MgO=1.2)),
}
CALIBRATION = ["A1", "A3", "A4", "B-Ex3", "B-Ex4"]
HOLDOUT = ["A2", "A5", "A6", "B-Ex5", "B-Ex6"]


def _slag_wt(st):
    m = np.maximum(st.n[0, E.SS] * E.MWS + st.n[0, E.ZS] * E.MWS, 0)
    d = np.maximum(st.n[0, E.DS] * E.MWM, 0)
    el = sp.element_masses(np.concatenate([np.zeros(E.SS.start), st.n[0, E.SS] + st.n[0, E.ZS], st.n[0, E.DS], np.zeros(sp.NS - E.DS.stop)]))
    tot = m.sum() + d.sum()
    ox = {k: 100 * m[i] / tot for i, k in enumerate(sp.SLAG_SPECIES)}
    eld = {e: 100 * el[i] / tot for i, e in enumerate(sp.ELEMENTS)}
    return tot, ox, eld


def _run(c, eng, st, t_feed_h, t_hold_h, t_set, dt, po2=None, pmax=1e9, power0=10.0, kp=0.02, ki=2e-5):
    ui = cf.inputs(c); z = {k: v * 0 for k, v in ui.items()}
    I = power0; steps = int(round((t_feed_h + t_hold_h) * 3600 / dt)); lp = []
    o2_0 = ui["o2_nm3_h"].copy()
    for k in range(steps):
        t = k * dt / 3600
        Ts = eng.temps(st)[0][0] - 273.15 if k else c["start_c"]
        e = t_set - Ts
        I = float(np.clip(I + e * power0 * ki * dt, 0, pmax)); P = float(np.clip(I + e * power0 * kp, 0, pmax))
        src = ui if t < t_feed_h else z
        u = {kk: vv.copy() for kk, vv in src.items()}; u["power_kw"] = np.array([P])
        if po2 is not None and k:
            L = st.last; TK = max(Ts, 900) + 273.15
            l10 = 2 * np.log10(max(L["a_coo"][0], 1e-9) / max(L["a_co"][0], 1e-6)) + 2 * th.dg_formation("CoO", TK) / (8.314 * TK * np.log(10))
            lp.append(l10)
            u["o2_nm3_h"] = o2_0 * np.clip((1.0 if t < t_feed_h else 0.05) + 0.25 * (po2 - l10), 0, 1.35)
        eng.advance(st, u, dt)
    return st, (np.mean(lp[-60:]) if lp else None)


def case_A(i, kin=None):
    s, cu, mm, ms, w = SOMM[i]
    rate = 3.5 / (100 / 60)
    c = cf.resolve(dict(profile="LAB_LCO", preset="lab", feed_kg_h=rate, flux_kg_h=rate * s / 100, flux_cao_pct=0, flux_sio2_pct=100, flux_al2o3_pct=0, flux_mgo_pct=0,
                        cuo_kg_h=rate * cu / 100, carbon_kg_h=0, o2_nm3_h=0, moisture_pct=0, pelletised=False, d50_um=100, air_ingress_nm3_h=0.05, n2_nm3_h=0.05,
                        start_c=1550, dust_base_pct=15.0, feed_delay_s=1, refractory="magnesia", insulation="insulating_brick", open_frac=0.10, x_volatile=1.0))
    c, eng, st = cf.build(c, kin=kin)
    st = eng.initial(dict(Cu=60., Co=30., Fe=10.), dict(SiO2=60., Al2O3=40.), 1550, 0.10, 0.10, wall_soak=False)
    st, _ = _run(c, eng, st, 100 / 60, 10 / 60, 1600, 5.0, power0=9.0, pmax=30.0, kp=0.006, ki=2e-5)
    tot, ox, el = _slag_wt(st)
    # take the 0.10 kg slag and 0.10 kg alloy starter pools back out of the reported products
    m_si, m_al = tot * ox["SiO2"] / 100 - 0.06, tot * ox["Al2O3"] / 100 - 0.04
    k = tot / (tot - 0.10); tot -= 0.10
    ox = {a: b * k for a, b in ox.items()}; el = {a: b * k for a, b in el.items()}
    ox["SiO2"], ox["Al2O3"] = 100 * m_si / tot, 100 * m_al / tot
    metal = (st.n[0, E.MS_] * E.MWM).sum() - 0.10
    li_in = 3.5 * .0224; mn_in = 3.5 * .0075
    obs = dict(slag_kg=ms / 1000, metal_kg=mm / 1000, SiO2=w["SiO2"], Al2O3=w["Al2O3"], Li=w["Li"], Li_slagging=100 * ms / 1000 * w["Li"] / 100 / li_in,
               Mn_slagging=100 * ms / 1000 * w["Mn"] / 100 / mn_in, Co_slag=w["Co"], Ni_slag=w["Ni"], Cu_slag=w["Cu"])
    prd = dict(slag_kg=tot, metal_kg=metal, SiO2=ox["SiO2"], Al2O3=ox["Al2O3"], Li=el["Li"], Li_slagging=100 * tot * el["Li"] / 100 / li_in,
               Mn_slagging=100 * tot * el["Mn"] / 100 / mn_in, Co_slag=el["Co"], Ni_slag=el["Ni"], Cu_slag=el["Cu"])
    return obs, prd, eng, st


def case_B(name, kin=None):
    ls, sand, rec, feed, ma, wa, ms, ws = PAT[name]
    tf = 3.0; rate = 500 / tf
    flux = (ls * .533 + ls * .048 + sand) / tf + 1e-9
    c = cf.resolve(dict(profile="NMC", preset="pilot", refractory="magnesia_chrome", lining_mm=200, feed_kg_h=rate, flux_kg_h=flux,
                        flux_cao_pct=ls * .533 or 1e-9, flux_sio2_pct=(ls * .048 + sand) or 1e-9, flux_al2o3_pct=0, flux_mgo_pct=0, limestone=True, carbon_kg_h=0, moisture_pct=0,
                        start_c=1475, layered=0.75, metal_al=0.9, metal_heel_kg=0, slag_heel_kg=0, dust_base_pct=1.0, x_volatile=1.0))
    c["assay"] = dict(feed); c["o2_nm3_h"] = cf.auto_oxygen(c) * 1.0; c["o2_auto"] = False
    c, eng, st = cf.build(c, kin=kin)
    if rec:
        st = eng.initial({k: v for k, v in PAT["Ex3"][5].items()}, {**{k: v for k, v in PAT["Ex3"][7].items() if k in ("SiO2", "CaO", "Al2O3", "Li2O", "MnO", "MgO")}, "FeO": 3.2, "NiO": .25, "CoO": .63, "Cu2O": .67}, 1475, 6.0, rec)
    else:
        st = eng.initial(dict(Ni=feed["Ni"], Co=feed["Co"], Cu=feed["Cu"]), dict(SiO2=40., CaO=40., Al2O3=20.), 1475, 6.0, 8.0)
    st, lp = _run(c, eng, st, tf, 1.0, 1475, 20.0, po2=-9.0, power0=150.0, pmax=600)
    tot, ox, el = _slag_wt(st)
    m = np.maximum(st.n[0, E.MS_] * E.MWM, 0); al = {k: 100 * m[i] / m.sum() for i, k in enumerate(sp.METAL_SPECIES)}
    obs = dict(alloy_kg=ma, slag_kg=ms, **{f"alloy_{k}": v for k, v in wa.items()}, **{f"slag_{k}": v for k, v in ws.items()})
    prd = dict(alloy_kg=m.sum(), slag_kg=tot, **{f"alloy_{k}": al[k] for k in wa},
               **{f"slag_{k}": (el[k] if k in ("Ni", "Co", "Cu", "Fe") else ox[k]) for k in ws})
    prd["log_pO2"] = lp
    return obs, prd, eng, st


def film_checks():
    """C: natural-convection film with Nu = 0.18 Ra^(1/3) against Joubert & Kotze."""
    def h(mu, k, dT, rho=3850., cp=1012., beta=1e-4):
        return 0.18 * k * (9.81 * beta * dT * rho ** 2 * cp / (mu * k)) ** (1 / 3)
    base = h(.7, 1., 107.); q = base * 107.
    ext = h(.03, 5., 187.)
    freeze = 3.0 * (1563 - 80.) / q * 1000
    return [dict(quantity="Freeze lining at base case, mm", observed=166.0, predicted=round(freeze, 1), note="copper face taken as 80 C"),
            dict(quantity="Film coefficient, extreme case, W/m2K", observed=2356.0, predicted=round(ext, 0), note="mu 0.03 Pa s, k 5 W/mK"),
            dict(quantity="Hot-face flux, extreme case, kW/m2", observed=441.0, predicted=round(ext * 187 / 1000, 0), note="superheat 187 K"),
            dict(quantity="Freeze lining, superheat 77 K, mm", observed=260.0, predicted=round(3.0 * 1483 / (h(.7, 1., 77.) * 77.) * 1000, 0), note="30 C lower bath"),
            dict(quantity="Freeze lining, superheat 137 K, mm", observed=119.0, predicted=round(3.0 * 1483 / (h(.7, 1., 137.) * 137.) * 1000, 0), note="30 C hotter bath")]


def mgo_checks():
    rows = [("1-1", 2.8, 2.5), ("1-2", 2.0, 2.3), ("1-3", 3.1, 1.9), ("1-4", 2.9, 1.1), ("1-5", 3.5, .9), ("1-6", 4.3, 1.4), ("1-7", 8.8, 3.9), ("2-1", .7, 11.6), ("2-2", 1.0, 13.2), ("2-3", 1.1, 8.7)]
    return [dict(slag=a, R=b, observed=c, predicted=round(float(sg.mgo_two_hour(np.array(b))), 2)) for a, b, c in rows]


def run_all(kin=None):
    out = []
    for i in SOMM:
        o, p, *_ = case_A(i, kin); out.append(dict(id=f"A{i}", source="Metals 10, 1069 (2020)", role="calibration" if f"A{i}" in CALIBRATION else "hold-out", observed=o, predicted={k: float(v) for k, v in p.items() if v is not None}))
    for n in PAT:
        o, p, *_ = case_B(n, kin); out.append(dict(id=f"B-{n}", source="US 11,661,638 B2", role="calibration" if f"B-{n}" in CALIBRATION else "hold-out", observed=o, predicted={k: float(v) for k, v in p.items() if v is not None}))
    return out
