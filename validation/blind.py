"""Trials that were not available when model revision bms-fp-1.0.0 was built.

  E  Sommerfeld et al., EMC 2021, "Smelting of pyrolysed lithium-ion battery black mass using a
     calcium-aluminate slag system": same 3.5 kg feed and furnace as cases A, burnt lime as the only
     flux, 1700 and 1800 C.  Six conditions, each the mean of two trials.  CuO was dosed by eye
     between 3500 and 4725 g; the value per trial is not reported, so the midpoint is used.
  P  US 12,438,209 B2, Example 3: 500 kg black mass, 40 kg limestone, 20 kg sand, 1 m furnace,
     1500-1550 C, pO2 1e-9.  The feed row is headed as oxides, but the patent's own balance only
     closes if Al, Li, Mn and P are read as elements, so they are read that way here.
  L  Lucas et al., J. Sustain. Metall. (2026), black mass campaign in a 300 L oxy-gas top-blown rotary
     converter: 128.5 kg black mass, 71 kg flux and copper oxide, 1450-1550 C.  Found after the
     revision 2 constants were fixed, so it is a blind test of BOTH revisions.  About 21 kg of the
     charge stayed in the furnace, so product masses are not compared.
  M  US 12,438,209 B2, Examples 1 and 2: 2 h tests in MgO crucibles, six slags.
"""
from __future__ import annotations
import numpy as np
from twin import config as cf, species as sp, engine as E, slag as sg
from .literature import _run, _slag_wt

EMC = {  # id: T C, lime % of black mass, Li slagging %, slag wt%
    "E1": (1700., 7., None, dict(Li=6.20, Ni=.0183, Co=.13, Cu=.67, F=2.07, Al2O3=34.00, CaO=33.15, Mn=.95)),
    "E2": (1700., 10., None, dict(Li=5.68, Ni=.0341, Co=.22, Cu=.87, F=2.18, Al2O3=33.45, CaO=34.85, Mn=.61)),
    "E3": (1700., 13., None, dict(Li=4.49, Ni=.0339, Co=.23, Cu=.68, F=1.75, Al2O3=28.30, CaO=44.55, Mn=.60)),
    "E4": (1800., 7., 40.07, dict(Li=5.56, Ni=.0293, Co=.21, Cu=.64, F=1.91, Al2O3=37.05, CaO=34.10, Mn=.42)),
    "E5": (1800., 10., 31.16, dict(Li=4.23, Ni=.0209, Co=.13, Cu=.46, F=1.51, Al2O3=33.60, CaO=42.10, Mn=.14)),
    "E6": (1800., 13., 17.45, dict(Li=2.55, Ni=.0071, Co=.06, Cu=.28, F=1.30, Al2O3=32.60, CaO=47.11, Mn=.08)),
}
LI_1700 = 43.94          # midpoint of the reported 42.95-44.93 % for the three 1700 C conditions
PAT2 = (40., 20., dict(Ni=16.5, Co=5.6, Cu=.8, Fe=.2, Al=3.0, Li=2.5, Mn=5.7, P=.1, C=48.0),
        119., dict(Ni=69.1, Co=23.2, Cu=3.3, Fe=.8, Mn=3.4), 128., dict(Ni=.1, Co=.3, Cu=.1, Fe=.2, SiO2=17.0, CaO=16.5, Al2O3=21.9, Li2O=16.5, MnO=24.2, P2O5=.9, MgO=2.3))
LUC = dict(bm=128.5, sio2=11., cao=17., al2o3=35., cuo=8., feed=dict(Al=4.6, Cu=2.5, Mn=9.5, Fe=2.7, Ni=14.2, C=26.8, Li=4.2, Co=10.8, F=2.3, S=.1), t_feed=6.6, t_hold=.78,
           flue_nm3=61 * 3.0, metal=dict(Ni=34.4, Co=26.9, Cu=23.8, Fe=8.3, Mn=5.2), slag=dict(Li=3.7, Mn=6.6, Co=.1, Ni=.1, Cu=.1, Fe=.3, F=.8, Al2O3=26.5 * 1.8895, CaO=10.1 * 1.3992, SiO2=5.8 * 2.1393),
           li_slag=69., mn_metal=45.)
MGO = [("1-1", 1500, 2.9, 3.3), ("1-2", 1500, 2.2, 3.0), ("1-3", 1650, 9.0, 1.1), ("1-4", 1650, 5.5, 1.4), ("2-1", 1500, 1.2, 9.0), ("2-2", 1500, 1.1, 15.7)]


def case_E(i, kin=None, cuo=117.5, extra=None):
    T, lime, lis, w = EMC[i]
    rate = 3.5 / 2.0
    c = cf.resolve(dict(profile="LAB_LCO", preset="lab", feed_kg_h=rate, flux_kg_h=rate * lime / 100, flux_cao_pct=100, flux_sio2_pct=0, flux_al2o3_pct=0, flux_mgo_pct=0,
                        cuo_kg_h=rate * cuo / 100, carbon_kg_h=0, o2_nm3_h=0, moisture_pct=0, pelletised=False, d50_um=100, air_ingress_nm3_h=0.05, n2_nm3_h=0.05,
                        start_c=T - 50, dust_base_pct=15.0, feed_delay_s=1, refractory="magnesia", insulation="insulating_brick", open_frac=0.10, x_volatile=1.0, **(extra or {})))
    c, eng, st = cf.build(c, kin=kin)
    st = eng.initial(dict(Cu=60., Co=30., Fe=10.), dict(CaO=50., Al2O3=50.), T - 50, 0.10, 0.05, wall_soak=False)
    st, _ = _run(c, eng, st, 2.0, 20 / 60, T, 5.0, power0=9.0, pmax=40.0, kp=0.006, ki=2e-5)
    tot, ox, el = _slag_wt(st)
    m_ca, m_al = tot * ox["CaO"] / 100 - 0.025, tot * ox["Al2O3"] / 100 - 0.025
    k = tot / (tot - 0.05); tot -= 0.05
    el = {a: b * k for a, b in el.items()}
    li_in, mn_in = 3.5 * .0224, 3.5 * .0075
    obs = dict(Li_slagging=LI_1700 if lis is None else lis, CaO=w["CaO"], Al2O3=w["Al2O3"], Li=w["Li"], Mn_in_slag=w["Mn"], Co_slag=w["Co"], Ni_slag=w["Ni"], Cu_slag=w["Cu"], F_in_slag=w["F"])
    prd = dict(Li_slagging=100 * tot * el["Li"] / 100 / li_in, CaO=100 * m_ca / tot, Al2O3=100 * m_al / tot, Li=el["Li"], Mn_in_slag=el["Mn"], Co_slag=el["Co"], Ni_slag=el["Ni"], Cu_slag=el["Cu"], F_in_slag=el["F"])
    return obs, prd, eng, st


def case_P(kin=None, extra=None):
    ls, sand, feed, ma, wa, ms, ws = PAT2
    tf = 3.0
    c = cf.resolve(dict(profile="NMC", preset="pilot", refractory="magnesia_chrome", lining_mm=200, feed_kg_h=500 / tf, flux_kg_h=(ls * .581 + sand) / tf, flux_cao_pct=ls * .533, flux_sio2_pct=ls * .048 + sand,
                        flux_al2o3_pct=0, flux_mgo_pct=0, limestone=True, carbon_kg_h=0, moisture_pct=0, start_c=1525, layered=0.75, metal_al=0.6, metal_heel_kg=0, slag_heel_kg=0, dust_base_pct=1.0, x_volatile=1.0, **(extra or {})))
    c["assay"] = dict(feed); c["o2_nm3_h"] = cf.auto_oxygen(c); c["o2_auto"] = False
    c, eng, st = cf.build(c, kin=kin)
    st = eng.initial(dict(Ni=feed["Ni"], Co=feed["Co"], Cu=feed["Cu"]), dict(SiO2=40., CaO=40., Al2O3=20.), 1525, 6.0, 8.0)
    st, lp = _run(c, eng, st, tf, 1.0, 1525, 20.0, po2=-9.0, power0=100.0, pmax=600)
    tot, ox, el = _slag_wt(st)
    m = np.maximum(st.n[0, E.MS_] * E.MWM, 0); al = {k: 100 * m[i] / m.sum() for i, k in enumerate(sp.METAL_SPECIES)}
    obs = dict(alloy_kg=ma, slag_kg=ms, **{f"alloy_{k}": v for k, v in wa.items()}, **{f"slag_{k}": v for k, v in ws.items()})
    prd = dict(alloy_kg=m.sum(), slag_kg=tot, **{f"alloy_{k}": al[k] for k in wa}, **{f"slag_{k}": (el[k] if k in ("Ni", "Co", "Cu", "Fe") else ox[k]) for k in ws}, log_pO2=lp)
    return obs, prd, eng, st


def mgo_rows():
    return [dict(slag=a, T=t, R=r, observed=o, predicted=round(float(sg.mgo_two_hour(np.array(r))), 2)) for a, t, r, o in MGO]


def run_all(kin=None, extra=None):
    out = []
    for i in EMC:
        o, p, *_ = case_E(i, kin, extra=extra); out.append(dict(id=i, source="Sommerfeld et al., EMC 2021", observed=o, predicted={k: float(v) for k, v in p.items()}))
    o, p, *_ = case_P(kin, extra); out.append(dict(id="P3", source="US 12,438,209 B2, Example 3", observed=o, predicted={k: float(v) for k, v in p.items() if v is not None}))
    return out


if __name__ == "__main__":
    for c in run_all():
        print(c["id"], " | ".join(f"{k} {o:.3g}/{c['predicted'][k]:.3g}" for k, o in c["observed"].items()))
    for r in mgo_rows(): print(r)
