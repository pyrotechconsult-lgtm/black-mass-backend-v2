"""Campaign runner: regulatory layer, tap schedule, recording, ledgers and KPIs."""
from __future__ import annotations
import math
import numpy as np
from . import species as sp, engine as E, reactions as rx, thermo as th, slag as sg, vessel as vs, offgas, economics as ec, config as cf, evidence as ev
from .version import MODEL_REVISION, STATUS_BANNER

J = sp.IDX
KEY_EL = ["Ni", "Co", "Cu", "Li", "Mn", "Fe", "P", "C", "F"]
OXL = ["SiO2", "CaO", "Al2O3", "MnO", "Li2O", "MgO", "FeO", "NiO", "CoO", "Cu2O", "P2O5", "LiF", "Li2S", "X"]


def f(x, n=5):
    x = float(np.asarray(x).ravel()[0])
    return round(x, n) if math.isfinite(x) else None


def arc_electrics(p_kw, ftype, d_m):
    """Indicative arc electrics: V from an assumed operating voltage band, I = P/V."""
    if ftype == "induction" or p_kw <= 0:
        return 0.0, 0.0
    v = 95 + 85 * math.sqrt(max(p_kw, 1) / 1500.0)
    pf = 1.0 if ftype == "dc_arc" else 0.85 * math.sqrt(3)
    return v, p_kw / (v * pf)


def snapshot(eng, s, c, u, k_el=None):
    """One time-series record in engineering units (furnace index 0)."""
    L = s.last; n = s.n[0]
    Ts, Tm, Tb, Tg = (f(x) - 273.15 for x in eng.temps(s))
    mM = n[E.MS_] * E.MWM; mS = n[E.SS] * E.MWS; mD = n[E.DS] * E.MWM
    zm, zs, _ = vs.levels(mM.sum(), mS.sum(), mD.sum(), L["rho"][0], eng.p["d"][0])
    og = L["og"][0]; tot = max(og.sum(), 1e-15); g = {k: og[i] for i, k in enumerate(sp.GAS_SPECIES)}
    dry = max(tot - g["H2O"], 1e-15)
    TK = max(Ts, 900) + 273.15
    lpo2 = 2 * math.log10(max(f(L["a_coo"]), 1e-9) / max(f(L["a_co"]), 1e-6)) + 2 * float(th.dg_formation("CoO", TK)) / (8.314 * TK * math.log(10)) if L["a_co"][0] > 1e-5 else None
    lpo2f = 2 * math.log10(max(f(L["a_feo"]), 1e-9) / max(f(L["a_fe"]), 1e-7)) + 2 * float(th.dg_formation("FeO", TK)) / (8.314 * TK * math.log(10))
    P = f(L["P"]); v, i = arc_electrics(P, c["furnace_type"], c["diameter_m"])
    ug = tot * sp.R_PA * TK / sp.P_STD / eng.A_bath[0]
    fi = float(sg.foam_index(L["mu"][0], L["rho"][0])); foam = min(fi * ug, 0.6)
    w = L["w"]
    r = dict(t_h=round(s.t / 3600, 5), power_kw=P, feed_kg_h=f(u["_feed"]), flux_kg_h=f(u["_flux"]), carbon_kg_h=f(u["_carbon"]), o2_nm3_h=f(L["o2"], 3),
             T_slag=round(Ts, 2), T_metal=round(Tm, 2), T_bed=round(Tb, 2), T_gas=round(Tg, 2), T_liq=f(L["liq"], 2), superheat=round(Ts - f(L["liq"]), 2),
             m_alloy=f(mM.sum(), 2), m_slag=f(mS.sum(), 2), m_drop=f(mD.sum(), 3), m_bed=f(L["m_bed"], 2), m_char=f(n[J["B:C"]] * 12.011, 3),
             z_metal=round(float(zm), 4), z_slag=round(float(zs), 4), foam_m=round(foam, 4), cover=f(L["cov"], 4),
             mu=f(L["mu"], 4), rho_slag=f(L["rho"], 1), solid_frac=f(L["fs"], 4), sigma_slag=f(sg.conductivity({k: v_[0] for k, v_ in w.items()}, Ts), 1), foam_index=round(fi, 4),
             R_index=f(L["R"], 4), basicity=f(sg.basicity(w), 4), log_pO2=None if lpo2 is None else round(lpo2, 3), log_pO2_Fe=round(lpo2f, 3), a_li2o=float(f"{L['aLi'][0]:.4g}"),
             freeze_mm=f(L["dz"] * 1000, 2), lining_mm=f(s.tw * 1000, 3), wear_kg_h=f(L["wear"], 4), h_wall=f(L["hw"] * 1000, 1), v_settle_mm_s=f(L["v_set"] * 1000, 4), d_drop_um=f(L["d_eff"], 1),
             T_shell=f(s.Tw[0, 0, -1] - 273.15, 2), T_hot=f(s.Tw[0, 0, 0] - 273.15, 2), T_roof=f(s.Tw[0, 2, 0] - 273.15, 2), T_hearth=f(s.Tw[0, 1, 0] - 273.15, 2),
             q_side=f(L["q_cool"][0, 0], 2), q_hearth=f(L["q_cool"][0, 1], 2), q_roof=f(L["q_cool"][0, 2], 2), q_open=f(L["q_open"], 2),
             q_el_loss=round(P - f(L["Pb"]), 2), arc_v=round(v, 1), arc_ka=round(i, 3),
             gas_nm3_h=round(tot * 3600 * 22.414, 2), CO=round(100 * g["CO"] / dry, 3), CO2=round(100 * g["CO2"] / dry, 3), H2=round(100 * g["H2"] / dry, 3), N2=round(100 * g["N2"] / dry, 3), O2=round(100 * g["O2"] / dry, 3),
             H2O_wet=round(100 * g["H2O"] / tot, 3), HF_kg_h=round(g["HF"] * 3600 * 20.006, 4), Li_vap_kg_h=round((g["Li"] + g["LiF"] + g["LiCl"]) * 3600 * 6.94, 4), dust_kg_h=f(L["dust_kg_h"], 3),
             draft_pa=round(-15 + 25 * (tot * 3600 * 22.414 / max(c["feed_kg_h"], 1) / 0.6) ** 2 * 0.2, 2))
    ma_ = {k: 100 * mM[i_] / max(mM.sum(), 1e-9) for i_, k in enumerate(sp.METAL_SPECIES)}
    r["T_liq_alloy"] = f(sg.alloy_liquidus_c(ma_), 2); r["superheat_alloy"] = round(Tm - r["T_liq_alloy"], 2)
    ms = max(mS.sum() + mD.sum(), 1e-9)
    for i_, k in enumerate(sp.SLAG_SPECIES):
        r["s_" + k] = round(100 * mS[i_] / ms, 4)
    r["s_drop"] = round(100 * mD.sum() / ms, 4)
    mt = max(mM.sum(), 1e-9)
    for i_, k in enumerate(sp.METAL_SPECIES):
        r["m_" + k] = round(100 * mM[i_] / mt, 4)
    es = sp.element_masses(np.where((np.arange(sp.NS) >= E.SS.start) & (np.arange(sp.NS) < E.DS.stop), n, 0))
    for e in ("Ni", "Co", "Cu", "Fe", "Mn", "Li", "P"):
        r["L_" + e] = round(float((100 * es[sp.EIDX[e]] / ms) / max(r.get("m_" + e, 0.0), 1e-4)), 5) if e != "Li" else None
    # cumulative recovery to alloy (tapped + stock change) over input
    inp = sp.element_masses(s.cum[0, :6].sum(0)); al = sp.element_masses(s.cum[0, E.SI["alloy_tap"]] + _mask(n, E.MS_) - _mask(s.n0[0], E.MS_))
    for e in ("Ni", "Co", "Cu", "Fe", "Mn"):
        q = inp[sp.EIDX[e]]
        r["rec_" + e] = round(100 * al[sp.EIDX[e]] / q, 3) if q > 1e-6 else None
    li_in = inp[sp.EIDX["Li"]]
    sl = sp.element_masses(s.cum[0, E.SI["slag_tap"]] + _mask(n, slice(E.SS.start, E.DS.stop)) + _mask(n, E.ZS) - _mask(s.n0[0], slice(E.SS.start, E.DS.stop)))
    r["rec_Li_slag"] = round(100 * sl[sp.EIDX["Li"]] / li_in, 3) if li_in > 1e-6 else None
    fu = sp.element_masses(s.cum[0, E.SI["offgas"]] + s.cum[0, E.SI["mech_dust"]])
    r["rec_Li_gas"] = round(100 * fu[sp.EIDX["Li"]] / li_in, 3) if li_in > 1e-6 else None
    dryfeed = (s.cum[0, E.SI["feed"], E.BS] * E.MWB).sum() - s.cum[0, E.SI["feed"], J["B:H2O"]] * 18.015
    r["feed_cum"] = round(float(dryfeed), 2); r["kwh_cum"] = round(float((s.ein[0, 0] + s.ein[0, 2]) / 3600), 2)
    r["sec"] = round(r["kwh_cum"] / (dryfeed / 1000), 1) if dryfeed > 5 else None
    r["alloy_tapped"] = f(s.tap_m, 2); r["slag_tapped"] = f(s.tap_s, 2)
    xr = L["xi1"][0] + L["xi2"][0]
    r["mass_res"] = float(f"{np.abs(eng.mass_residual(s)).max():.3g}"); r["heat_res"] = float(f"{abs(f(eng.energy_residual(s), 9)):.3g}")
    r["_rates"] = [float(f"{x / L['dt'] * 3600:.4g}") for x in xr]
    return r


def _mask(n, sl):
    v = np.zeros_like(n); v[sl] = n[sl]
    return v


class PowerPI:
    """Simple tuned baseline: PI on bath temperature with rate and range limits."""

    def __init__(self, target, p0, pmin, pmax, ramp_kw_min):
        self.t, self.i, self.p, self.lo, self.hi, self.r = target, p0, p0, pmin, pmax, ramp_kw_min
        self.kp = p0 / 220.0; self.ti = 2400.0

    def __call__(self, T, dt):
        e = self.t - T
        self.i = float(np.clip(self.i + self.kp * e * dt / self.ti, self.lo, self.hi))
        p = float(np.clip(self.i + self.kp * e, self.lo, self.hi)); m = self.r * dt / 60
        self.p = float(np.clip(p, self.p - m, self.p + m))
        return self.p


def run(sc: dict, controller=None, record_s=120.0, overrides=None, prices=None, observer=None):
    """Simulate a campaign.  controller(k, t_h, eng, state, u, c) may return a dict of new set-points."""
    c, eng, s = cf.build(dict(sc), overrides=overrides)
    pr = ec.merge(prices)
    if c["fault"] == "low_payability":
        pr["payable"] = {k: v * 0.7 for k, v in pr["payable"].items()}
    dt = c["dt_s"]; steps = int(round(c["duration_h"] * 3600 / dt)); rec = max(int(round(record_s / dt)), 1)
    pmax = vs.PRESETS[c["preset"]]["p_max"] * (0.7 if c["fault"] == "power_limit" else 1.0)
    set_ = dict(power=min(c["power_kw"], pmax), feed=c["feed_kg_h"], flux=c["flux_kg_h"], carbon=c["carbon_kg_h"], o2=c["o2_nm3_h"])
    pi = PowerPI(c["target_c"], set_["power"], 0.25 * c["power_kw"], pmax, 0.04 * pmax) if c["control"] == "pi" else None

    def mk():
        u = cf.inputs(c, 1, feed=set_["feed"], power=set_["power"], flux=set_["flux"], carbon=set_["carbon"], o2=set_["o2"])
        u["_feed"], u["_flux"], u["_carbon"] = np.array([set_["feed"]]), np.array([set_["flux"]]), np.array([set_["carbon"]])
        return u
    u = mk()
    series, events, walls, taps = [], [], [], []
    peak = set_["power"]; cs = lambda h: int(round(h * 3600 / dt))
    nm, ns = cs(c["metal_tap_h"]), cs(c["slag_tap_h"])
    for k in range(steps):
        if controller is not None:
            new = controller(k, k * dt / 3600, eng, s, dict(set_), c)
            if new:
                set_.update(new); u = mk()
        if pi is not None and k % 2 == 0 and k:
            set_["power"] = pi(f(eng.temps(s)[0]) - 273.15, 2 * dt); u["power_kw"] = np.array([set_["power"]])
        peak = max(peak, set_["power"])
        eng.advance(s, u, dt)
        kk = k + 1
        if kk % ns == 0 and c["preset"] != "lab":
            taps.append(_tap(eng, s, "slag", len(taps) + 1))
        if kk % nm == 0 and c["preset"] != "lab":
            taps.append(_tap(eng, s, "metal", len(taps) + 1))
        if observer is not None:
            observer(kk, eng, s, u, set_, c)
        if kk % rec == 0 or kk == 1:
            series.append(snapshot(eng, s, c, u)); walls.append([[round(float(x) - 273.15, 1) for x in w] for w in s.Tw[0]])
    return dict(cfg=c, eng=eng, state=s, series=series, walls=walls, taps=taps, prices=pr, peak=peak, u=u)


def _tap(eng, s, which, idx):
    T = f(eng.temps(s)[0 if which == "slag" else 1]) - 273.15
    kg, out = eng.tap(s, which, True)
    o = out[0]
    if which == "metal":
        m = o * E.MWM; comp = {k: round(100 * m[i] / max(m.sum(), 1e-9), 4) for i, k in enumerate(sp.METAL_SPECIES)}
    else:
        m = o * sp.MW[E.SS.start:E.DS.stop]; ns = len(sp.SLAG_SPECIES)
        comp = {k: round(100 * m[i] / max(m.sum(), 1e-9), 4) for i, k in enumerate(sp.SLAG_SPECIES)}
        comp["droplets"] = round(100 * m[ns:].sum() / max(m.sum(), 1e-9), 4)
    return dict(id=f"TAP-{idx:03d}-{which[0].upper()}", t_h=round(s.t / 3600, 4), kind=which, kg=f(kg, 2), T_c=round(T, 1), comp=comp)


def ladder(last):
    """Oxygen potential of the bath beside the M/MO couples at unit activity, log10 atm."""
    T = last["T_slag"] + 273.15; g = lambda ox: round(float(np.log10(th.po2_from_couple(ox, 1.0, 1.0, T))), 2)
    return dict(T_c=last["T_slag"], couples={k: g(k) for k in ("Cu2O", "NiO", "CoO", "FeO", "MnO", "SiO2")}, C_CO=round(float(np.log10(th.po2_c_co(T))), 2), bath_Co=last["log_pO2"], bath_Fe=last["log_pO2_Fe"], window=[-12.0, -7.0])


def _wt(d):
    t = sum(d.values())
    return {k: round(100 * v / t, 4) for k, v in sorted(d.items(), key=lambda z: -z[1]) if v / max(t, 1e-12) > 1e-6} if t > 0 else {}


def summarise(R: dict) -> dict:
    """Streams, element-by-stream matrix, heat ledger, products, economics and KPIs."""
    c, eng, s, pr = R["cfg"], R["eng"], R["state"], R["prices"]
    cum = s.cum[0]; n = s.n[0]; n0 = s.n0[0]; hours = s.t / 3600
    names = E.STREAMS_IN + E.STREAMS_OUT
    gas_i = E.SI["offgas"]; du_i = E.SI["mech_dust"]
    T = offgas.train(cum[gas_i, E.GS], cum[du_i, E.BS], available=c["fault"] != "gas_train_outage")
    streams = {}
    for nm in names:
        v = cum[E.SI[nm]]; m = v * sp.MW
        by = {}
        for j in np.where(m > 1e-9)[0]:
            k = sp.NAMES[j].split(":")[1]; by[k] = by.get(k, 0) + float(m[j])
        streams[nm] = dict(kg=round(float(m.sum()), 4), kg_h=round(float(m.sum()) / hours, 4), direction="in" if nm in E.STREAMS_IN else "out", species_kg={k: round(x, 4) for k, x in by.items()}, wt=_wt(by),
                           elements={e: round(float(x), 5) for e, x in zip(sp.ELEMENTS, sp.element_masses(v))})
    inv = {"alloy stock": (E.MS_,), "slag + droplets": (slice(E.SS.start, E.DS.stop),), "freeze lining": (E.ZS,), "charge bed": (E.BS,), "freeboard gas": (E.GS,)}
    nq = np.zeros(sp.NS); nq[E.BS] = s.q[0].sum(0)
    inventory = {k: dict(start={e: round(float(x), 5) for e, x in zip(sp.ELEMENTS, sp.element_masses(_mask(n0, a[0])))}, end={e: round(float(x), 5) for e, x in zip(sp.ELEMENTS, sp.element_masses(_mask(n, a[0])))}) for k, a in inv.items()}
    inventory["feeder"] = dict(start={e: 0.0 for e in sp.ELEMENTS}, end={e: round(float(x), 5) for e, x in zip(sp.ELEMENTS, sp.element_masses(nq))})
    res = eng.mass_residual(s)[0]
    inp = sp.element_masses(cum[:6].sum(0))
    matrix = []
    dl = {}
    for e in sp.ELEMENTS:
        i = sp.EIDX[e]; d_al = inventory["alloy stock"]["end"][e] - inventory["alloy stock"]["start"][e]
        d_sl = sum(inventory[k]["end"][e] - inventory[k]["start"][e] for k in ("slag + droplets", "freeze lining"))
        d_ot = sum(inventory[k]["end"][e] - inventory[k]["start"][e] for k in ("charge bed", "freeboard gas", "feeder"))
        row = dict(element=e, **{nm: streams[nm]["elements"][e] for nm in names}, d_alloy=round(d_al, 5), d_slag=round(d_sl, 5), d_other=round(d_ot, 5), residual=float(f"{res[i]:.3g}"),
                   closure=float(f"{abs(res[i]) / max(inp[i], 1e-3):.3g}"))
        matrix.append(row)
        if inp[i] > 1e-6:
            q = inp[i]
            dl[e] = dict(alloy=round(100 * (row["alloy_tap"] + d_al) / q, 3), slag=round(100 * (row["slag_tap"] + d_sl) / q, 3), gas=round(100 * row["offgas"] / q, 3), dust=round(100 * row["mech_dust"] / q, 3), hold=round(100 * d_ot / q, 3), input_kg=round(float(q), 4))
    al = streams["alloy_tap"]; sl = streams["slag_tap"]
    # products adjusted for stock change so that heel drawdown never counts as production
    alloy_el = {e: al["elements"][e] + inventory["alloy stock"]["end"][e] - inventory["alloy stock"]["start"][e] for e in ("Ni", "Co", "Cu", "Fe", "Mn", "P", "Si", "C", "S")}
    alloy_kg = float((cum[E.SI["alloy_tap"]] * sp.MW).sum() + ((n - n0)[E.MS_] * E.MWM).sum())
    slag_kg = float((cum[E.SI["slag_tap"]] * sp.MW).sum() + ((n - n0)[E.SS.start:E.ZS.stop] * sp.MW[E.SS.start:E.ZS.stop]).sum() - ((n - n0)[E.MS_] * E.MWM).sum())
    li_sl = sl["elements"]["Li"] + sum(inventory[k]["end"]["Li"] - inventory[k]["start"]["Li"] for k in ("slag + droplets", "freeze lining"))
    dry = streams["feed"]["kg"] - streams["feed"]["species_kg"].get("H2O", 0.0)
    kwh = float((s.ein[0, 0] + s.ein[0, 2]) / 3600)
    dust_kg = sum(T["collected"].values())
    q = dict(alloy_el=alloy_el, alloy_kg=alloy_kg, alloy_wt=al["wt"] or _wt({k: v for k, v in alloy_el.items() if v > 0}), li_slag=max(li_sl, 0), li_dust=T["li_collected"], slag_kg=slag_kg, dust_kg=dust_kg, feed_dry_kg=dry, kwh=kwh,
             kw_peak=R["peak"], hours=hours, flux_kg=streams["flux"]["kg"] - streams["flux"]["species_kg"].get("CuO", 0), carbon_kg=streams["carbon"]["kg"], cuo_kg=streams["flux"]["species_kg"].get("CuO", 0),
             o2_nm3=(cum[E.SI["gas_in"], J["G:O2"]]) * 22.414 - 0.21 * c["air_ingress_nm3_h"] * hours, n2_nm3=c["n2_nm3_h"] * hours, electrode_kg=streams["electrode"]["kg"], refractory_kg=float(s.wear_kg[0]),
             cooling_kwh=float(s.eout[0, 3:6].sum() + s.eout[0, 7]) / 3600, lime_kg=T["lime_kg"], direct_co2_kg=T["direct_co2_kg"],
             li_pre=c["pre"]["li_kg"] * dry, c_removed=c["pre"]["c_kg"] * dry, purchased_kg=c["pre"]["purchased_kg"] * dry)
    eco = ec.ledger(q, c["route"], c["tariff_inr_kwh"], pr)
    # heat ledger, kWh.  Formation-enthalpy stream values are regrouped as sensible + reaction duty
    k = 1 / 3600.0
    eo = s.eout[0] * k; ei = s.ein[0] * k
    form = {nm: float((cum[E.SI[nm]] * sp.HF).sum()) * k for nm in names}
    sens_metal = eo[2] - form["alloy_tap"]; sens_slag = eo[6] - form["slag_tap"]; sens_gas = eo[1] - form["offgas"]; sens_dust = eo[0] - form["mech_dust"]
    acc = float((eng._energy(s)[0] - s.E0[0])) * k
    form_in = sum(form[x] for x in E.STREAMS_IN); form_out = sum(form[x] for x in E.STREAMS_OUT)
    sens_in = ei[1] + ei[3] - (form["feed"] + form["flux"] + form["carbon"] + form["refractory"])
    chem = form_out - form_in                                      # reaction + fusion duty leaving in products
    duty = {}
    for i, gname in enumerate(rx.GROUP):
        duty[gname] = duty.get(gname, 0.0) + float(s.xi[0, i]) * rx.DH298[i] * 1000 * k
    fusion = chem - sum(duty.values())
    heat = dict(inputs=dict(electric_to_furnace=round(float(ei[0]), 2), sensible_feed=round(float(sens_in), 3)),
                outputs=dict(reaction_and_fusion=round(chem, 2), alloy_sensible=round(sens_metal, 2), slag_sensible=round(sens_slag, 2), offgas_sensible=round(sens_gas, 2), dust_sensible=round(sens_dust, 2),
                             sidewall_cooling=round(float(eo[3]), 2), hearth_cooling=round(float(eo[4]), 2), roof_cooling=round(float(eo[5]), 2), openings_and_ports=round(float(eo[7]), 2), stored=round(acc, 2)),
                reaction_duty={**{a: round(b, 2) for a, b in duty.items()}, "fusion and mixing": round(fusion, 2)}, electrical_loss=round(float(ei[2]), 2), meter=round(kwh, 2), offgas_chemical=round(T["chem_kwh"], 2), offgas_recoverable=round(0.55 * (T["chem_kwh"] + sens_gas), 2))
    heat["residual"] = float(f"{sum(heat['inputs'].values()) - sum(heat['outputs'].values()):.3g}")
    heat["residual_exact_kj"] = float(f"{eng.energy_residual(s)[0]:.3g}")
    tgt = alloy_el["Ni"] + alloy_el["Co"] + alloy_el["Cu"]
    last = R["series"][-1]; Ts = [r["T_slag"] for r in R["series"]]
    kpi = dict(dry_feed_t=round(dry / 1000, 4), throughput_t_h=round(dry / 1000 / hours, 4), alloy_kg=round(alloy_kg, 2), slag_kg=round(slag_kg, 2), dust_kg=round(dust_kg, 2),
               sec_kwh_t=round(kwh / (dry / 1000), 2) if dry > 1 else None, sec_kwh_t_alloy=round(kwh / (alloy_kg / 1000), 2) if alloy_kg > 1 else None, sec_kwh_kg_target=round(kwh / tgt, 4) if tgt > 1e-3 else None,
               rec={e: (dl[e]["alloy"] if e in dl and c["assay"].get(e, 0) > 0.05 else None) for e in ("Ni", "Co", "Cu")}, li_to_slag=dl.get("Li", {}).get("slag"), li_to_gas=round(dl["Li"]["gas"] + dl["Li"]["dust"], 3) if "Li" in dl else None,
               li_saleable_pct=round(100 * eco["li_saleable_kg"] / (inp[sp.EIDX["Li"]] + q["li_pre"]), 3) if inp[sp.EIDX["Li"]] > 1e-6 else None, T_mean=round(float(np.mean(Ts)), 2), T_end=last["T_slag"], T_dev=round(float(np.mean(np.abs(np.array(Ts) - c["target_c"]))), 2),
               refractory_kg=round(float(s.wear_kg[0]), 3), lining_left_mm=round(float(s.tw[0]) * 1000, 2), electrode_kg_t=round(streams["electrode"]["kg"] / (dry / 1000), 3) if dry > 1 else None, co2_direct_kg_t=round(T["direct_co2_kg"] / (dry / 1000), 2) if dry > 1 else None,
               co2_power_kg_t=round(kwh * pr["grid_kgco2_kwh"] / (dry / 1000), 2) if dry > 1 else None, net_inr_t=eco["net_per_t"], stored_kwh=round(acc, 2), mass_closure=float(f"{max(r['closure'] for r in matrix):.3g}"), heat_closure=float(f"{abs(eng.energy_residual(s)[0]) / max(s.ein[0, 0], 1):.3g}"))
    limits = []
    if alloy_el["Cu"] > 0 and 25 < al["wt"].get("Cu", 0) < 85 and (al["wt"].get("Co", 0) + al["wt"].get("Fe", 0)) > 15:
        limits.append("Cu with Co/Fe above 15%: two immiscible metallic liquids are plausible (Metals 10,1069). The model carries one alloy phase.")
    if c["chem"] in ("LFP", "MIXED"):
        limits.append("Phosphate-bearing feed: phosphorus partition is an apparent fit, screening only.")
    limits += ["Reduced thermochemistry; no licensed equilibrium database is connected.", "Kinetic constants identified on open literature, not on a site furnace.", "Lithium held in slag near 1,500 °C is probably overstated: a blind check against a 300 L converter gave 88% against 69% measured.", "Mn in alloy depends strongly on bath oxygen potential between 1e-9 and 1e-12 atm. Measure it before using the Mn split."]
    two = ev.two_alloys(al["wt"] or _wt({k: v for k, v in alloy_el.items() if v > 0}))
    fin = {k2[2:]: last[k2] for k2 in last if k2.startswith("s_")}
    out = dict(streams=streams, inventory=inventory, matrix=matrix, distribution=dl, heat=heat, gas_train={k2: ({a: round(b, 4) for a, b in v.items() if b > 1e-9} if isinstance(v, dict) else round(v, 4)) for k2, v in T.items()},
                products=dict(alloy=dict(kg=al["kg"], wt=al["wt"]), slag=dict(kg=sl["kg"], wt=sl["wt"]), dust=dict(kg=round(dust_kg, 3), wt=_wt(T["collected"])), final_bath_slag=fin, final_bath_alloy={k2[2:]: last[k2] for k2 in last if k2.startswith("m_") and k2[2:] in sp.METAL_SPECIES}),
                economics=eco, quantities={a: (b if not isinstance(b, dict) else b) for a, b in q.items()}, kpi=kpi, taps=R["taps"], limitations=limits, slag_window=sg.window_checks({k2: np.array([last["s_" + k2]]) for k2 in sg.OX}), two_alloys=two, ladder=ladder(last))
    out["targets"] = ev.targets(dl, kpi["li_saleable_pct"], pr, c["li_pre_pct"], c["route"]); out["benchmarks"] = ev.benchmarks(out, c, last, R["series"])
    return out
