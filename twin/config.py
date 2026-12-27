"""Scenario resolution: request fields -> engine parameters, input streams, initial heel."""
from __future__ import annotations
import copy
import numpy as np
from . import species as sp, assay as asy, vessel as vs, slag as sg
from .engine import Engine, NB

DEFAULTS = dict(
    profile="NMC", assay=None, layered=None, metal_al=None, moisture_pct=0.3, feed_kg_h=1000.0, power_kw=1250.0, target_c=1500.0,
    tariff_inr_kwh=8.0, flux_kg_h=110.0, flux_cao_pct=55.0, flux_sio2_pct=40.0, flux_al2o3_pct=0.0, flux_mgo_pct=5.0, limestone=False,
    carbon_kg_h=15.0, o2_nm3_h=None, cuo_kg_h=0.0, hybrid=True, route="slag", fault="none", preset="demo", furnace_type="dc_arc",
    duration_h=8.0, seed=7, control="hold", dt_s=30.0,
    diameter_m=None, height_m=None, lining_mm=None, insulation_mm=None, shell_mm=None, roof_mm=None,
    refractory="magnesia_chrome", insulation="fireclay", cooling_w_m2k=250.0, water_in_c=32.0, freeze_k=3.0,
    air_ingress_nm3_h=None, n2_nm3_h=None, pelletised=True, d50_um=80.0, dust_base_pct=2.5, feed_delay_s=90.0,
    metal_tap_h=None, slag_tap_h=None, metal_heel_kg=None, slag_heel_kg=None, start_c=1500.0, feed_temp_c=25.0, flux_size_mm=3.0, sidewall="brick", open_frac=0.30, x_volatile=0.5, li_pre_pct=0.0, c_removed_pct=0.0,
)
FAULTS = {
    "none": "No fault", "analyzer_loss": "Off-gas analyser lost", "cooling_anomaly": "Cooling-water anomaly", "stale_critical": "Bath temperature stale",
    "comms_loss": "Historian heartbeat lost", "high_moisture": "High moisture in charge", "graphite_rich": "Graphite-rich feed (+35% C)",
    "low_carbon": "Carbon-lean feed (-45% C)", "heat_loss_rise": "Heat loss rises by 25%", "gas_train_outage": "Gas train unavailable",
    "tariff_spike": "Tariff spike x1.8", "low_payability": "Low downstream payability", "power_limit": "Power availability cut to 70%",
    "solver_timeout": "Optimiser deadline exceeded",
}


def resolve(sc: dict) -> dict:
    """Fill defaults and preset-dependent values, returning the exact resolved input."""
    c = copy.deepcopy(DEFAULTS); c.update({k: v for k, v in sc.items() if v is not None})
    pr = vs.PRESETS[c["preset"]]
    scale = c["feed_kg_h"] / 1000.0
    fill = dict(diameter_m=pr["d"], height_m=pr["h"], lining_mm=pr["tw"] * 1000, insulation_mm=pr["ti"] * 1000, shell_mm=pr["ts"] * 1000,
                roof_mm=pr["roof"] * 1000, metal_tap_h=pr["metal_tap_h"], slag_tap_h=pr["slag_tap_h"], metal_heel_kg=pr["heel"],
                slag_heel_kg=pr["slag_heel"], air_ingress_nm3_h=60.0 * scale ** 0.7, n2_nm3_h=20.0 * scale ** 0.7)
    for k, v in fill.items():
        if c.get(k) is None:
            c[k] = float(v)
    prof = asy.PROFILES[c["profile"]]
    if c["layered"] is None:
        c["layered"] = prof["layered"]
    if c["metal_al"] is None:
        c["metal_al"] = prof["metal_al"]
    base = dict(prof["assay"])
    if c["assay"]:
        base.update({k: float(v) for k, v in c["assay"].items() if v is not None})
    if c["fault"] == "graphite_rich":
        base = _shift_carbon(base, 1.35)
    if c["fault"] == "low_carbon":
        base = _shift_carbon(base, 0.55)
    if not sc.get("pre"):                       # a config that was resolved before is already pretreated
        base, c["pre"] = pretreat(base, c["li_pre_pct"], c["c_removed_pct"])
    c["assay"] = base
    if c["fault"] == "high_moisture":
        c["moisture_pct"] = max(c["moisture_pct"], 6.0)
    if c["fault"] == "tariff_spike":
        c["tariff_inr_kwh"] = c["tariff_inr_kwh"] * 1.8
    c["chem"] = prof["chem"]
    if c["o2_nm3_h"] is None:
        c["o2_nm3_h"] = round(auto_oxygen(c), 1); c["o2_auto"] = True
    else:
        c["o2_auto"] = False
    return c


def pretreat(a, li_pct, c_pct):
    """Early lithium recovery (as Li2CO3) and graphite removal ahead of the furnace.
    Returns the assay of what is charged and the amounts taken out per kg charged."""
    li = a.get("Li", 0.0) * li_pct / 100; cb = a.get("C", 0.0) * c_pct / 100; carb = li * 12.011 / (2 * 6.94)
    cb_li = min(carb, a.get("C", 0.0) - cb)                      # carbonate carbon leaves with the lithium
    left = 100.0 - li * 73.886 / (2 * 6.94) - cb
    if li <= 0 and cb <= 0:
        return a, dict(li_kg=0.0, c_kg=0.0, purchased_kg=1.0)
    out = {e: 100 * (v - (li if e == "Li" else (cb + cb_li) if e == "C" else 0.0)) / left for e, v in a.items()}
    return out, dict(li_kg=li / left, c_kg=cb / left, purchased_kg=100.0 / left)


def _shift_carbon(a, f):
    """Change graphite and renormalise the other elements so the dry mass stays consistent."""
    c0 = a["C"]; c1 = c0 * f; k = (100 - c1) / (100 - c0)
    return {e: (c1 if e == "C" else v * k) for e, v in a.items()}


def carbon_demand(assay: dict, chem: str):
    """Stoichiometric carbon for reduction to alloy + MnO slag, kg C per kg dry feed."""
    wt, _, _ = _recon(assay, 0.8, 0.6)
    m = {k: v / 100 / sp.solid_mw(k) for k, v in wt.items()}
    ox = 1.5 * (m["LiNiO2"] + m["LiCoO2"]) + 0.55 * m["LiMnO2"] + m["NiO"] + m["CoO"] + m["Cu2O"] + 1.6 * m["LiMn2O4"] + 2.2 * m["Fe2O3"]
    ox += 0.6 * m["LiFePO4"] + 1.0 * m["Li2CO3"] + 4 * m["Li2SO4"] + 0.10 * m["LiMnO2"]
    return 12.011 * max(ox - 1.2 * m["Al"], 0.0)


def auto_oxygen(c: dict):
    """Lance oxygen that burns only the carbon left over after reduction (2C + O2 = 2CO)."""
    need = carbon_demand(c["assay"], c["chem"]) * c["feed_kg_h"]
    have = c["feed_kg_h"] * c["assay"].get("C", 0) / 100 * 0.975 + c["carbon_kg_h"]
    exc = max(have - 1.04 * need, 0.0)
    return exc / 12.011 / 2 * 22.414 / 0.97


_CACHE = {}


def _recon(assay, layered, metal_al):
    key = (tuple(sorted(assay.items())), layered, metal_al)
    if key not in _CACHE:
        if len(_CACHE) > 256:
            _CACHE.clear()
        _CACHE[key] = asy.reconstruct(assay, None, layered, metal_al)
    return _CACHE[key]


def params(c: dict) -> dict:
    ft = vs.FURNACE_TYPES[c["furnace_type"]]; rf = vs.REFRACTORIES[c["refractory"]]; ins = vs.INSULATIONS[c["insulation"]]
    return dict(d=c["diameter_m"], h=c["height_m"], tw0=c["lining_mm"] / 1000, ti=c["insulation_mm"] / 1000, ts=c["shell_mm"] / 1000, troof=c["roof_mm"] / 1000,
                k_w=rf["k"], rho_w=rf["rho"], cp_w=rf["cp"], k_i=ins["k"], rho_i=ins["rho"], cp_i=ins["cp"], attack=rf["attack"],
                eta_el=ft["eta_el"], arc_bath=ft["arc_bath"], stir=ft["stir"], el_kg_mwh=ft["electrode_kg_mwh"], h_cool=c["cooling_w_m2k"],
                t_water=c["water_in_c"] + 273.15, k_frz=c["freeze_k"], air_nm3_h=c["air_ingress_nm3_h"], n2_nm3_h=c["n2_nm3_h"], dust0=c["dust_base_pct"] / 100,
                d50_um=c["d50_um"], pellet=1.0 if c["pelletised"] else 0.0, delay_s=c["feed_delay_s"], heel_m=c["metal_heel_kg"], heel_s=c["slag_heel_kg"],
                tap_m_h=c["metal_tap_h"], tap_s_h=c["slag_tap_h"], drain=0.97, o2_eff=0.95, epsilon=0.75, flux_d_mm=c["flux_size_mm"], p_split=0.12, x_vol=c["x_volatile"],
                th_loss=1.25 if c["fault"] == "heat_loss_rise" else 1.0, th_kin=1.0, th_c=1.0, th_dust=1.0, q_ml=0.0, t_feed=c["feed_temp_c"] + 273.15,
                open_frac=c["open_frac"], cu_cool=1.0 if c["sidewall"] == "copper" else 0.0, o2_trim=1.0 if c.get("o2_auto") else 0.0,
                graphite_vessel=1.0 if c["preset"] == "lab" else 0.0)


def feed_unit(c: dict) -> np.ndarray:
    """kmol of each charge species per kg DRY feed, water included for the declared moisture."""
    wt, _, _ = _recon(c["assay"], c["layered"], c["metal_al"])
    v = asy.species_vector(wt)
    w = c["moisture_pct"] / 100
    v[sp.BED_SPECIES.index("H2O")] += w / (1 - w) / sp.solid_mw("H2O")
    return v


def flux_unit(c: dict) -> np.ndarray:
    """kmol per kg flux blend."""
    v = np.zeros(NB); B = sp.BED_SPECIES
    tot = c["flux_cao_pct"] + c["flux_sio2_pct"] + c["flux_al2o3_pct"] + c["flux_mgo_pct"]
    if tot <= 0:
        return v
    ca = c["flux_cao_pct"] / tot
    if c["limestone"]:
        v[B.index("CaCO3")] = ca / sp.solid_mw("CaO")          # expressed per kg of CaO supplied
    else:
        v[B.index("CaO")] = ca / sp.solid_mw("CaO")
    v[B.index("SiO2")] = c["flux_sio2_pct"] / tot / sp.solid_mw("SiO2")
    v[B.index("Al2O3")] = c["flux_al2o3_pct"] / tot / sp.solid_mw("Al2O3")
    v[B.index("MgO")] = c["flux_mgo_pct"] / tot / sp.solid_mw("MgO")
    return v


def inputs(c: dict, B=1, feed=None, power=None, flux=None, carbon=None, o2=None) -> dict:
    """Engine input dictionary with optional per-batch overrides."""
    def arr(x, d):
        return np.broadcast_to(np.asarray(d if x is None else x, float), (B,)).copy()
    f = arr(feed, c["feed_kg_h"]); fx = arr(flux, c["flux_kg_h"])
    fu = feed_unit(c); xu = flux_unit(c)
    fl = fx[:, None] / 3600 * xu
    if c["cuo_kg_h"]:
        fl = fl.copy(); fl[:, sp.BED_SPECIES.index("CuO")] += c["cuo_kg_h"] / 3600 / sp.solid_mw("CuO") * (f / max(c["feed_kg_h"], 1e-9))
    return dict(power_kw=arr(power, c["power_kw"]), feed=f[:, None] / 3600 * fu, flux=fl, carbon=arr(carbon, c["carbon_kg_h"]) / 3600 / 12.011,
                o2_nm3_h=arr(o2, c["o2_nm3_h"]))


def heel_guess(c: dict):
    """Starting heel: alloy and slag from a simple allocation of the same feed and flux."""
    a = c["assay"]
    alloy = dict(Ni=a.get("Ni", 0), Co=a.get("Co", 0), Cu=a.get("Cu", 0) + c["cuo_kg_h"] * 0.8 / max(c["feed_kg_h"], 1) * 100, Fe=0.8 * a.get("Fe", 0), Mn=0.05 * a.get("Mn", 0), P=0.4 * a.get("P", 0), C=0.02)
    if sum(alloy.values()) < 1:
        alloy = dict(Fe=90.0, Cu=8.0, P=1.0, C=1.0)
    fx = c["flux_kg_h"] / max(c["feed_kg_h"], 1e-9) * 100
    tot = max(c["flux_cao_pct"] + c["flux_sio2_pct"] + c["flux_al2o3_pct"] + c["flux_mgo_pct"], 1e-9)
    slag = dict(Al2O3=a.get("Al", 0) * 1.889 + fx * c["flux_al2o3_pct"] / tot, SiO2=a.get("Si", 0) * 2.139 + fx * c["flux_sio2_pct"] / tot,
                CaO=a.get("Ca", 0) * 1.399 + fx * c["flux_cao_pct"] / tot, MnO=0.85 * a.get("Mn", 0) * 1.291, Li2O=0.8 * max(a.get("Li", 0) - .37 * a.get("F", 0), 0) * 2.153,
                MgO=a.get("Mg", 0) * 1.658 + 0.2 + fx * c["flux_mgo_pct"] / tot, FeO=0.12 * a.get("Fe", 0) * 1.286, LiF=0.6 * a.get("F", 0) * 1.365, CoO=0.05, NiO=0.03, Cu2O=0.05, P2O5=0.15 * a.get("P", 0) * 2.29)
    return alloy, slag


def build(sc: dict, B=1, overrides: dict | None = None, kin=None):
    """Resolved scenario, engine and initial state."""
    c = sc if sc.get("_resolved") else resolve(sc)
    c["_resolved"] = True
    par = params(c); par.update(overrides or {})
    eng = Engine(par, B, kin)
    al, sl = heel_guess(c)
    st = eng.initial(al, sl, c["start_c"], c["metal_heel_kg"], c["slag_heel_kg"], wall_soak=c["preset"] != "lab")
    return c, eng, st
