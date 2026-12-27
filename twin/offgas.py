"""Gas train downstream of the furnace: post-combustion, quench, baghouse, HF capture.

Works on cumulative kmol so the ledger closes per element.  Heat released here is outside the
furnace control volume and is reported as recoverable potential, never as furnace energy.
"""
from __future__ import annotations
import numpy as np
from . import species as sp

G = {s: i for i, s in enumerate(sp.GAS_SPECIES)}
LHV = {"CO": 283.0, "H2": 241.8}           # MJ/kmol
VN = 22.414                                 # Nm3/kmol at 273.15 K, 101325 Pa


def normal_volume(n_kmol, T_n=273.15, p_n=sp.P_STD):
    return n_kmol * sp.R_PA * T_n / p_n


def conc_to_mass(mg_nm3, nm3_h, conc_basis="dry", flow_basis="dry"):
    """kg/h from mg/Nm3 and Nm3/h; refuses mixed wet/dry bases."""
    if conc_basis != flow_basis:
        raise ValueError("concentration and flow are on different moisture bases")
    return mg_nm3 * nm3_h * 1e-6


def o2_correct(c, o2_meas, o2_ref, dry=True):
    if not dry:
        raise ValueError("oxygen correction needs dry-basis readings")
    if o2_meas >= 20.9:
        raise ValueError("measured O2 is not below ambient")
    return c * (20.9 - o2_ref) / (20.9 - o2_meas)


def train(raw_gas, dust, excess=1.15, duct=0.06, bag_eff=0.995, hf_eff=0.97, lime_sr=1.8, available=True):
    """raw_gas kmol[GAS], dust kmol[BED species] -> dict of streams (kg by species) and energy."""
    g = {s: float(raw_gas[i]) for s, i in G.items()}
    mw = {s: float(sp.MW[sp.IDX[f"G:{s}"]]) for s in G}
    o2_need = g["CO"] / 2 + g["H2"] / 2 + g["Li"] / 4 + g["P2"] * 2.5
    o2_air = max(excess * o2_need - g["O2"], 0.0)
    n2_air = o2_air * 0.79 / 0.21
    fume = {"Li2CO3": g["Li"] / 2, "LiF": g["LiF"], "LiCl": g["LiCl"], "P2O5": g["P2"]}
    co2 = g["CO"] + g["CO2"] - g["Li"] / 2
    fm = {k: v * sp.solid_mw(k) for k, v in fume.items()}
    dm = {s: float(dust[i]) * sp.solid_mw(s) for i, s in enumerate(sp.BED_SPECIES) if dust[i] > 0}
    solids = {}
    for d in (fm, dm):
        for k, v in d.items():
            solids[k] = solids.get(k, 0) + v
    eff = bag_eff if available else 0.0
    dep = {k: v * duct for k, v in solids.items()}
    col = {k: v * (1 - duct) * eff for k, v in solids.items()}
    emi = {k: v * (1 - duct) * (1 - eff) for k, v in solids.items()}
    hf_cap = g["HF"] * (hf_eff if available else 0.0)
    lime = lime_sr * hf_cap / 2 * sp.solid_mw("CaO")
    cl = {"CO2": co2 * 44.009, "H2O": (g["H2O"] + g["H2"] + hf_cap / 2) * 18.015, "N2": (g["N2"] + n2_air) * 28.014,
          "O2": max(o2_air + g["O2"] - o2_need, 0) * 31.998, "HF": (g["HF"] - hf_cap) * mw["HF"]}
    kmol_dry = co2 + g["N2"] + n2_air + cl["O2"] / 31.998 + cl["HF"] / mw["HF"]
    chem = (g["CO"] * LHV["CO"] + g["H2"] * LHV["H2"]) / 3.6
    li = lambda d: sum(v * sp.solid_atoms(k)[sp.EIDX["Li"]] * 6.94 / sp.solid_mw(k) for k, v in d.items())
    return dict(collected=col, duct=dep, emitted=emi, clean_gas=cl, clean_dry_nm3=normal_volume(kmol_dry), lime_kg=lime,
                caf2_kg=hf_cap / 2 * 78.075, unused_lime_kg=lime - hf_cap / 2 * 56.077, air_kg=o2_air * 31.998 + n2_air * 28.014,
                chem_kwh=chem, li_collected=li(col), li_duct=li(dep), li_emitted=li(emi), hf_raw_kg=g["HF"] * mw["HF"],
                direct_co2_kg=cl["CO2"], raw_dry_nm3=normal_volume(sum(v for k, v in g.items() if k not in ("H2O", "Li", "LiF", "LiCl"))))
