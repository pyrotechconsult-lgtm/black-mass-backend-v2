"""Slag physical chemistry: liquidus, viscosity, density, foaming, refractory (MgO) attack.

All functions accept a dict of wt% oxide arrays and broadcast.  Correlation status:
  viscosity  Urbain (1981) three-group model with literature coefficients. MnO, FeO, Li2O are
             lumped as network modifiers (approximation), solids by Roscoe-Einstein.
  liquidus   screening polynomial for the CaO-SiO2-Al2O3-Li2O-MnO-MgO region, anchored to the
             fully-molten statements in Metals 10,1069 (1600 C) and US 11,661,638 (<1500 C at
             up to 40% MnO).  NOT a phase diagram. Replace with a licensed database table.
  MgO attack logistic fit of the crucible/lining tests in US 11,661,638 Tables 1-6.
"""
from __future__ import annotations
import numpy as np

OX = ["NiO", "CoO", "Cu2O", "MnO", "FeO", "Li2O", "Al2O3", "SiO2", "CaO", "MgO", "P2O5", "LiF", "Li2S", "X"]
OX_M = dict(NiO=74.69, CoO=74.93, Cu2O=143.09, MnO=70.94, FeO=71.84, Li2O=29.88, Al2O3=101.96,
            SiO2=60.08, CaO=56.08, MgO=40.30, P2O5=141.94, LiF=25.94, Li2S=45.94, X=60.0)


def r_index(w):
    """(CaO + 2 Li2O + 0.4 MnO)/SiO2, wt% basis: the MgO-protection index of US 11,661,638."""
    return (w["CaO"] + 2 * w["Li2O"] + 0.4 * w["MnO"]) / np.maximum(w["SiO2"], 0.5)


def basicity(w):
    """Mass CaO/SiO2 with a zero-denominator guard (returns nan when SiO2 < 0.1 wt%)."""
    s = np.asarray(w["SiO2"], float)
    return np.where(s > 0.1, w["CaO"] / np.maximum(s, 0.1), np.nan)


def mgo_two_hour(R):
    """wt% MgO picked up in the 2 h tests as a function of the R index (logistic fit)."""
    return 1.7 + 10.3 / (1 + np.exp(np.clip((R - 1.62) / 0.19, -50, 50)))


def liquidus_c(w):
    al, si, ca, mn, li, mg = (np.asarray(w[k], float) for k in ("Al2O3", "SiO2", "CaO", "MnO", "Li2O", "MgO"))
    fe = np.asarray(w["FeO"], float)
    basic = ca + 0.8 * mn + 0.8 * li
    t = 1330.0 + 7.0 * np.maximum(al - 22, 0) + 9.0 * np.maximum(basic - 50, 0) + 5.0 * np.maximum(si - 55, 0)
    t = t + 9.0 * np.maximum(mg - 6, 0) + 2.0 * np.maximum(mn - 30, 0) - 4.0 * np.minimum(li, 15) - 2.0 * np.minimum(fe, 15)
    return np.clip(t, 1150.0, 1850.0)


def alloy_liquidus_c(m):
    """Screening alloy liquidus from wt%: mixing of the pure melting points less solute
    depression for C, P, Si, S.  Dilute-solute slopes are rounded textbook values."""
    base = {"Ni": 1455., "Co": 1495., "Fe": 1538., "Cu": 1085., "Mn": 1246.}
    t = sum(np.asarray(m[k], float) for k in base)
    tl = sum(np.asarray(m[k], float) * v for k, v in base.items()) / np.maximum(t, 1e-9)
    return tl - 65 * np.asarray(m["C"]) - 28 * np.asarray(m["P"]) - 12 * np.asarray(m["Si"]) - 25 * np.asarray(m["S"])


def solid_fraction(tc, tliq):
    """Lever-type screening estimate: 0 above liquidus, ~0.55 at 150 C below."""
    return np.clip((tliq - tc) / 270.0, 0.0, 0.65)


def viscosity(w, tc, fs=0.0):
    """Urbain viscosity in Pa s at tc (C), with solids correction."""
    n = {k: np.asarray(w[k], float) / OX_M[k] for k in OX}
    xg = n["SiO2"] + n["P2O5"] * 2
    xm = n["CaO"] + n["MgO"] + n["MnO"] + n["FeO"] + n["Li2O"] + n["NiO"] + n["CoO"] + n["Cu2O"] + 0.5 * n["LiF"] + n["Li2S"]
    xa = n["Al2O3"]
    tot = np.maximum(xg + xm + xa, 1e-12)
    xg, xm, xa = xg / tot, xm / tot, xa / tot
    al = xm / np.maximum(xm + xa, 1e-9)
    b0 = 13.8 + 39.9355 * al - 44.049 * al ** 2
    b1 = 30.481 - 117.1505 * al + 129.9978 * al ** 2
    b2 = -40.9429 + 234.0486 * al - 300.04 * al ** 2
    b3 = 60.7619 - 153.9276 * al + 211.1616 * al ** 2
    b = b0 + xg * (b1 + xg * (b2 + xg * b3))
    lna = -(0.29 * b + 11.57)
    T = np.asarray(tc, float) + 273.15
    mu = 0.1 * np.exp(lna) * T * np.exp(1000.0 * b / T)
    return np.clip(mu * (1 - 1.35 * np.clip(fs, 0, 0.65)) ** -2.5, 0.005, 200.0)


def density(w):
    """kg/m3 of liquid slag from additive molar volumes near 1500 C (cm3/mol)."""
    v = dict(SiO2=27.5, Al2O3=28.3, CaO=20.7, MgO=16.1, MnO=15.6, FeO=15.8, Li2O=17.0, P2O5=65.7,
             NiO=16., CoO=16., Cu2O=28., LiF=15., Li2S=28., X=22.)
    m = sum(np.asarray(w[k], float) for k in OX)
    vol = sum(np.asarray(w[k], float) / OX_M[k] * v[k] for k in OX)
    return np.where(m > 1e-6, 1000.0 * m / np.maximum(vol, 1e-9), 3000.0)


def conductivity(w, tc):
    """Electrical conductivity, S/m: order-of-magnitude Arrhenius form, modifier dependent."""
    mod = (np.asarray(w["Li2O"]) * 2 + w["CaO"] + w["MnO"] + 2.0 * np.asarray(w["FeO"]) + w["MgO"]) / 100.0
    return 60.0 * (0.3 + 2.2 * mod) * np.exp(-9000 * (1 / (np.asarray(tc) + 273.15) - 1 / 1773.15))


def foam_index(mu, rho, sigma=0.42):
    """Jiang-Fruehan foaming index in s: 115 mu / (sigma^0.5 rho)."""
    return 115.0 * mu / (np.sqrt(sigma) * rho)


def window_checks(w):
    """Composition windows published in US 11,661,638 B2 (batteries) and US 12,438,209 B2 (black mass), reported as a refractory-protection
    guide.  Operating inside a claimed window can require a licence: flagged for legal review."""
    s = {k: float(np.asarray(w[k]).ravel()[0]) for k in OX}
    basic = s["CaO"] + .8 * s["MnO"] + .8 * s["Li2O"]
    R = (s["CaO"] + 2 * s["Li2O"] + .4 * s["MnO"]) / max(s["SiO2"], .5)
    tot = sum(s[k] for k in ("Al2O3", "SiO2", "CaO", "Li2O", "MnO", "FeO", "MgO"))
    rows = [("MnO", s["MnO"], "10 to 40 wt%", 10 < s["MnO"] < 40),
            ("(CaO+1.5Li2O)/Al2O3", (s["CaO"] + 1.5 * s["Li2O"]) / max(s["Al2O3"], .1), "> 0.3", (s["CaO"] + 1.5 * s["Li2O"]) / max(s["Al2O3"], .1) > .3),
            ("CaO+0.8MnO+0.8Li2O", basic, "< 60 wt%", basic < 60),
            ("(CaO+2Li2O+0.4MnO)/SiO2", R, ">= 2.0", R >= 2.0),
            ("Li2O", s["Li2O"], ">= 1 wt%", s["Li2O"] >= 1),
            ("Sum of seven oxides", tot, "> 85 wt%", tot > 85)]
    rows2 = [("MnO", s["MnO"], "25 to 70 wt%", 25 <= s["MnO"] <= 70), ("Al2O3+0.5MnO", s["Al2O3"] + .5 * s["MnO"], "< 45 wt%", s["Al2O3"] + .5 * s["MnO"] < 45), ("SiO2", s["SiO2"], "> 5 wt%", s["SiO2"] > 5),
             ("Li2O", s["Li2O"], "> 1 wt%", s["Li2O"] > 1), ("(CaO+2Li2O+0.4MnO)/SiO2", R, ">= 2.0", R >= 2.0), ("Sum of eight oxides", tot + s["P2O5"], "> 90 wt%", tot + s["P2O5"] > 90)]
    return [dict(patent=p, name=a, value=round(float(b), 3), window=c, inside=bool(d)) for p, rr in (("US 11,661,638", rows), ("US 12,438,209", rows2)) for a, b, c, d in rr]
