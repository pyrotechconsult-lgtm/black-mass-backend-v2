"""Assay basis conversion, validation, species reconstruction, blending.

Reconstruction solves a non-negative weighted least-squares problem
    min  sum(((W m - a)/sigma)^2) + sum(((m - m_prior)/s_prior)^2)    s.t. m >= 0
for species masses m (kg per 100 kg dry).  Oxygen and hydrogen are normally unassayed, so
they are left free and reported as inferred.  An assay gap is carried as species X.
"""
from __future__ import annotations
import math
import numpy as np
from scipy.optimize import nnls, linprog
from . import species as sp

ASSAY_ELEMENTS = ["Ni", "Co", "Cu", "Mn", "Li", "Fe", "Al", "Si", "Ca", "Mg", "C", "P", "F", "S", "Cl"]
CAND = ["LiNiO2", "LiCoO2", "LiMnO2", "LiAlO2", "LiMn2O4", "LiFePO4", "Li3PO4", "NiO", "CoO", "Cu2O", "MnO", "FeO", "Fe2O3",
        "Li2O", "Li2CO3", "LiF", "LiCl", "Li2SO4", "Al2O3", "SiO2", "CaO", "MgO", "P2O5", "Ni", "Co", "Cu", "Fe", "Al", "C", "C2H2F2", "CH2", "X"]
_WF = np.array([sp.solid_atoms(c) * sp.ME / sp.solid_mw(c) for c in CAND])     # [cand, NE] mass fraction

# Dry wt%.  Illustrative, synthetic feeds built to typical published ranges, not a site assay.
PROFILES = {
    "NMC": dict(label="NMC-622, pyrolysed", chem="NMC", assay=dict(Ni=22.6, Co=7.6, Mn=7.2, Li=4.7, Cu=2.8, Al=2.4, Fe=0.9, C=21.0, F=1.6, P=0.35, Si=0.35, Ca=0.25, Mg=0.10, S=0.10, Cl=0.05), layered=0.80, metal_al=0.6),
    "NMC111": dict(label="NMC-111, pyrolysed", chem="NMC", assay=dict(Ni=11.5, Co=11.5, Mn=10.8, Li=4.2, Cu=2.6, Al=2.4, Fe=0.8, C=23.0, F=1.6, P=0.35, Si=0.35, Ca=0.25, Mg=0.10, S=0.10, Cl=0.05), layered=0.80, metal_al=0.6),
    "NMC811": dict(label="NMC-811, pyrolysed", chem="NMC", assay=dict(Ni=27.5, Co=3.5, Mn=3.2, Li=4.2, Cu=2.4, Al=2.2, Fe=0.7, C=22.5, F=1.5, P=0.35, Si=0.35, Ca=0.25, Mg=0.10, S=0.10, Cl=0.05), layered=0.80, metal_al=0.6),
    "NCA": dict(label="NCA, pyrolysed", chem="NCA", assay=dict(Ni=28.0, Co=5.3, Mn=0.3, Li=4.2, Cu=2.6, Al=3.0, Fe=0.7, C=22.5, F=1.5, P=0.35, Si=0.35, Ca=0.25, Mg=0.10, S=0.10, Cl=0.05), layered=0.80, metal_al=0.5),
    "LCO": dict(label="LCO, portable devices", chem="LCO", assay=dict(Ni=2.7, Co=30.0, Mn=1.0, Li=4.0, Cu=3.6, Al=3.2, Fe=1.8, C=22.0, F=1.4, P=0.30, Si=0.40, Ca=0.20, Mg=0.10, S=0.10, Cl=0.05), layered=0.70, metal_al=0.6),
    "LMO": dict(label="LMO spinel", chem="LMO", assay=dict(Ni=3.0, Co=1.0, Mn=34.0, Li=2.7, Cu=2.4, Al=2.4, Fe=0.8, C=22.0, F=1.5, P=0.35, Si=0.35, Ca=0.25, Mg=0.10, S=0.10, Cl=0.05), layered=0.80, metal_al=0.6),
    "LFP": dict(label="LFP (screening only)", chem="LFP", assay=dict(Ni=0.0, Co=0.0, Mn=0.1, Li=3.20, Cu=2.4, Al=2.2, Fe=22.8, C=24.0, F=1.5, P=12.2, Si=0.35, Ca=0.25, Mg=0.10, S=0.10, Cl=0.05), layered=1.0, metal_al=0.6),
    "MIXED": dict(label="Mixed NMC + LFP contamination", chem="MIXED", assay=dict(Ni=14.5, Co=4.9, Mn=4.6, Li=3.85, Cu=2.6, Al=2.4, Fe=7.2, C=23.3, F=1.6, P=3.9, Si=0.35, Ca=0.25, Mg=0.10, S=0.10, Cl=0.05), layered=0.80, metal_al=0.6),
    "LAB_LCO": dict(label="Metals 10,1069 Table 1 black mass", chem="LCO", assay=dict(Co=22.0, Fe=6.51, Mn=0.75, Al=3.88, Cu=4.69, Si=0.37, Ni=2.71, Li=2.24, C=20.5, F=2.5), layered=0.85, metal_al=0.7),
}
VALIDATED_SCOPE = {"NMC", "LCO", "NCA"}         # families the reduced model was exercised on


class AssayError(ValueError):
    pass


def wet_to_dry(m_wet: float, w: float):
    """m_dry = m_wet (1-w), m_water = m_wet w, with w a wet-basis mass fraction."""
    if not (math.isfinite(m_wet) and math.isfinite(w)) or m_wet < 0 or not 0 <= w < 1:
        raise AssayError("wet mass must be >= 0 and moisture a wet-basis fraction in [0,1)")
    return m_wet * (1 - w), m_wet * w


def blend(lots):
    """Blend by dry mass. lots: [(dry_kg, {el: wt%})] -> (dry_kg, {el: wt%})."""
    tot = sum(m for m, _ in lots)
    if tot <= 0 or any(m < 0 for m, _ in lots):
        raise AssayError("blend needs positive dry mass and no negative lots")
    els = {e for _, a in lots for e in a}
    return tot, {e: sum(m * a.get(e, 0.0) for m, a in lots) / tot for e in els}


def check(assay: dict):
    if not assay:
        raise AssayError("assay is empty")
    for e, v in assay.items():
        if e not in sp.EIDX:
            raise AssayError(f"unsupported element '{e}'")
        if v is None or not math.isfinite(v) or v < 0:
            raise AssayError(f"{e}: value must be finite and >= 0")
    tot = sum(assay.values())
    if tot > 100.5:
        raise AssayError(f"assayed elements sum to {tot:.2f} wt% (> 100)")
    return tot


def _prior(a, layered, metal_al):
    """Allocation used only as a weak prior for species that assays cannot separate."""
    mol = {e: a.get(e, 0.0) / sp.ATOMIC_MASS[e] for e in sp.ELEMENTS}
    m = dict.fromkeys(CAND, 0.0)

    def put(sp_name, k):
        m[sp_name] += max(k, 0.0) * sp.solid_mw(sp_name)
        for e, i in zip(sp.ELEMENTS, sp.solid_atoms(sp_name)):
            if e != "O":
                mol[e] -= max(k, 0.0) * i
    put("Li2SO4", mol["S"]); put("LiCl", mol["Cl"])
    put("C2H2F2", 0.4 * mol["F"] / 2); put("LiF", min(mol["F"], mol["Li"]))
    lfp = min(mol["P"], mol["Fe"], mol["Li"]) if mol["P"] > 0.05 else 0.0
    put("LiFePO4", lfp); put("Li3PO4", min(mol["P"], mol["Li"] / 3))
    tot = mol["Ni"] + mol["Co"] + mol["Mn"]
    spinel = tot > 0 and mol["Mn"] / tot > 0.8
    if spinel:
        put("LiMn2O4", min(layered * mol["Mn"] / 2, mol["Li"]))
        tot = mol["Ni"] + mol["Co"]
    if tot > 0:
        f = min(layered, max(mol["Li"], 0) / tot)
        nn, nc, nm = mol["Ni"], mol["Co"], (0 if spinel else mol["Mn"])
        put("LiNiO2", f * nn); put("LiCoO2", f * nc); put("LiMnO2", f * nm)
    put("Li2CO3", max(mol["Li"], 0) / 2)
    put("NiO", mol["Ni"]); put("CoO", mol["Co"]); put("MnO", mol["Mn"])
    put("Cu2O", 0.05 * mol["Cu"]); put("Cu", mol["Cu"])
    put("Fe2O3", 0.25 * mol["Fe"]); put("Fe", mol["Fe"])
    put("Al", metal_al * mol["Al"]); put("Al2O3", mol["Al"] / 2)
    put("SiO2", mol["Si"]); put("CaO", mol["Ca"]); put("MgO", mol["Mg"])
    put("CH2", 0.01 * a.get("C", 0) / 12.011); put("C", mol["C"])
    return np.array([m[c] for c in CAND])


def reconstruct(assay: dict, sigma: dict | None = None, layered=0.8, metal_al=0.6):
    """Species wt% (dry) consistent with the assay, with diagnostics."""
    tot = check(assay)
    a = {e: float(v) for e, v in assay.items()}
    sig = {e: max(0.02 * v, 0.02) for e, v in a.items()}
    sig.update({k: v for k, v in (sigma or {}).items() if v})
    prior = _prior(a, layered, metal_al)
    gap = max(100.0 - prior.sum(), 0.0)
    prior[CAND.index("X")] = gap
    rows, rhs = [], []
    for e in ASSAY_ELEMENTS:
        v = a.get(e, 0.0); s = sig.get(e, 0.02)
        rows.append(_WF[:, sp.EIDX[e]] / s); rhs.append(v / s)
    rows.append(np.ones(len(CAND)) / 0.05); rhs.append(100.0 / 0.05)
    A_meas = np.array(rows)
    s_pr = np.maximum(0.15 * prior, 0.05)
    A = np.vstack([A_meas, np.diag(1 / s_pr)]); b = np.concatenate([rhs, prior / s_pr])
    m, rnorm = nnls(A, b)
    m = m * (100.0 / m.sum())
    el = m @ _WF
    res = {e: dict(measured=a.get(e, 0.0), reconciled=float(el[sp.EIDX[e]]), sigma=sig.get(e, 0.02),
                   z=float((el[sp.EIDX[e]] - a.get(e, 0.0)) / sig.get(e, 0.02))) for e in ASSAY_ELEMENTS}
    sv = np.linalg.svd(A_meas, compute_uv=False)
    rank = int((sv > sv[0] * 1e-9).sum())
    diag = dict(assayed_total=tot, unresolved_wt=float(m[CAND.index("X")]), inferred_O=float(el[sp.EIDX["O"]]), rank=rank,
                unknowns=len(CAND), condition=float(sv[0] / sv[rank - 1]), non_identifiable=rank < len(CAND), residual_norm=float(rnorm))
    return dict(zip(CAND, m)), res, diag


def feasible_range(assay: dict, species: str, k_sigma=2.0):
    """Min/max wt% of one species compatible with the assay within k sigma (linear programs)."""
    A, b = [], []
    for e in ASSAY_ELEMENTS:
        v = assay.get(e, 0.0); s = max(0.02 * v, 0.02) * k_sigma
        A += [_WF[:, sp.EIDX[e]], -_WF[:, sp.EIDX[e]]]; b += [v + s, -(v - s)]
    c = np.zeros(len(CAND)); c[CAND.index(species)] = 1
    out = []
    for sgn in (1, -1):
        r = linprog(sgn * c, A_ub=np.array(A), b_ub=b, A_eq=np.ones((1, len(CAND))), b_eq=[100.0], bounds=(0, None), method="highs")
        out.append(float(sgn * r.fun) if r.success else None)
    return out


def species_vector(sp_wt: dict) -> np.ndarray:
    """kmol of every charge species per kg dry feed."""
    v = np.zeros(len(sp.BED_SPECIES))
    for k, w in sp_wt.items():
        v[sp.BED_SPECIES.index(k)] = w / 100.0 / sp.solid_mw(k)
    return v


def flags(assay: dict, moisture_pct: float, chem: str):
    """Admissibility screening.  Limits are software defaults awaiting site approval."""
    f = []
    if moisture_pct > 3.0:
        f.append(dict(level="block", code="MOISTURE_HIGH", text=f"Moisture {moisture_pct:.1f}% exceeds the 3% default for charging onto a molten bath"))
    elif moisture_pct > 1.0:
        f.append(dict(level="warn", code="MOISTURE", text=f"Moisture {moisture_pct:.1f}%: confirm drying before charging"))
    if assay.get("P", 0) > 1.0:
        f.append(dict(level="block" if assay.get("P", 0) > 8 else "warn", code="PHOSPHORUS", text=f"P {assay['P']:.2f}%: most phosphorus is predicted to report to alloy, from a partition set on one published heat; LFP-type material is screening only"))
    if assay.get("F", 0) > 3.0:
        f.append(dict(level="warn", code="FLUORINE", text=f"F {assay['F']:.2f}%: check residual electrolyte and HF capture capacity"))
    if chem not in VALIDATED_SCOPE:
        f.append(dict(level="warn", code="OUT_OF_SCOPE", text=f"{chem} is outside the exercised model scope: labelled screening calculation"))
    if assay.get("Ni", 0) + assay.get("Co", 0) < 5.0:
        f.append(dict(level="warn", code="LOW_VALUE", text="Ni + Co below 5%: compare with a hydrometallurgical or direct-recycling route"))
    if assay.get("Al", 0) > 6:
        f.append(dict(level="warn", code="ALUMINIUM", text="High Al: strongly exothermic oxidation and high-Al2O3 slag"))
    return f
