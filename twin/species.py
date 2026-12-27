"""Species, atom matrix and thermochemical data.

Units: kmol, kg, kJ, K.  h_j(T) = hf298 + cp*(T-298.15) + latent term, i.e. one consistent
*formation-enthalpy* convention, reference 298.15 K, elements in their standard state = 0.
Because formation enthalpies are carried by every species, reaction heat appears only
through the inventories and is never added separately.

hf298 are rounded handbook values (Kubaschewski / Barin / JANAF compilations). `cp` is an
effective constant value over roughly 298-1900 K. `dl` is an effective enthalpy increment
for taking the solid into the liquid slag or alloy (fusion plus an allowance for mixing).
Entries flagged est=True are engineering estimates and must be replaced by a licensed
database before site use.
"""
from __future__ import annotations
import numpy as np

T0 = 298.15
R_KJ = 8.314462618          # kJ/(kmol K)  == J/(mol K)
R_PA = 8314.462618          # Pa m3/(kmol K)
SIGMA = 5.670374419e-11     # kW/(m2 K4)
P_STD = 101325.0

ELEMENTS = ["Ni", "Co", "Cu", "Mn", "Li", "Fe", "Al", "Si", "Ca", "Mg",
            "C", "O", "H", "P", "F", "S", "Cl", "N", "X"]
# X = unresolved / unassayed inert matter, carried on a 1 kg per kmol basis so that
# an assay gap is always visible in the ledger rather than silently normalised away.
ATOMIC_MASS = dict(Ni=58.693, Co=58.933, Cu=63.546, Mn=54.938, Li=6.94, Fe=55.845, Al=26.982,
                   Si=28.085, Ca=40.078, Mg=24.305, C=12.011, O=15.999, H=1.008, P=30.974,
                   F=18.998, S=32.06, Cl=35.45, N=14.007, X=1.0)
EIDX = {e: i for i, e in enumerate(ELEMENTS)}
ME = np.array([ATOMIC_MASS[e] for e in ELEMENTS])
NE = len(ELEMENTS)

# name: (atoms, hf298 kJ/mol, cp J/mol/K, estimated?)
SOLID = {
    "LiNiO2":  (dict(Li=1, Ni=1, O=2), -593.0, 98.0, True),
    "LiCoO2":  (dict(Li=1, Co=1, O=2), -679.4, 98.0, False),
    "LiMnO2":  (dict(Li=1, Mn=1, O=2), -839.2, 98.0, True),
    "LiAlO2":  (dict(Li=1, Al=1, O=2), -1188.7, 95.0, False),
    "LiMn2O4": (dict(Li=1, Mn=2, O=4), -1380.9, 175.0, True),
    "LiFePO4": (dict(Li=1, Fe=1, P=1, O=4), -1616.0, 165.0, True),
    "Li3PO4":  (dict(Li=3, P=1, O=4), -2095.8, 175.0, False),
    "NiO":     (dict(Ni=1, O=1), -239.7, 56.0, False),
    "CoO":     (dict(Co=1, O=1), -237.9, 56.0, False),
    "Cu2O":    (dict(Cu=2, O=1), -170.7, 78.0, False),
    "CuO":     (dict(Cu=1, O=1), -157.3, 52.0, False),
    "MnO":     (dict(Mn=1, O=1), -385.2, 53.0, False),
    "FeO":     (dict(Fe=1, O=1), -266.3, 58.0, False),
    "Fe2O3":   (dict(Fe=2, O=3), -824.2, 142.0, False),
    "Li2O":    (dict(Li=2, O=1), -597.9, 82.0, False),
    "Li2CO3":  (dict(Li=2, C=1, O=3), -1215.9, 165.0, False),
    "LiF":     (dict(Li=1, F=1), -616.0, 56.0, False),
    "LiCl":    (dict(Li=1, Cl=1), -408.6, 60.0, False),
    "Li2SO4":  (dict(Li=2, S=1, O=4), -1436.5, 190.0, False),
    "Li2S":    (dict(Li=2, S=1), -441.4, 75.0, True),
    "Al2O3":   (dict(Al=2, O=3), -1675.7, 122.0, False),
    "SiO2":    (dict(Si=1, O=2), -910.7, 69.0, False),
    "CaO":     (dict(Ca=1, O=1), -635.1, 53.0, False),
    "CaCO3":   (dict(Ca=1, C=1, O=3), -1206.9, 118.0, False),
    "MgO":     (dict(Mg=1, O=1), -601.6, 50.0, False),
    "P2O5":    (dict(P=2, O=5), -1504.9, 200.0, False),
    "Ni":      (dict(Ni=1), 0.0, 34.0, False),
    "Co":      (dict(Co=1), 0.0, 35.0, False),
    "Cu":      (dict(Cu=1), 0.0, 29.5, False),
    "Fe":      (dict(Fe=1), 0.0, 39.0, False),
    "Al":      (dict(Al=1), 0.0, 31.0, False),
    "C":       (dict(C=1), 0.0, 20.5, False),
    "C2H2F2":  (dict(C=2, H=2, F=2), -480.0, 110.0, True),   # PVDF repeat unit
    "CH2":     (dict(C=1, H=2), -28.0, 42.0, True),          # residual organics
    "H2O":     (dict(H=2, O=1), -285.8, 75.3, False),        # free water
    "X":       (dict(X=1), 0.0, 0.001, True),                # 1 kJ/(kg K)
}
SLAG_LATENT = dict(NiO=45., CoO=42., Cu2O=56., MnO=35., FeO=24., Li2O=25., Al2O3=60., SiO2=9.6,
                   CaO=25., MgO=35., P2O5=-450., LiF=27., Li2S=20., X=0.0003)
METAL = {  # liquid alloy: atoms, h298-equivalent increment, cp
    "Ni": (17.5, 40.0), "Co": (16.2, 38.5), "Cu": (13.1, 32.8), "Fe": (16.0, 45.0),
    "Mn": (14.0, 44.0), "C": (22.6, 25.0), "P": (-60.0, 32.0), "Si": (-75.0, 27.0), "S": (-72.0, 33.0),
}
GAS = {
    "CO":  (dict(C=1, O=1), -110.5, 32.8), "CO2": (dict(C=1, O=2), -393.5, 52.0),
    "H2":  (dict(H=2), 0.0, 30.8), "H2O": (dict(H=2, O=1), -241.8, 42.0),
    "N2":  (dict(N=2), 0.0, 32.6), "O2": (dict(O=2), 0.0, 34.4),
    "HF":  (dict(H=1, F=1), -273.3, 30.5), "Li": (dict(Li=1), 159.3, 20.8),
    "LiF": (dict(Li=1, F=1), -340.8, 36.0), "LiCl": (dict(Li=1, Cl=1), -195.7, 37.0),
    "P2":  (dict(P=2), 144.0, 36.0),
}
SLAG_SPECIES = list(SLAG_LATENT)
METAL_SPECIES = list(METAL)
GAS_SPECIES = list(GAS)
BED_SPECIES = list(SOLID)


def atoms_vec(atoms: dict) -> np.ndarray:
    v = np.zeros(NE)
    for e, k in atoms.items():
        v[EIDX[e]] = k
    return v


# ---- phase-indexed species table -------------------------------------------------------
# phases: B solid charge, S liquid slag, D metal droplets in slag, M alloy bath,
#         Z freeze lining (frozen slag), G freeboard gas
REGIONS = ["B", "S", "M", "Z", "G"]           # enthalpy regions (droplets share the slag region)
_names, _atoms, _hf, _cp, _reg = [], [], [], [], []


def _add(tag, name, atoms, hf, cp, reg):
    _names.append(f"{tag}:{name}"); _atoms.append(atoms_vec(atoms)); _hf.append(hf * 1000.0)
    _cp.append(cp); _reg.append(reg)


for s, (a, hf, cp, _e) in SOLID.items():
    _add("B", s, a, hf, cp, "B")
for s, dl in SLAG_LATENT.items():
    a, hf, cp, _e = SOLID[s]
    _add("S", s, a, hf + dl, cp * 1.08, "S")
for s, (hf, cp) in METAL.items():
    _add("D", s, {s: 1}, hf, cp, "S")
for s, (hf, cp) in METAL.items():
    _add("M", s, {s: 1}, hf, cp, "M")
for s in SLAG_LATENT:                          # frozen slag keeps the slag enthalpy basis; its
    a, hf, cp, _e = SOLID[s]                   # latent heat is held in the region enthalpy itself
    _add("Z", s, a, hf + SLAG_LATENT[s], cp * 1.08, "Z")
for s, (a, hf, cp) in GAS.items():
    _add("G", s, a, hf, cp, "G")

NAMES = _names
IDX = {n: i for i, n in enumerate(NAMES)}
A = np.array(_atoms)                           # [NS, NE] atoms per formula unit
HF = np.array(_hf)                             # kJ/kmol
CP = np.array(_cp)                             # kJ/(kmol K)
MW = A @ ME                                    # kg/kmol, always computed from A
REG = np.array([REGIONS.index(r) for r in _reg])
NS = len(NAMES)


def block(tag: str) -> np.ndarray:
    return np.array([i for i, n in enumerate(NAMES) if n.startswith(tag + ":")])


IB, IS, ID, IM, IZ, IG = (block(t) for t in "BSDMZG")


def ix(*names) -> np.ndarray:
    return np.array([IDX[n] for n in names])


def element_masses(n: np.ndarray) -> np.ndarray:
    """kmol [..., NS] -> kg of every element [..., NE]."""
    return (n @ A) * ME


def h_molar(T, idx=slice(None)):
    """Molar enthalpy, kJ/kmol, for species `idx` at temperature T (broadcast on the left)."""
    return HF[idx] + CP[idx] * (np.asarray(T)[..., None] - T0)


def solid_mw(name: str) -> float:
    return float(atoms_vec(SOLID[name][0]) @ ME)


def solid_atoms(name: str) -> np.ndarray:
    return atoms_vec(SOLID[name][0])
