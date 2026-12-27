"""Standard Gibbs energies, equilibrium constants and oxygen potentials.

dG(T) = a + b*T  [J per mol of oxide formula given], linear fits valid ~1000-2000 K.
Standard states: liquid metal, pure (super-cooled) oxide, 1 atm gas.
dG = -RT ln K.  Fugacities are taken as partial pressures relative to 101325 Pa.
"""
from __future__ import annotations
import numpy as np

R = 8.314462618
# formation of ONE mole of oxide from liquid/solid metal and O2(g)
DG_F = {
    "NiO":  (-235600.0, 86.0), "CoO": (-233900.0, 71.85), "Cu2O": (-166950.0, 63.0),
    "FeO":  (-256060.0, 53.68), "MnO": (-388250.0, 75.0), "SiO2": (-952700.0, 204.0),
    "P2O5": (-1534500.0, 506.3), "Al2O3": (-1682900.0, 323.2), "CO": (-111700.0, -87.65),
    "CO2":  (-394100.0, -0.84), "H2O": (-247500.0, 55.86), "Li2O": (-916500.0, 339.0),  # Li2O from 2Li(g)
}
O2_PER_OXIDE = {"NiO": .5, "CoO": .5, "Cu2O": .5, "FeO": .5, "MnO": .5, "SiO2": 1., "P2O5": 2.5,
                "Al2O3": 1.5, "CO": .5, "CO2": 1., "H2O": .5, "Li2O": .5}
M_PER_OXIDE = {"NiO": 1, "CoO": 1, "Cu2O": 2, "FeO": 1, "MnO": 1, "SiO2": 1, "P2O5": 2}

# Raoultian activity coefficients: reduced-model constants, identified against the open
# literature cases listed in validation/literature.py. Phosphorus is an apparent value.
GAMMA_SLAG = {"NiO": 3.0, "CoO": 1.6, "Cu2O": 0.15, "FeO": 1.6, "MnO": 0.9, "SiO2": 0.25, "P2O5": 1.0e-10}
GAMMA_METAL = {"Ni": 0.75, "Co": 0.95, "Cu": 1.9, "Fe": 0.8, "Mn": 0.35, "C": 1.0, "P": 1.0e-3, "Si": 4.0e-3, "S": 1.0}


def dg_formation(ox: str, T):
    a, b = DG_F[ox]
    return a + b * np.asarray(T, float)


def dg_per_mol_o2(ox: str, T):
    return dg_formation(ox, T) / O2_PER_OXIDE[ox]


def dg_reduction_C(ox: str, T):
    """MOy + yC -> M + yCO, J per mol oxide."""
    return 2 * O2_PER_OXIDE[ox] * dg_formation("CO", T) - dg_formation(ox, T)


def dg_reduction_CO(ox: str, T):
    """MOy + yCO -> M + yCO2."""
    return 2 * O2_PER_OXIDE[ox] * (dg_formation("CO2", T) - dg_formation("CO", T)) - dg_formation(ox, T)


def K(dg, T):
    return np.exp(np.clip(-dg / (R * np.asarray(T, float)), -200, 200))


def po2_from_couple(ox: str, a_ox, a_m, T):
    """pO2 (atm) of the M/MO couple; a_m is the activity of the metal atom."""
    k = K(dg_formation(ox, T), T)
    return (a_ox / (k * a_m ** M_PER_OXIDE[ox])) ** (1 / O2_PER_OXIDE[ox])


def po2_c_co(T, a_c=1.0, p_co=1.0):
    k = K(dg_formation("CO", T), T)
    return (p_co / (k * a_c)) ** 2


def ellingham(T):
    T = np.asarray(T, float)
    return {ox: dg_per_mol_o2(ox, T) / 1000.0 for ox in
            ["Cu2O", "NiO", "CoO", "FeO", "P2O5", "MnO", "SiO2", "Li2O", "Al2O3", "CO", "CO2"]}
