"""Reaction network.  Every column satisfies A.nu = 0 across all phases (checked at import)."""
from __future__ import annotations
import numpy as np
from . import species as sp

# (id, host region, {phase:species: nu}, group, plain description)
_R = []


def _r(rid, host, st, group, text):
    _R.append((rid, host, st, group, text))


# ---------------- charge bed: drying, pyrolysis, decomposition, solid-state reduction ----
_r("B_dry", "B", {"B:H2O": -1, "G:H2O": 1}, "bed", "Free-water evaporation")
_r("B_pvdf", "B", {"B:C2H2F2": -1, "B:C": 2, "G:HF": 2}, "bed", "PVDF binder pyrolysis to char + HF")
_r("B_hfcap", "B", {"G:HF": -2, "B:Li2O": -1, "B:LiF": 2, "G:H2O": 1}, "bed", "HF capture by Li2O in the charge")
_r("B_hfcap2", "B", {"G:HF": -2, "B:Li2CO3": -1, "B:LiF": 2, "G:H2O": 1, "G:CO2": 1}, "bed", "HF capture by Li2CO3 in the charge")
_r("B_org", "B", {"B:CH2": -1, "B:C": 1, "G:H2": 1}, "bed", "Residual organics to char + H2")
_r("B_calc", "B", {"B:CaCO3": -1, "B:CaO": 1, "G:CO2": 1}, "bed", "Limestone calcination")
_r("B_li2co3", "B", {"B:Li2CO3": -1, "B:C": -1, "B:Li2O": 1, "G:CO": 2}, "bed", "Carbothermic Li2CO3 decomposition")
_r("B_lno", "B", {"B:LiNiO2": -2, "B:C": -1, "B:Li2O": 1, "B:NiO": 2, "G:CO": 1}, "bed", "Layered LiNiO2 breakdown")
_r("B_lco", "B", {"B:LiCoO2": -2, "B:C": -1, "B:Li2O": 1, "B:CoO": 2, "G:CO": 1}, "bed", "Layered LiCoO2 breakdown")
_r("B_lmn", "B", {"B:LiMnO2": -2, "B:C": -1, "B:Li2O": 1, "B:MnO": 2, "G:CO": 1}, "bed", "Layered LiMnO2 breakdown")
_r("B_lmo", "B", {"B:LiMn2O4": -2, "B:C": -3, "B:Li2O": 1, "B:MnO": 4, "G:CO": 3}, "bed", "Spinel LiMn2O4 breakdown")
_r("B_lao", "S", {"B:LiAlO2": -2, "S:Li2O": 1, "S:Al2O3": 1}, "bed", "LiAlO2 dissolution to slag")
_r("B_lfp", "S", {"B:LiFePO4": -2, "S:Li2O": 1, "S:FeO": 2, "S:P2O5": 1}, "bed", "LiFePO4 fusion into slag")
_r("B_lpo", "S", {"B:Li3PO4": -2, "S:Li2O": 3, "S:P2O5": 1}, "bed", "Li3PO4 fusion into slag")
_r("B_li2so4", "B", {"B:Li2SO4": -1, "B:C": -4, "B:Li2S": 1, "G:CO": 4}, "bed", "Sulfate reduction to Li2S")
_r("B_cuo", "B", {"B:CuO": -2, "B:C": -1, "B:Cu2O": 1, "G:CO": 1}, "bed", "CuO reduction to Cu2O")
_r("B_cu2o", "B", {"B:Cu2O": -1, "B:C": -1, "B:Cu": 2, "G:CO": 1}, "bed", "Solid-state Cu2O reduction")
_r("B_nio", "B", {"B:NiO": -1, "B:C": -1, "B:Ni": 1, "G:CO": 1}, "bed", "Solid-state NiO reduction")
_r("B_coo", "B", {"B:CoO": -1, "B:C": -1, "B:Co": 1, "G:CO": 1}, "bed", "Solid-state CoO reduction")
_r("B_fe2o3", "B", {"B:Fe2O3": -1, "B:C": -1, "B:FeO": 2, "G:CO": 1}, "bed", "Fe2O3 reduction to FeO")
_r("B_feo", "B", {"B:FeO": -1, "B:C": -1, "B:Fe": 1, "G:CO": 1}, "bed", "Solid-state FeO reduction")
_r("B_alnio", "B", {"B:Al": -2, "B:NiO": -3, "B:Al2O3": 1, "B:Ni": 3}, "bed", "Aluminothermic NiO reduction")
_r("B_alcoo", "B", {"B:Al": -2, "B:CoO": -3, "B:Al2O3": 1, "B:Co": 3}, "bed", "Aluminothermic CoO reduction")
_r("B_alfeo", "S", {"B:Al": -2, "S:FeO": -3, "S:Al2O3": 1, "D:Fe": 3}, "bed", "Aluminothermic FeO reduction (slag)")
_r("B_almno", "S", {"B:Al": -2, "S:MnO": -3, "S:Al2O3": 1, "D:Mn": 3}, "bed", "Aluminothermic MnO reduction (slag)")
_r("B_alsio2", "S", {"B:Al": -4, "S:SiO2": -3, "S:Al2O3": 2, "D:Si": 3}, "bed", "Aluminothermic SiO2 reduction (slag)")
_r("B_alco", "B", {"B:Al": -2, "G:CO": -3, "B:Al2O3": 1, "B:C": 3}, "bed", "Al oxidation by CO")
_r("B_boud", "B", {"G:CO2": -1, "B:C": -1, "G:CO": 2}, "bed", "Boudouard gasification")
_r("B_wgas", "B", {"G:H2O": -1, "B:C": -1, "G:CO": 1, "G:H2": 1}, "bed", "Water-gas reaction")
_r("B_licl", "B", {"B:LiCl": -1, "G:LiCl": 1}, "bed", "LiCl volatilisation")
# ---------------- slag / carbon ---------------------------------------------------------
_r("C_nio", "S", {"S:NiO": -1, "B:C": -1, "D:Ni": 1, "G:CO": 1}, "slag-carbon", "NiO (slag) + C")
_r("C_coo", "S", {"S:CoO": -1, "B:C": -1, "D:Co": 1, "G:CO": 1}, "slag-carbon", "CoO (slag) + C")
_r("C_cu2o", "S", {"S:Cu2O": -1, "B:C": -1, "D:Cu": 2, "G:CO": 1}, "slag-carbon", "Cu2O (slag) + C")
_r("C_feo", "S", {"S:FeO": -1, "B:C": -1, "D:Fe": 1, "G:CO": 1}, "slag-carbon", "FeO (slag) + C")
_r("C_mno", "S", {"S:MnO": -1, "B:C": -1, "D:Mn": 1, "G:CO": 1}, "slag-carbon", "MnO (slag) + C")
_r("C_sio2", "S", {"S:SiO2": -1, "B:C": -2, "D:Si": 1, "G:CO": 2}, "slag-carbon", "SiO2 (slag) + 2C")
_r("C_p2o5", "S", {"S:P2O5": -1, "B:C": -5, "D:P": 2, "G:CO": 5}, "slag-carbon", "P2O5 (slag) + 5C to alloy")
_r("C_p2gas", "S", {"S:P2O5": -1, "B:C": -5, "G:P2": 1, "G:CO": 5}, "slag-carbon", "P2O5 (slag) + 5C to P2 vapour")
# ---------------- slag / metal exchange -------------------------------------------------
_r("X_nio", "S", {"S:NiO": -1, "M:Fe": -1, "M:Ni": 1, "S:FeO": 1}, "slag-metal", "NiO + [Fe] = [Ni] + FeO")
_r("X_coo", "S", {"S:CoO": -1, "M:Fe": -1, "M:Co": 1, "S:FeO": 1}, "slag-metal", "CoO + [Fe] = [Co] + FeO")
_r("X_cu2o", "S", {"S:Cu2O": -1, "M:Fe": -1, "M:Cu": 2, "S:FeO": 1}, "slag-metal", "Cu2O + [Fe] = 2[Cu] + FeO")
_r("X_mn", "S", {"S:FeO": -1, "M:Mn": -1, "M:Fe": 1, "S:MnO": 1}, "slag-metal", "FeO + [Mn] = [Fe] + MnO")
_r("X_si", "S", {"S:FeO": -2, "M:Si": -1, "M:Fe": 2, "S:SiO2": 1}, "slag-metal", "2FeO + [Si] = 2[Fe] + SiO2")
_r("X_p", "S", {"S:P2O5": -1, "M:Fe": -5, "M:P": 2, "S:FeO": 5}, "slag-metal", "P2O5 + 5[Fe] = 2[P] + 5FeO")
_r("X_c", "S", {"S:FeO": -1, "M:C": -1, "M:Fe": 1, "G:CO": 1}, "slag-metal", "FeO + [C] = [Fe] + CO")
_r("X_ccoo", "S", {"S:CoO": -1, "M:C": -1, "M:Co": 1, "G:CO": 1}, "slag-metal", "CoO + [C] = [Co] + CO")
_r("X_s", "S", {"S:Li2S": -1, "S:FeO": -1, "S:Li2O": 1, "M:Fe": 1, "M:S": 1}, "slag-metal", "Li2S + FeO = Li2O + [Fe] + [S]")
_r("X_cdis", "M", {"B:C": -1, "M:C": 1}, "slag-metal", "Carbon dissolution into alloy")
# ---------------- volatilisation --------------------------------------------------------
_r("V_li2o", "S", {"S:Li2O": -1, "B:C": -1, "G:Li": 2, "G:CO": 1}, "volatile", "Li2O (slag) + C = 2Li(g) + CO")
_r("V_li2ofe", "S", {"S:Li2O": -1, "M:Fe": -1, "G:Li": 2, "S:FeO": 1}, "volatile", "Li2O + [Fe] = 2Li(g) + FeO")
_r("V_lif", "S", {"S:LiF": -1, "G:LiF": 1}, "volatile", "LiF evaporation from slag")
# ---------------- oxygen ----------------------------------------------------------------
_r("O_c", "S", {"B:C": -2, "G:O2": -1, "G:CO": 2}, "oxygen", "Lance O2 + excess carbon = CO")
_r("O_fe", "M", {"M:Fe": -2, "G:O2": -1, "S:FeO": 2}, "oxygen", "Lance O2 + [Fe] = FeO")
_r("O_co", "M", {"M:Co": -2, "G:O2": -1, "S:CoO": 2}, "oxygen", "Lance O2 + [Co] = CoO")
_r("O_ni", "M", {"M:Ni": -2, "G:O2": -1, "S:NiO": 2}, "oxygen", "Lance O2 + [Ni] = NiO")
_r("G_co", "G", {"G:CO": -2, "G:O2": -1, "G:CO2": 2}, "oxygen", "Freeboard CO post-combustion")
_r("K_cuo", "B", {"B:CuO": -2, "G:CO": -1, "B:Cu2O": 1, "G:CO2": 1}, "gas-solid", "CuO reduction by ascending CO")
_r("K_cu2o", "B", {"B:Cu2O": -1, "G:CO": -1, "B:Cu": 2, "G:CO2": 1}, "gas-solid", "Cu2O reduction by ascending CO")
_r("K_nio", "B", {"B:NiO": -1, "G:CO": -1, "B:Ni": 1, "G:CO2": 1}, "gas-solid", "NiO reduction by ascending CO")
_r("K_coo", "B", {"B:CoO": -1, "G:CO": -1, "B:Co": 1, "G:CO2": 1}, "gas-solid", "CoO reduction by ascending CO")
_r("G_h2", "G", {"G:H2": -2, "G:O2": -1, "G:H2O": 2}, "oxygen", "Freeboard H2 post-combustion")

RID = [r[0] for r in _R]
RIDX = {r: i for i, r in enumerate(RID)}
GROUP = [r[3] for r in _R]
TEXT = [r[4] for r in _R]
NR = len(_R)
NU = np.zeros((NR, sp.NS))
HOST = np.zeros(NR, int)
for i, (_, host, st, _, _) in enumerate(_R):
    HOST[i] = sp.REGIONS.index(host)
    for s, v in st.items():
        NU[i, sp.IDX[s]] = v

RESID = np.abs(NU @ sp.A).max()
assert RESID < 1e-12, "unbalanced reaction network"

NNEG = np.clip(-NU, 0, None)                    # reactant coefficients
_maxre = int((NNEG > 0).sum(1).max())
REACT_IDX = np.full((NR, _maxre), sp.NS)        # NS = dummy column, always scale 1
for i in range(NR):
    js = np.where(NNEG[i] > 0)[0]
    REACT_IDX[i, :len(js)] = js

# Enthalpy transfer matrices.  Region q loses reactant enthalpy at its own temperature and
# gains product enthalpy at the host temperature; whatever is left is the host's reaction duty.
NQ = len(sp.REGIONS)
HF_RE = np.zeros((NQ, NR)); CP_RE = np.zeros((NQ, NR))      # reactants from q != host
HF_PR = np.zeros((NQ, NR)); CP_PR = np.zeros((NQ, NR))      # products to q != host
for i in range(NR):
    for j in np.where(NU[i] != 0)[0]:
        q = sp.REG[j]
        if q == HOST[i]:
            continue
        (HF_RE if NU[i, j] < 0 else HF_PR)[q, i] += NU[i, j] * sp.HF[j]
        (CP_RE if NU[i, j] < 0 else CP_PR)[q, i] += NU[i, j] * sp.CP[j]
HOST_ONEHOT = np.eye(NQ)[HOST]                   # [NR, NQ]
DH298 = NU @ sp.HF / 1000.0                      # MJ/kmol == kJ/mol, for display


def stoich_text(i: int) -> str:
    def side(sign):
        out = []
        for j in np.where(NU[i] * sign > 0)[0]:
            c = abs(NU[i, j]); tag, nm = sp.NAMES[j].split(":")
            lab = {"B": f"{nm}(s)", "S": f"({nm})", "D": f"[{nm}]", "M": f"[{nm}]", "G": f"{nm}(g)"}[tag]
            out.append((f"{c:g} " if c != 1 else "") + lab)
        return " + ".join(out)
    return side(-1) + " = " + side(1)


def independent_count() -> int:
    """Rank of the stoichiometric matrix; dependent pathways are allowed because every
    pathway has its own finite rate, extents are never prescribed as independent yields."""
    return int(np.linalg.matrix_rank(NU))
