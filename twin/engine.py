"""Dynamic hybrid transition model of an electric black-mass smelting furnace.

One vectorised step advances B independent furnaces at once, so the *same* code is the
simulator, the estimator model, the virtual plant and the MPC prediction model.

State per furnace
  n[NS]     kmol of every phase-indexed species (charge B, slag S, droplets D, alloy M,
            freeze lining Z, freeboard gas G)
  H[5]      kJ, enthalpy of the regions charge / slag+droplets / alloy / freeze / gas
  Tw[3,8]   K, wall nodes: slag-zone sidewall, hearth + metal-zone wall, roof + freeboard wall
  q[2,NB]   kmol in two feeder lag tanks (transport delay)
  tw        m, remaining working lining in the slag zone
plus cumulative stream ledgers in kmol and kJ.

Splitting: localised events (taps) first, then transport, chemistry with a shared-reactant
extent limiter, heat exchange (exponential / implicit), gas flush.  Every transfer debits one
inventory and credits another with the same kmol and kJ.
"""
from __future__ import annotations
import numpy as np
from . import species as sp, reactions as rx, thermo as th, slag as sg, vessel as vs

R = sp.R_KJ
T0 = sp.T0
BS, SS, DS, MS_, ZS, GS = (slice(int(b[0]), int(b[-1]) + 1) for b in (sp.IB, sp.IS, sp.ID, sp.IM, sp.IZ, sp.IG))
NB = len(sp.IB)
qB, qS, qM, qZ, qG = range(5)
STREAMS_IN = ["feed", "flux", "carbon", "electrode", "gas_in", "refractory"]
STREAMS_OUT = ["alloy_tap", "slag_tap", "offgas", "mech_dust"]
SI = {s: i for i, s in enumerate(STREAMS_IN + STREAMS_OUT)}
NW = 8
J = sp.IDX
RI = rx.RIDX

# bed kinetics: k at 1273 K (1/s) and activation energy (kJ/kmol).  Reduced-model constants.
_BED = {
    "B_dry": (0.05, 25e3), "B_pvdf": (0.05, 140e3), "B_org": (0.05, 120e3), "B_calc": (0.006, 170e3),
    "B_li2co3": (0.006, 190e3), "B_lno": (0.016, 130e3), "B_lco": (0.012, 145e3), "B_lmn": (0.010, 150e3),
    "B_lmo": (0.010, 150e3), "B_li2so4": (0.004, 180e3), "B_cuo": (0.02, 110e3), "B_cu2o": (0.012, 110e3),
    "B_nio": (0.0060, 140e3), "B_coo": (0.0050, 150e3), "B_fe2o3": (0.008, 140e3), "B_feo": (0.0020, 170e3),
    "B_licl": (0.004, 180e3), "B_alnio": (0.004, 130e3), "B_alcoo": (0.004, 130e3), "B_alco": (0.0012, 150e3),
}
_BED_ID = np.array([RI[k] for k in _BED])
_BED_K = np.array([v[0] for v in _BED.values()])
_BED_E = np.array([v[1] for v in _BED.values()]) / R
_BED_KEY = np.array([[j for j in np.where(rx.NU[i] < 0)[0] if sp.NAMES[j] != "B:C" and not sp.NAMES[j].startswith("G:")][0] for i in _BED_ID])
_BED_NU = np.array([-rx.NU[i, j] for i, j in zip(_BED_ID, _BED_KEY)])
_BED_KINETIC = np.array([k not in ("B_dry", "B_pvdf", "B_org") for k in _BED])
_DIS_ID = np.array([RI[k] for k in ("B_lao", "B_lfp", "B_lpo")])
_DIS_KEY = sp.ix("B:LiAlO2", "B:LiFePO4", "B:Li3PO4")
# oxide dissolution bed -> slag and relative rate
_D_OX = ["NiO", "CoO", "Cu2O", "MnO", "FeO", "Li2O", "Al2O3", "SiO2", "CaO", "MgO", "P2O5", "LiF", "Li2S", "X"]
_D_FROM = sp.ix(*[f"B:{o}" for o in _D_OX]); _D_TO = sp.ix(*[f"S:{o}" for o in _D_OX])
_D_REL = np.array([1., 1., 1.6, 1., 1.6, 1.8, 0.7, 0.9, 1.0, 0.7, 2., 2., 1.5, 1.])
_M_MET = ["Ni", "Co", "Cu", "Fe"]
_MM_FROM = sp.ix(*[f"B:{m}" for m in _M_MET]); _MM_TO = sp.ix(*[f"D:{m}" for m in _M_MET])
_SC = [("C_nio", "NiO", "Ni", 1.0), ("C_coo", "CoO", "Co", 1.0), ("C_cu2o", "Cu2O", "Cu", 1.3), ("C_feo", "FeO", "Fe", 0.75),
       ("C_mno", "MnO", "Mn", 0.075), ("C_sio2", "SiO2", "Si", 0.035), ("C_p2o5", "P2O5", "P", 0.45)]
_SC_ID = np.array([RI[a] for a, *_ in _SC]); _SC_J = sp.ix(*[f"S:{b}" for _, b, *_ in _SC]); _SC_REL = np.array([d for *_, d in _SC])
_SC_GM = np.array([th.GAMMA_METAL[c] for _, _, c, _ in _SC]); _SC_GO = np.array([th.GAMMA_SLAG[b] for _, b, *_ in _SC])
_SC_MI = np.array([sp.METAL_SPECIES.index(c) for _, _, c, _ in _SC])
_SC_PW = np.array([th.M_PER_OXIDE[b] for _, b, *_ in _SC]); _SC_YC = np.array([2 * th.O2_PER_OXIDE[b] for _, b, *_ in _SC])
_SC_A = np.array([2 * th.O2_PER_OXIDE[b] * th.DG_F["CO"][0] - th.DG_F[b][0] for _, b, *_ in _SC])
_SC_B = np.array([2 * th.O2_PER_OXIDE[b] * th.DG_F["CO"][1] - th.DG_F[b][1] for _, b, *_ in _SC])
_SP_S = sp.SLAG_SPECIES
_iS = {s: i for i, s in enumerate(_SP_S)}
_iM = {s: i for i, s in enumerate(sp.METAL_SPECIES)}
_iG = {s: i for i, s in enumerate(sp.GAS_SPECIES)}
MWS = sp.MW[SS]; MWM = sp.MW[MS_]; MWB = sp.MW[BS]; MWG = sp.MW[GS]
HFS, CPS = sp.HF[SS], sp.CP[SS]

_K_ID = np.array([RI[k] for k in ("K_cuo", "K_cu2o", "K_nio", "K_coo")]); _K_J = sp.ix("B:CuO", "B:Cu2O", "B:NiO", "B:CoO")

# global reduced-model constants (identified on the calibration subset of validation cases)
KIN = dict(k_sc=0.000181, a_c=6.0, k_sm=0.00029, k_diss=0.0085, k_melt=0.012, k_li=0.0273, hot_dT=109.0, hot_f=0.12,
           d_drop_um=230.0, k_wear=2.1e-4, u_bed=1.35, u_sm=0.55, nc_ref=0.473, lig_si=6.73, lig_al=8.03, lig_0=0.0,
           r_mn=0.000807, r_si=0.00319, r_fe=0.128, r_p=0.001, al_mn=0.0277, al_si=0.00698, co_util=0.30, coal=60.0,
           # added in bms-fp-2.0.0
           lig_ca=0.574,      # CaO raises the activity of Li2O (lime drives Li to the gas)
           gv_phi=0.191,      # carbon coverage of the melt held by a graphite crucible
           gmn_cu=0.0,      # ln(gamma Mn) falls by this times x_Cu: Mn dissolves in Cu-rich alloy
           k_lif=1.14,      # LiF evaporation factor
           lg_p=-6.0,        # log10 shift of the apparent P2O5 activity coefficient (basic slag holds phosphate)
           xp=0.409,          # slag/alloy phosphorus exchange factor
           c_ent=0.0015)       # alloy droplets that never settle, kg per kg slag

PARAM_KEYS = ["d", "h", "tw0", "ti", "ts", "troof", "k_w", "rho_w", "cp_w", "k_i", "rho_i", "cp_i", "attack", "eta_el", "arc_bath",
              "stir", "el_kg_mwh", "h_cool", "t_water", "k_frz", "air_nm3_h", "n2_nm3_h", "dust0", "d50_um", "pellet", "delay_s",
              "heel_m", "heel_s", "tap_m_h", "tap_s_h", "drain", "o2_eff", "epsilon", "flux_d_mm", "p_split", "x_vol",
              "open_frac", "cu_cool", "o2_trim", "th_loss", "th_kin", "th_c", "th_dust", "q_ml", "t_feed", "graphite_vessel"]


class State:
    __slots__ = ("n", "H", "Tw", "q", "tw", "cum", "ein", "eout", "t", "wear_kg", "xi", "n0", "E0", "tap_m", "tap_s", "last", "geom_t", "events")

    def copy(self):
        s = State()
        for k in self.__slots__:
            v = getattr(self, k)
            setattr(s, k, v.copy() if isinstance(v, np.ndarray) else (dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v)))
        return s

    def tile(self, B):
        """Replicate a single-furnace state to B identical copies."""
        s = State()
        for k in self.__slots__:
            v = getattr(self, k)
            if isinstance(v, np.ndarray):
                v = np.repeat(v, B, axis=0)
            elif isinstance(v, dict):
                v = {}
            elif isinstance(v, list):
                v = []
            setattr(s, k, v)
        return s


class Engine:
    """Vectorised furnace model.  `par` maps PARAM_KEYS to scalars or length-B arrays."""

    def __init__(self, par: dict, B: int = 1, kin: dict | None = None):
        self.B = B
        self.kin = {**KIN, **(kin or {})}
        self.p = {k: np.broadcast_to(np.asarray(par[k], float), (B,)).copy() for k in PARAM_KEYS}
        p = self.p
        self.A_bath = np.pi * p["d"] ** 2 / 4
        self._winv = None
        self._dt = None

    # ---------------------------------------------------------------- walls
    def _layers(self, tw):
        """Nodes: 5 working lining, 2 insulation, 1 shell for each of the three walls."""
        p, B = self.p, self.B
        L = np.zeros((B, 3, NW)); k = np.zeros_like(L); rc = np.zeros_like(L); area = np.zeros((B, 3))
        d, h = p["d"], p["h"]
        zone_h = 0.35 * h
        area[:, 0] = np.pi * d * zone_h
        area[:, 1] = self.A_bath + np.pi * d * 0.25 * h
        area[:, 2] = 1.05 * self.A_bath + np.pi * d * 0.40 * h
        th_w = np.stack([tw, p["tw0"] * 1.35, p["troof"]], 1)
        th_i = np.stack([p["ti"], p["ti"] * 1.6, p["ti"] * 0.35], 1)
        cu = p["cu_cool"] > 0.5                                   # intensively cooled copper sidewall (slag zone only)
        th_w[:, 0] = np.where(cu, np.minimum(tw, 0.06), th_w[:, 0]); th_i[:, 0] = np.where(cu, 0.10, th_i[:, 0])
        L[..., :5] = th_w[..., None] / 5; L[..., 5:7] = th_i[..., None] / 2; L[..., 7] = p["ts"][:, None]
        kl = p["th_loss"]
        k[..., :5] = (p["k_w"] * kl)[:, None, None]; k[..., 5:7] = (p["k_i"] * kl)[:, None, None]; k[..., 7] = 45.0
        k[:, 0, 5:7] = np.where(cu[:, None], 330.0, k[:, 0, 5:7])
        rc[..., :5] = (p["rho_w"] * p["cp_w"])[:, None, None]; rc[..., 5:7] = (p["rho_i"] * p["cp_i"])[:, None, None]; rc[..., 7] = 7800 * 0.5
        # cylindrical area growth for the sidewall zones, mean area per node
        r_in = d / 2
        depth = np.cumsum(L, -1) - L / 2
        grow = 1 + depth / r_in[:, None, None] * np.array([1.0, 0.45, 0.35])[None, :, None]
        An = area[..., None] * grow
        C = rc * L * An                                          # kJ/K
        res = L / (2 * k * An)                                   # K/W half-node
        Gi = 1e-3 / (res[..., :-1] + res[..., 1:])               # kW/K between nodes
        hc = p["h_cool"][:, None] * np.array([1.0, 0.35, 1.6])
        hc[:, 0] = np.where(cu, 2500.0, hc[:, 0])
        Gc = 1e-3 / (res[..., -1] + 1 / (hc * An[..., -1]))
        Gh = 1e-3 / res[..., 0]                                  # half-node hot side
        return C, Gi, Gc, Gh, area

    def _wall_setup(self, tw, dt):
        C, Gi, Gc, Gh, area = self._layers(tw)
        B = self.B
        M = np.zeros((B, 3, NW, NW))
        i = np.arange(NW)
        M[..., i, i] = 1.0
        a = dt / C
        for m in range(NW - 1):
            M[..., m, m] += a[..., m] * Gi[..., m]; M[..., m, m + 1] -= a[..., m] * Gi[..., m]
            M[..., m + 1, m + 1] += a[..., m + 1] * Gi[..., m]; M[..., m + 1, m] -= a[..., m + 1] * Gi[..., m]
        M[..., -1, -1] += a[..., -1] * Gc
        self._winv = np.linalg.inv(M)
        self._w = (C, Gi, Gc, Gh, area, a)
        self._dt = dt
        self.C_wall = C

    # ---------------------------------------------------------------- initial state
    def initial(self, alloy_wt, slag_wt, t_bath_c, m_alloy, m_slag, wall_soak=True, m_drop_frac=0.0):
        """Molten heel at t_bath_c.  Compositions are wt% dicts on metal and slag species."""
        B = self.B
        s = State()
        s.n = np.zeros((B, sp.NS)); s.H = np.zeros((B, 5)); s.q = np.zeros((B, 2, NB))
        s.t = 0.0; s.tw = self.p["tw0"].copy(); s.wear_kg = np.zeros(B); s.xi = np.zeros((B, rx.NR))
        T = t_bath_c + 273.15
        for wt, m, tag in ((alloy_wt, m_alloy, "M"), (slag_wt, m_slag, "S")):
            tot = sum(wt.values()) or 1.0
            for k, v in wt.items():
                j = J[f"{tag}:{k}"]
                s.n[:, j] = np.asarray(m) * v / tot / sp.MW[j]
        Tm = T - 25.0
        s.H[:, qS] = (s.n[:, SS] * sp.h_molar(T, SS)).sum(-1)
        s.H[:, qM] = (s.n[:, MS_] * sp.h_molar(Tm, MS_)).sum(-1)
        nG = sp.P_STD * self.A_bath * 0.5 * self.p["h"] / (sp.R_PA * T)
        s.n[:, J["G:CO"]] = nG * 0.9; s.n[:, J["G:N2"]] = nG * 0.1
        s.H[:, qG] = (s.n[:, GS] * sp.h_molar(T, GS)).sum(-1)
        self._wall_setup(s.tw, 60.0)
        C, Gi, Gc, Gh, area, _ = self._w
        # steady wall profile as the starting condition
        Thot = np.stack([np.full(B, T - 90.0), np.full(B, Tm - 40), np.full(B, T - 230.0)], 1)
        if not wall_soak:
            Thot = Thot * 0.75
        rs = np.concatenate([1 / Gh[..., None], 1 / Gi, 1 / Gc[..., None]], -1)
        q = (Thot - self.p["t_water"][:, None]) / rs.sum(-1)
        s.Tw = Thot[..., None] - q[..., None] * np.cumsum(rs, -1)[..., :NW]
        s.cum = np.zeros((B, len(SI), sp.NS))
        s.ein = np.zeros((B, 4)); s.eout = np.zeros((B, 8))
        s.tap_m = np.zeros(B); s.tap_s = np.zeros(B); s.last = {}; s.geom_t = 0.0; s.events = []
        s.n0 = self._inventory(s); s.E0 = self._energy(s)
        return s

    @staticmethod
    def _inventory(s):
        n = s.n.copy()
        n[:, BS] += s.q.sum(1)
        return n

    def _energy(self, s):
        hq = (s.q.sum(1) * (sp.HF[BS] + sp.CP[BS] * (self.p["t_feed"][:, None] - T0))).sum(-1)
        return s.H.sum(-1) + hq + (self.C_wall * (s.Tw - T0)).sum((-1, -2))

    # ---------------------------------------------------------------- temperatures and properties
    @staticmethod
    def _temp(H, n, sl):
        cp = (n[:, sl] * sp.CP[sl]).sum(-1)
        return T0 + (H - (n[:, sl] * sp.HF[sl]).sum(-1)) / np.maximum(cp, 1e-12), cp

    def temps(self, s):
        Ts, _ = self._temp(s.H[:, qS], s.n, slice(SS.start, DS.stop))
        Tm, _ = self._temp(s.H[:, qM], s.n, MS_)
        Tb, _ = self._temp(s.H[:, qB], s.n, BS)
        Tg, _ = self._temp(s.H[:, qG], s.n, GS)
        return Ts, Tm, Tb, Tg

    def slag_props(self, s, Tsc):
        m = s.n[:, SS] * MWS
        tot = np.maximum(m.sum(-1), 1e-12)
        w = {k: 100 * m[:, i] / tot for k, i in _iS.items()}
        liq = sg.liquidus_c(w)
        fs = sg.solid_fraction(Tsc, liq)
        mu = sg.viscosity(w, np.clip(Tsc, 900, 2100), fs)
        rho = sg.density(w)
        return w, tot, liq, fs, mu, rho

    # ---------------------------------------------------------------- reaction application
    @staticmethod
    def _apply(s, xi, T_reg):
        """Apply extents xi[B,NR] (kmol) with a shared-reactant limiter, moving enthalpy."""
        cons = xi @ rx.NNEG
        sc = np.ones((xi.shape[0], sp.NS + 1))
        n = s.n
        with np.errstate(divide="ignore", invalid="ignore"):
            sc[:, :-1] = np.where(cons > 0, np.minimum(1.0, 0.98 * np.maximum(n, 0) / np.where(cons > 0, cons, 1)), 1.0)
        xi = xi * sc[:, rx.REACT_IDX].min(-1)
        s.n = n + xi @ rx.NU
        # enthalpy: reactants leave region q at T_q, products arrive at the host temperature
        T_host = T_reg[:, rx.HOST] - T0
        d_re = xi @ rx.HF_RE.T + (xi @ rx.CP_RE.T) * (T_reg - T0)
        d_pr = xi @ rx.HF_PR.T + (xi * T_host) @ rx.CP_PR.T
        s.H += d_re + d_pr
        # host balance: minus everything handed to / taken from the other regions
        tr = -(xi * (rx.HF_RE.sum(0) + rx.HF_PR.sum(0)))
        tcp = -(xi * T_host * rx.CP_PR.sum(0))
        for q in range(5):
            if rx.CP_RE[q].any():
                tcp -= xi * rx.CP_RE[q] * (T_reg[:, q] - T0)[:, None]
        s.H += (tr + tcp) @ rx.HOST_ONEHOT
        return xi

    # ---------------------------------------------------------------- guarded step
    def advance(self, s: State, u: dict, dt: float, dT_max=60.0, depth=0):
        """One interval with step control: if any bath temperature moves more than dT_max or
        leaves the physical range, the trial is discarded and two half steps are taken.
        The last valid state is never overwritten by a failed trial."""
        keep = s.copy()
        T0s = self.temps(s)[0]
        with np.errstate(all="ignore"):
            self.step(s, u, dt)
            Ts, Tm, Tb, Tg = self.temps(s)
        live = (s.n[:, SS].sum(-1) > 1e-6)
        bad = live & (~np.isfinite(Ts) | (np.abs(Ts - T0s) > dT_max) | (Ts < 600) | (Ts > 3200))
        if bad.any() and depth < 7:
            for k in State.__slots__:
                setattr(s, k, getattr(keep, k))
            self.advance(s, u, dt / 2, dT_max, depth + 1)
            self.advance(s, u, dt / 2, dT_max, depth + 1)
        return s

    # ---------------------------------------------------------------- one step
    def step(self, s: State, u: dict, dt: float):
        """Advance in place.  u: power_kw, feed (B,NB) kmol/s, flux (B,NB), carbon kmol/s, o2_nm3_h."""
        p, kin, B = self.p, self.kin, self.B
        if self._winv is None or self._dt != dt or s.t - s.geom_t >= 900.0:
            old = getattr(self, "C_wall", None)
            self._wall_setup(s.tw, dt); s.geom_t = s.t
            # sensible heat of dissolved brick enters the slag, so the ledger stays closed
            if old is not None:
                s.H[:, qS] += ((old - self.C_wall) * (s.Tw - T0)).sum((-1, -2))
        C_w, Gi, Gc, Gh, area, aw = self._w
        n, H, cum = s.n, s.H, s.cum
        P = np.broadcast_to(np.asarray(u["power_kw"], float), (B,))
        Pb = P * p["eta_el"]
        # -- temperatures at the start of the interval
        Ts, Tm, Tb, Tg = self.temps(s)
        Tsc = Ts - 273.15
        w, m_slag, liq, fs, mu, rho_s = self.slag_props(s, Tsc)
        superheat = Tsc - liq
        # -- inflows: feeder lag tanks -> furnace
        f_feed = u["feed"].copy(); f_feed[:, J["B:C"]] *= p["th_c"]
        fin = (f_feed + u["flux"]) * dt
        fin[:, J["B:C"]] += np.broadcast_to(np.asarray(u["carbon"], float), (B,)) * dt
        cum[:, SI["feed"], BS] += f_feed * dt; cum[:, SI["flux"], BS] += u["flux"] * dt
        cum[:, SI["carbon"], J["B:C"]] += np.broadcast_to(np.asarray(u["carbon"], float), (B,)) * dt
        h_feed = sp.HF[BS] + sp.CP[BS] * (p["t_feed"][:, None] - T0)
        s.ein[:, 1] += (fin * h_feed).sum(-1)
        x = 1 - np.exp(-dt / np.maximum(p["delay_s"] / 2, 1e-3))[:, None]
        q0 = s.q[:, 0] + fin; out0 = q0 * x; s.q[:, 0] = q0 - out0
        q1 = s.q[:, 1] + out0; enter = q1 * x; s.q[:, 1] = q1 - enter
        # -- mechanical dust from the entering stream
        ug = s.last.get("gas_kmol_s", np.full(B, 0.004)) * sp.R_PA * np.clip(Tg, 600, 2600) / sp.P_STD / self.A_bath
        fd = p["dust0"] * p["th_dust"] * np.clip(ug / 0.5, 0.05, 4) ** 0.8 * np.sqrt(80.0 / p["d50_um"]) * np.where(p["pellet"] > 0.5, 0.35, 1.0)
        fd = np.clip(fd, 0.0, 0.25)
        dust = enter * fd[:, None]
        ixx = J["B:X"]; dust[:, ixx] = np.maximum(dust[:, ixx], enter[:, ixx] * p["x_vol"])   # unresolved matter assumed volatile
        n[:, BS] += enter - dust
        H[:, qB] += ((enter - dust) * h_feed).sum(-1)
        cum[:, SI["mech_dust"], BS] += dust
        cpd = (dust * sp.CP[BS]).sum(-1) * (np.clip(Tg, 298, 2600) - p["t_feed"])
        H[:, qG] -= cpd
        s.eout[:, 0] += (dust * h_feed).sum(-1) + cpd
        # -- electrode carbon and gases in
        el = p["el_kg_mwh"] * P / 3.6e6 * dt / 12.011
        # a graphite crucible supplies carbon to keep a thin char film on the melt
        el = el + p["graphite_vessel"] * np.maximum(0.006 / 12.011 * self.A_bath / 0.0113 - n[:, J["B:C"]], 0) * (1 - np.exp(-dt / 20.0))
        n[:, J["B:C"]] += el; cum[:, SI["electrode"], J["B:C"]] += el
        # lance trim: the regulatory layer backs oxygen off when the char bank is depleted
        bank = np.maximum(n[:, J["B:C"]], 0) * 12.011 / (self.A_bath * 12.0)
        trim = np.where(p["o2_trim"] > 0.5, np.clip(0.15 + 0.85 * bank, 0.15, 1.6), 1.0)
        o2 = np.broadcast_to(np.asarray(u["o2_nm3_h"], float), (B,)) * trim / 22.414 / 3600 * dt
        air = p["air_nm3_h"] / 22.414 / 3600 * dt
        n2 = p["n2_nm3_h"] / 22.414 / 3600 * dt + 0.79 * air
        n[:, J["G:O2"]] += o2 + 0.21 * air; n[:, J["G:N2"]] += n2
        cum[:, SI["gas_in"], J["G:O2"]] += o2 + 0.21 * air; cum[:, SI["gas_in"], J["G:N2"]] += n2
        # (gas enters at 298.15 K: zero enthalpy on this convention)
        # refresh region temperatures after additions
        Tb, cpb = self._temp(H[:, qB], n, BS)
        Tg, _ = self._temp(H[:, qG], n, GS)
        Tbk = np.clip(Tb, 280, 2300); Tsk = np.clip(Ts, 900, 2500); Tmk = np.clip(Tm, 800, 2400); Tgk = np.clip(Tg, 300, 3000)
        # -- electric power split and bed heating
        m_bed = (n[:, BS] * MWB).sum(-1)
        cov = 1 - np.exp(-m_bed / (self.A_bath * 55.0))
        P_bath = Pb * p["arc_bath"]; P_arc_rad = Pb - P_bath
        P_bed = 0.35 * cov * P_bath
        UA = kin["u_bed"] * p["stir"] * self.A_bath * cov + 1e-9
        cpb = np.maximum(cpb, 1e-9)
        Tinf = Tsk + P_bed / UA
        Q_bed = cpb * (Tinf - Tbk) * (1 - np.exp(-UA * dt / cpb))
        Q_bed = np.where(m_bed > 1e-6, Q_bed, 0.0)
        H[:, qB] += Q_bed
        H[:, qS] += P_bath * dt - Q_bed
        s.ein[:, 0] += Pb * dt; s.ein[:, 2] += (P - Pb) * dt
        # -- chemistry stage 1
        T_reg = np.stack([Tbk, Tsk, Tmk, Tsk, Tgk], 1)
        xi = np.zeros((B, rx.NR))
        tk = p["th_kin"]
        k = _BED_K * np.exp(np.clip(-_BED_E * (1 / Tbk[:, None] - 1 / 1273.15), -60, 25))
        k = np.where(_BED_KINETIC, k * tk[:, None], k)
        xi[:, _BED_ID] = (1 - np.exp(-np.minimum(k, 1.0) * dt)) * np.maximum(n[:, _BED_KEY], 0) / _BED_NU
        fluid = 1 / (1 + np.exp(-np.clip((superheat + 15) / 25, -30, 30)))
        Tf = 0.5 * (Tsk + Tbk)
        kd = kin["k_diss"] * p["stir"] * fluid * np.exp(-14000 * (1 / Tf - 1 / 1600.0))
        ds = 1 - np.exp(-np.minimum(kd, 1)[:, None] * dt * _D_REL * np.array([1.] * 6 + [1., 1., 1., 1.] + [1.] * 4))
        xi[:, _DIS_ID] = (1 - np.exp(-np.minimum(kd, 1) * dt))[:, None] * np.maximum(n[:, _DIS_KEY], 0) / 2
        nS = np.maximum(n[:, SS], 0); totS = np.maximum(nS.sum(-1), 1e-12); xS = nS / totS[:, None]
        nMD = np.maximum(n[:, MS_] + n[:, DS], 0); totM = np.maximum(nMD.sum(-1), 1e-12); xM = nMD / totM[:, None]
        V_s = m_slag / rho_s
        nC = np.maximum(n[:, J["B:C"]], 0)
        c_ref = kin["nc_ref"] * self.A_bath / 2.545
        phiC = nC / (nC + c_ref)
        phiC = np.maximum(phiC, kin["gv_phi"] * p["graphite_vessel"])
        # slag / carbon reduction with reversible driving force
        arr = np.exp(-22000 * (1 / Tsk - 1 / 1773.15))
        inv_mu = np.clip((0.35 / mu) ** 0.25, 0.4, 1.8)
        lnK = -(_SC_A + _SC_B * Tsk[:, None]) / (R * Tsk[:, None])
        # manganese is held by copper-rich alloy (Metals 10,1069: most reduced Mn sat in the Cu-rich liquid)
        f_mncu = np.exp(-kin["gmn_cu"] * xM[:, _iM["Cu"]])
        gmc = np.broadcast_to(_SC_GM, (B, len(_SC_GM))).copy(); gmc[:, 4] *= f_mncu
        aM = np.maximum(xM[:, _SC_MI] * gmc, 1e-12)
        x_eq = np.exp(np.clip(_SC_PW * np.log(aM) - lnK, -60, 5)) / _SC_GO
        x_eq = np.where(_SC_GO < 1e-3, np.exp(np.clip(_SC_PW * np.log(aM) - lnK - np.log(_SC_GO) - np.asarray(2.302585 * kin["lg_p"]).reshape(-1, 1), -60, 5)), x_eq)
        kv = kin["k_sc"] * tk * p["stir"] * arr * inv_mu * kin["a_c"] * phiC * self.A_bath / np.maximum(V_s, 1e-9) * fluid
        drive = np.maximum(xS[:, _SC_J - SS.start] - x_eq, 0) * totS[:, None]
        rel = np.broadcast_to(_SC_REL, (B, len(_SC_REL))).copy()
        for i_, k_ in ((3, "r_fe"), (4, "r_mn"), (5, "r_si"), (6, "r_p")):
            rel[:, i_] = kin[k_]
        xi[:, _SC_ID] = (1 - np.exp(-np.minimum(kv, 1)[:, None] * rel * dt)) * drive
        ps = p["p_split"]
        xi[:, RI["C_p2gas"]] = xi[:, RI["C_p2o5"]] * ps; xi[:, RI["C_p2o5"]] *= (1 - ps)
        # aluminothermic with slag oxides
        nAl = np.maximum(n[:, J["B:Al"]], 0)
        fAl = (1 - np.exp(-0.010 * dt * np.clip((Tbk - 900) / 400, 0, 1) * fluid)) * nAl
        aFe, aMn, aSi = xS[:, _iS["FeO"]] * 3, xS[:, _iS["MnO"]] * kin["al_mn"], xS[:, _iS["SiO2"]] * kin["al_si"]
        asum = aFe + aMn + aSi + 0.02
        xi[:, RI["B_alfeo"]] = fAl * aFe / asum / 2; xi[:, RI["B_almno"]] = fAl * aMn / asum / 2; xi[:, RI["B_alsio2"]] = fAl * aSi / asum / 4
        # slag / alloy exchange
        TT = Tsk
        g = th.GAMMA_SLAG; gm = th.GAMMA_METAL
        a_feo = np.maximum(xS[:, _iS["FeO"]] * g["FeO"], 1e-9)
        x_m = np.maximum(n[:, MS_], 0); t_m = np.maximum(x_m.sum(-1), 1e-12); x_m = x_m / t_m[:, None]
        a_fe = np.maximum(x_m[:, _iM["Fe"]] * gm["Fe"], 1e-7)
        ke = kin["k_sm"] * tk * p["stir"] ** 1.5 * arr * inv_mu * self.A_bath / np.maximum(V_s, 1e-9) * fluid
        fe_ = (1 - np.exp(-np.minimum(ke, 1) * dt)) * totS * (t_m > 1e-9)

        def exch(ox, me):
            pw = th.M_PER_OXIDE[ox]
            lnKx = -((th.DG_F["FeO"][0] - th.DG_F[ox][0]) + (th.DG_F["FeO"][1] - th.DG_F[ox][1]) * TT) / (R * TT)
            xe = (x_m[:, _iM[me]] * gm[me]) ** pw * a_feo / a_fe * np.exp(-lnKx) / g[ox]
            d = xS[:, _iS[ox]] - np.minimum(xe, 0.25)
            return fe_ * np.where(d > 0, d, np.maximum(d, -0.15 * xS[:, _iS["FeO"]]))
        for rid, ox, me in (("X_nio", "NiO", "Ni"), ("X_coo", "CoO", "Co"), ("X_cu2o", "Cu2O", "Cu")):
            v = exch(ox, me)
            xi[:, RI[rid]] = v
        # reverse exchange is handled as a negative extent; the limiter needs positive reactants,
        # so reverse extents are bounded here by 5% of the product inventories per step.
        for rid, me, jm in (("X_nio", "Ni", J["M:Ni"]), ("X_coo", "Co", J["M:Co"]), ("X_cu2o", "Cu", J["M:Cu"])):
            v = xi[:, RI[rid]]
            lim = 0.05 * np.minimum(np.maximum(n[:, jm], 0) / 2, np.maximum(n[:, J["S:FeO"]], 0))
            xi[:, RI[rid]] = np.maximum(v, -lim)
        # Mn, Si, P: metal-side driving force
        lnKmn = -((th.DG_F["MnO"][0] - th.DG_F["FeO"][0]) + (th.DG_F["MnO"][1] - th.DG_F["FeO"][1]) * TT) / (R * TT)
        # FeO is the scarce reactant, so Mn and Si exchange relax the slag FeO toward its local
        # equilibrium value (unconditionally stable), capped by supply from the alloy side.
        x_mn_, x_si_ = np.maximum(x_m[:, _iM["Mn"]], 1e-9), np.maximum(x_m[:, _iM["Si"]], 1e-9)
        f_eq = np.minimum(xS[:, _iS["MnO"]] * g["MnO"] * a_fe * np.exp(-lnKmn) / (x_mn_ * gm["Mn"] * f_mncu) / g["FeO"], 0.3)
        v = 1.6 * fe_ * (xS[:, _iS["FeO"]] - f_eq)
        xi[:, RI["X_mn"]] = np.clip(v, -0.02 * np.minimum(np.maximum(n[:, J["S:MnO"]], 0), np.maximum(n[:, J["M:Fe"]], 0)), fe_ * x_mn_)
        lnKsi = -((th.DG_F["SiO2"][0] - 2 * th.DG_F["FeO"][0]) + (th.DG_F["SiO2"][1] - 2 * th.DG_F["FeO"][1]) * TT) / (R * TT)
        f_eq = np.minimum(np.sqrt(xS[:, _iS["SiO2"]] * g["SiO2"] * np.exp(-lnKsi) / (x_si_ * gm["Si"])) * a_fe / g["FeO"], 0.3)
        xi[:, RI["X_si"]] = np.clip(0.5 * fe_ * (xS[:, _iS["FeO"]] - f_eq), 0, 0.6 * fe_ * x_si_)
        lnKp = -((5 * th.DG_F["FeO"][0] - th.DG_F["P2O5"][0]) + (5 * th.DG_F["FeO"][1] - th.DG_F["P2O5"][1]) * TT) / (R * TT)
        xe = np.exp(np.clip(2 * np.log(np.maximum(x_m[:, _iM["P"]] * gm["P"], 1e-12)) + 5 * np.log(a_feo / a_fe) - lnKp - np.log(g["P2O5"]) - 2.302585 * kin["lg_p"], -60, 3))
        xi[:, RI["X_p"]] = fe_ * kin["xp"] * np.maximum(xS[:, _iS["P2O5"]] - xe, 0) * np.clip(a_fe / 0.05, 0, 1)
        nxC = np.maximum(n[:, J["M:C"]], 0)
        xi[:, RI["X_c"]] = fe_ * 0.8 * xS[:, _iS["FeO"]] * np.clip(x_m[:, _iM["C"]] / 0.02, 0, 1)
        xi[:, RI["X_ccoo"]] = fe_ * 0.8 * xS[:, _iS["CoO"]] * np.clip(x_m[:, _iM["C"]] / 0.02, 0, 1)
        xi[:, RI["X_s"]] = fe_ * 0.4 * xS[:, _iS["Li2S"]]
        x_csat = 0.19 * np.clip(x_m[:, _iM["Fe"]] + 0.6 * x_m[:, _iM["Co"]] + 0.5 * x_m[:, _iM["Ni"]] - 1.2 * x_m[:, _iM["Cu"]], 0.005, 1)
        kc = (2.0e-6 + 4e-5 * p["graphite_vessel"]) * phiC * self.A_bath / np.maximum(t_m * 0.0075, 1e-9)
        xi[:, RI["X_cdis"]] = (1 - np.exp(-kc * dt)) * t_m * np.maximum(x_csat - x_m[:, _iM["C"]], 0) * (t_m > 1e-9)
        # volatilisation: gas-film flux with an arc hot spot
        lng = kin["lig_0"] - (kin["lig_si"] * xS[:, _iS["SiO2"]] + kin["lig_al"] * xS[:, _iS["Al2O3"]] - kin["lig_ca"] * xS[:, _iS["CaO"]]) * 1873.0 / Tsk
        aLi = np.maximum(xS[:, _iS["Li2O"]], 1e-9) * np.exp(lng)
        Ths = Tsk + kin["hot_dT"] * np.clip(P_bath / self.A_bath / 400.0, 0, 1.5)

        def pli(T, red):
            dg = th.DG_F["CO"][0] - th.DG_F["Li2O"][0] + (th.DG_F["CO"][1] - th.DG_F["Li2O"][1]) * T
            return np.minimum(np.sqrt(np.exp(np.clip(-dg / (R * T), -60, 4)) * aLi) * red, 0.6)
        kg = kin["k_li"] * p["stir"] * (1 - 0.6 * cov) * sp.P_STD / (sp.R_PA * Tsk)
        hf_ = kin["hot_f"]
        p_ts = pli(Tsk, 1.0); p_hs = pli(Ths, 1.0)
        flux_li = kg * self.A_bath * ((1 - hf_) * p_ts + hf_ * 3 * p_hs) * dt / 2 * fluid
        xi[:, RI["V_li2o"]] = flux_li * phiC
        dgf = th.DG_F["FeO"][0] - th.DG_F["Li2O"][0] + (th.DG_F["FeO"][1] - th.DG_F["Li2O"][1]) * Ths
        p_fe = np.minimum(np.sqrt(np.exp(np.clip(-dgf / (R * Ths), -60, 4)) * aLi * a_fe / a_feo), 0.6)
        xi[:, RI["V_li2ofe"]] = kg * self.A_bath * hf_ * 3 * p_fe * dt / 2 * (1 - phiC) * fluid * (t_m > 1e-9)
        plif = np.minimum(np.exp(-147000 / R * (1 / Ths - 1 / 1949.0)), 2.0) * xS[:, _iS["LiF"]]
        xi[:, RI["V_lif"]] = kg * self.A_bath * plif * dt * kin["k_lif"] * fluid
        # lance oxygen
        o2b = o2 * p["o2_eff"]
        xc = np.minimum(phiC ** 0.5, 1.0) * np.where(nC > 1e-9, 1, 0)
        xi[:, RI["O_c"]] = o2b * xc
        rest = o2b * (1 - xc)
        wf, wc, wn = x_m[:, _iM["Fe"]], 0.25 * x_m[:, _iM["Co"]], 0.05 * x_m[:, _iM["Ni"]]
        ws = np.maximum(wf + wc + wn, 1e-9)
        xi[:, RI["O_fe"]] = rest * wf / ws; xi[:, RI["O_co"]] = rest * wc / ws; xi[:, RI["O_ni"]] = rest * wn / ws
        s.n = n
        xi1 = self._apply(s, xi, T_reg)
        n = s.n
        # -- chemistry stage 2: secondary gas reactions
        xi = np.zeros((B, rx.NR))
        hfg = np.maximum(n[:, J["G:HF"]], 0)
        cap = 0.70 * hfg / 2
        fo = np.maximum(n[:, J["B:Li2O"]], 0); fc = np.maximum(n[:, J["B:Li2CO3"]], 0)
        xi[:, RI["B_hfcap"]] = cap * fo / (fo + fc + 1e-12); xi[:, RI["B_hfcap2"]] = cap * fc / (fo + fc + 1e-12)
        kb = 0.03 * np.exp(np.clip(-25000 * (1 / Tbk - 1 / 1273.15), -40, 8)) * tk
        fb = (1 - np.exp(-kb * 25.0)) * (nC > 1e-9)
        xi[:, RI["B_boud"]] = fb * xi1[:, RI["B_calc"]] * 0.8
        xi[:, RI["B_wgas"]] = fb * xi1[:, RI["B_dry"]] * 0.5 * np.clip((Tbk - 900) / 400, 0, 1)
        # CO utilisation by oxides still in the charge (Metals 10,1069 eqs. 1-2, plus NiO and CoO)
        co_new = np.maximum(xi1 @ rx.NU[:, J["G:CO"]], 0)
        ox4 = np.maximum(n[:, _K_J], 0)
        otot = ox4 @ np.array([0.5, 1., 1., 1.])
        take = np.minimum(kin["co_util"] * co_new * (1 - fb * 0.6), 0.5 * otot) / np.maximum(otot, 1e-15)
        xi[:, _K_ID] = ox4 * np.array([0.5, 1., 1., 1.]) * take[:, None]
        o2l = np.maximum(n[:, J["G:O2"]], 0) * 0.97
        co, h2 = np.maximum(n[:, J["G:CO"]], 0), np.maximum(n[:, J["G:H2"]], 0)
        pot = (co + h2) / 2 + 1e-15
        ex = np.minimum(o2l, 0.97 * pot)
        xi[:, RI["G_co"]] = ex * co / 2 / pot; xi[:, RI["G_h2"]] = ex * h2 / 2 / pot
        xi2 = self._apply(s, xi, T_reg)
        n = s.n; H = s.H
        s.xi += xi1 + xi2
        # -- transport: dissolution and melting of the charge
        dn = np.maximum(n[:, _D_FROM], 0) * ds
        h = (dn * (sp.HF[_D_FROM] + sp.CP[_D_FROM] * (Tbk[:, None] - T0))).sum(-1)
        n[:, _D_FROM] -= dn; n[:, _D_TO] += dn
        fm = 1 - np.exp(-kin["k_melt"] * fluid * dt / (1 + np.exp(-np.clip((Tf - 1480) / 45, -30, 30))))
        dm = np.maximum(n[:, _MM_FROM], 0) * fm[:, None]
        h += (dm * (sp.HF[_MM_FROM] + sp.CP[_MM_FROM] * (Tbk[:, None] - T0))).sum(-1)
        n[:, _MM_FROM] -= dm; n[:, _MM_TO] += dm
        H[:, qB] -= h; H[:, qS] += h
        # -- droplet settling
        zm, zs, _ = vs.levels((n[:, MS_] * MWM).sum(-1), m_slag, (n[:, DS] * MWM).sum(-1), rho_s, p["d"])
        phi_d = np.clip((n[:, DS] * MWM).sum(-1) / vs.RHO_METAL / np.maximum(V_s, 1e-9), 0, 0.4)
        d_eff = kin["d_drop_um"] * (1 + kin["coal"] * phi_d)                 # collision-coalescence growth with loading
        v_set = np.minimum(vs.stokes(d_eff, mu, rho_s, np.minimum(phi_d, 0.12)), 0.02)
        fset = 1 - np.exp(-v_set / np.maximum(zs, 0.01) * dt)
        m_dr = np.maximum((n[:, DS] * MWM).sum(-1), 1e-12)
        fset = fset * np.clip(1 - kin["c_ent"] * m_slag / m_dr, 0, 1)            # a fine tail stays entrained in the slag
        dd = np.maximum(n[:, DS], 0) * fset[:, None]
        hd = (dd * (sp.HF[DS] + sp.CP[DS] * (Tsk[:, None] - T0))).sum(-1)
        n[:, DS] -= dd; n[:, MS_] += dd; H[:, qS] -= hd; H[:, qM] += hd
        # -- slag/alloy heat exchange (exact two-body relaxation)
        cs = (n[:, SS] * CPS).sum(-1) + (n[:, DS] * sp.CP[DS]).sum(-1); cm = (n[:, MS_] * sp.CP[MS_]).sum(-1)
        Ts2, _ = self._temp(H[:, qS], n, slice(SS.start, DS.stop)); Tm2, _ = self._temp(H[:, qM], n, MS_)
        ok = (cm > 1e-6) & (cs > 1e-6)
        ce = cs * cm / np.maximum(cs + cm, 1e-12)
        Q = np.where(ok, ce * (Ts2 - Tm2) * (1 - np.exp(-kin["u_sm"] * p["stir"] * self.A_bath * dt / np.maximum(ce, 1e-9))), 0.0)
        H[:, qS] -= Q; H[:, qM] += Q
        # -- walls
        Tw0 = s.Tw[..., 0]
        # slag zone: natural-convection film plus freeze lining
        Tfz = liq + 273.15 - 25.0
        m_z = (n[:, ZS] * MWS).sum(-1)
        a_sw = np.pi * p["d"] * np.maximum(zs, 0.0)
        A0 = area[:, 0]
        dz = m_z / 2800.0 / A0
        dT = np.maximum(Tsk - Tfz, 1.0)
        ra = 9.81 * 1e-4 * dT * rho_s ** 2 * 1200.0 / np.maximum(mu * 1.0, 1e-6)
        hw = 0.18 * 1.0 * ra ** (1 / 3) * p["stir"] * 1e-3               # kW/m2K, k_liq = 1 W/mK
        Gfz = 1 / (dz / (p["k_frz"] * 1e-3 * A0) + 1 / Gh[:, 0])          # kW/K
        frozen = m_z > 1e-6
        # bare wall: series film + half node
        wet = np.clip(a_sw / A0, 0.05, 1.0)
        Gbare = 1 / (1 / (hw * A0 * wet + 1e-12) + 1 / Gh[:, 0])
        Tsurf = Tsk - Gbare * (Tsk - Tw0[:, 0]) / (hw * A0 * wet + 1e-12)
        use_fz = (frozen | (Tsurf < Tfz)) & (p["graphite_vessel"] < 0.5)
        q_bath = np.where(use_fz, hw * A0 * wet * (Tsk - Tfz), 0.0)
        G0 = np.where(use_fz, Gfz, Gbare); Th0 = np.where(use_fz, Tfz, Tsk)
        # hearth: alloy film + half node
        a1 = area[:, 1]
        Gm = 1 / (1 / (0.9 * a1) + 1 / Gh[:, 1]) * (cm > 1e-6)
        # roof and freeboard wall: exposed-bath radiation + arc radiation + gas convection
        a2 = area[:, 2]
        Tr = np.clip(Tw0[:, 2], 300, 2600)
        hr = p["epsilon"] * sp.SIGMA * (Tsk ** 2 + Tr ** 2) * (Tsk + Tr) * self.A_bath * (1 - 0.85 * cov)
        Gr = 1 / (1 / np.maximum(hr, 1e-9) + 1 / Gh[:, 2])
        ng = n[:, GS]; cg = (ng * sp.CP[GS]).sum(-1)
        Tg2, _ = self._temp(H[:, qG], n, GS)
        ntu = 0.05 * a2 * dt / np.maximum(cg, 1e-9)
        Q_gw = cg * (Tg2 - Tr) * (1 - np.exp(-np.minimum(ntu, 50))) * 0.55
        H[:, qG] -= Q_gw
        Q_src = np.zeros((B, 3)); Q_src[:, 2] = P_arc_rad * dt * 0.62 + Q_gw
        H[:, qS] += P_arc_rad * dt * 0.38                                  # re-radiated back to the bath
        Gh_all = np.stack([G0, Gm, Gr], 1); Th_all = np.stack([Th0, Tm2, Tsk], 1)
        rhs = s.Tw.copy()
        g0 = aw[..., 0] * Gh_all
        rhs[..., 0] += g0 * Th_all + Q_src / C_w[..., 0]
        rhs[..., -1] += aw[..., -1] * Gc * p["t_water"][:, None]
        y = np.einsum("bwij,bwj->bwi", self._winv, rhs)
        z = self._winv[..., 0]
        Tn = y - z * (g0 * y[..., 0] / (1 + g0 * z[..., 0]))[..., None]
        s.Tw = Tn
        Q_hot = Gh_all * (Th_all - Tn[..., 0]) * dt                        # kJ into each wall
        Q_cool = Gc * (Tn[..., -1] - p["t_water"][:, None]) * dt
        H[:, qM] -= Q_hot[:, 1]; H[:, qS] -= Q_hot[:, 2]
        # radiation to openings, water-cooled ports and electrode seals, plus the bounded learned
        # heat-loss residual q_ml (kW, zero in physics-only mode)
        Q_open = p["open_frac"] * p["th_loss"] * self.A_bath * sp.SIGMA * (Tsk ** 4 - 330.0 ** 4) * (1 - 0.5 * cov) * dt + p["q_ml"] * dt
        H[:, qS] -= Q_open; s.eout[:, 7] += Q_open
        s.eout[:, 3] += Q_cool[:, 0]; s.eout[:, 4] += Q_cool[:, 1]; s.eout[:, 5] += Q_cool[:, 2]
        # freeze lining growth / remelt: latent heat closes the interface balance
        Lf = 420.0                                                          # kJ/kg effective latent + sensible
        dmz = np.where(use_fz, (Q_hot[:, 0] * wet - q_bath * dt) / Lf, 0.0)
        dmz = np.clip(dmz, -m_z, 0.10 * m_slag)
        # heat actually drawn from the slag liquid
        nS = np.maximum(n[:, SS], 0); msl = np.maximum((nS * MWS).sum(-1), 1e-12)
        frz = np.maximum(dmz, 0) / msl; mel = np.maximum(-dmz, 0) / np.maximum(m_z, 1e-12)
        dS = nS * frz[:, None]; dZ = np.maximum(n[:, ZS], 0) * mel[:, None]
        hS = (dS * (HFS + CPS * (Tsk[:, None] - T0))).sum(-1)
        hZ = s.H[:, qZ] * mel
        n[:, SS] += dZ - dS; n[:, ZS] += dS - dZ
        latent = Lf * np.maximum(dmz, 0)
        H[:, qS] += hZ - hS
        H[:, qZ] += hS - hZ - latent
        H[:, qS] -= Q_hot[:, 0] - latent                                   # exact by construction
        # -- refractory attack where there is no protective layer
        Rx = sg.r_index(w)
        mgo = w["MgO"]; sat = sg.mgo_two_hour(Rx) * 1.25
        thin = np.exp(-dz / 0.004)
        wear = kin["k_wear"] * p["attack"] * np.maximum(sat - mgo, 0) / 100 * rho_s * a_sw * thin * np.exp(-20000 * (1 / Tsk - 1 / 1723.0)) * p["stir"] * dt * (1 - p["graphite_vessel"])
        nw = wear / sp.MW[J["S:MgO"]]
        n[:, J["S:MgO"]] += nw; cum[:, SI["refractory"], J["B:MgO"]] += nw
        hwm = nw * sp.HF[J["B:MgO"]]; H[:, qS] += hwm; s.ein[:, 3] += hwm
        s.wear_kg += wear
        s.tw = np.maximum(s.tw - wear / (p["rho_w"] * np.maximum(a_sw, 0.01 * A0)), 0.01)
        # -- gas flush: hold the freeboard at one atmosphere
        ntot = np.maximum(n[:, GS].sum(-1), 1e-15)
        Tg3, _ = self._temp(H[:, qG], n, GS); Tg3 = np.clip(Tg3, 300, 3000)
        Vg = self.A_bath * np.maximum(p["h"] - zm - zs, 0.1 * p["h"])
        hold = sp.P_STD * Vg / (sp.R_PA * Tg3)
        fo_ = np.clip(1 - hold / ntot, 0, 1)
        og = np.maximum(n[:, GS], 0) * fo_[:, None]
        Hg = H[:, qG] * fo_
        n[:, GS] -= og; H[:, qG] -= Hg
        cum[:, SI["offgas"], GS] += og; s.eout[:, 1] += Hg
        s.t += dt
        s.last = dict(gas_kmol_s=og.sum(-1) / dt, xi1=xi1, xi2=xi2, liq=liq, mu=mu, rho=rho_s, fs=fs, w=w, zs=zs, zm=zm, dz=dz, hw=hw,
                      cov=cov, Tg=Tg3, q_cool=Q_cool / dt, q_open=Q_open / dt, o2=o2 * 22.414 * 3600 / dt, q_hot=Q_hot / dt, R=Rx, wear=wear / dt * 3600, v_set=v_set, d_eff=d_eff, dust_kg_h=(dust * MWB).sum(-1) / dt * 3600,
                      og=og / dt, aLi=aLi, a_feo=a_feo, a_fe=a_fe, a_coo=xS[:, _iS["CoO"]] * g["CoO"], a_co=x_m[:, _iM["Co"]] * gm["Co"], phiC=phiC, p_li=p_hs, Pb=Pb, P=P, fluid=fluid, q_bed=Q_bed / dt, m_bed=m_bed, xM=xM, fd=fd, dt=dt)
        return s

    # ---------------------------------------------------------------- taps
    def tap(self, s: State, which: str, mask, heel=None):
        """Drain to the heel using the composition at the event.  Returns kg tapped."""
        mask = np.broadcast_to(mask, (self.B,)).astype(float)
        p = self.p
        if which == "metal":
            m = (s.n[:, MS_] * MWM).sum(-1); target = p["heel_m"] if heel is None else heel
            f = np.clip((m - target) / np.maximum(m, 1e-9), 0, 1) * p["drain"] * mask
            out = s.n[:, MS_] * f[:, None]
            s.n[:, MS_] -= out; s.cum[:, SI["alloy_tap"], MS_] += out
            h = s.H[:, qM] * f; s.H[:, qM] -= h; s.eout[:, 2] += h
            s.tap_m += (out * MWM).sum(-1)
            return (out * MWM).sum(-1), out
        sl = slice(SS.start, DS.stop)
        m = (s.n[:, SS] * MWS).sum(-1); target = p["heel_s"] if heel is None else heel
        f = np.clip((m - target) / np.maximum(m, 1e-9), 0, 1) * p["drain"] * mask
        out = s.n[:, sl] * f[:, None]
        s.n[:, sl] -= out; s.cum[:, SI["slag_tap"], sl] += out
        h = s.H[:, qS] * f; s.H[:, qS] -= h; s.eout[:, 6] += h
        kg = (out * sp.MW[sl]).sum(-1)
        s.tap_s += kg
        return kg, out

    # ---------------------------------------------------------------- closures
    def mass_residual(self, s: State):
        """kg residual of every element since t0: in - out - change of inventory."""
        nin = s.cum[:, :len(STREAMS_IN)].sum(1); nout = s.cum[:, len(STREAMS_IN):].sum(1)
        return ((s.n0 + nin - nout - self._inventory(s)) @ sp.A) * sp.ME

    def energy_residual(self, s: State):
        """kJ residual of the furnace control volume since t0."""
        return s.E0 + s.ein[:, 0] + s.ein[:, 1] + s.ein[:, 3] - s.eout.sum(-1) - self._energy(s)
