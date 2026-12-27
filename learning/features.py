"""Feature schema for the heat-loss residual.  Only quantities known at prediction time."""
FEATURES = [
    dict(name="bath_degC", unit="C", lo=1380, hi=1720), dict(name="power_density", unit="kW/m2", lo=100, hi=900), dict(name="cover", unit="-", lo=0.0, hi=1.0),
    dict(name="r_index", unit="-", lo=0.5, hi=12.0), dict(name="ln_mu", unit="ln Pa s", lo=-5, hi=3), dict(name="gas_flux", unit="Nm3/h/m2", lo=20, hi=600),
]
NAMES = [f["name"] for f in FEATURES]


def vector(eng, s, bath_degC=None):
    import numpy as np
    L = s.last; A = eng.A_bath
    T = eng.temps(s)[0] - 273.15 if bath_degC is None else np.full(eng.B, bath_degC)
    return np.stack([T, L["P"] / A, L["cov"], L["R"], np.log(L["mu"]), L["gas_kmol_s"] * 3600 * 22.414 / A], 1)
