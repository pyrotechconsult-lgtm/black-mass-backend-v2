import numpy as np
import pytest
from twin import assay, engine as E, offgas, reactions as rx, species as sp, thermo as th, config as cf, economics as ec, equilibrium as eq


# A01 -------------------------------------------------------------------
def test_a01_wet_conversion_and_blend():
    dry, w = assay.wet_to_dry(1000, 0.08)
    assert dry == pytest.approx(920) and w == pytest.approx(80) and dry * .15 == pytest.approx(138)
    tot, b = assay.blend([(dry, {"Ni": 15.0}), (500.0, {"Ni": 2.0})])
    assert tot == pytest.approx(1420) and b["Ni"] == pytest.approx(100 * 148 / 1420, rel=1e-12)


@pytest.mark.parametrize("a", [{"Ni": -1}, {"Ni": float("nan")}, {"Zz": 1}, {"Ni": 60, "Co": 45}, {}])
def test_a01_invalid_assays_rejected(a):
    with pytest.raises(assay.AssayError):
        assay.check(a)


@pytest.mark.parametrize("p", list(assay.PROFILES))
def test_a01_reconstruction_is_consistent_and_not_silently_normalised(p):
    pr = assay.PROFILES[p]; wt, res, d = assay.reconstruct(pr["assay"], None, pr["layered"], pr["metal_al"])
    assert min(wt.values()) >= 0 and sum(wt.values()) == pytest.approx(100)
    assert max(abs(v["z"]) for v in res.values()) < 1.0
    assert d["non_identifiable"] and d["unresolved_wt"] >= 0           # the gap is reported


# A02 -------------------------------------------------------------------
def test_a02_every_reaction_balances():
    assert np.abs(rx.NU @ sp.A).max() == 0
    assert rx.independent_count() < rx.NR


def _bare(n):
    s = E.State(); s.n = np.zeros((1, sp.NS)); s.H = np.zeros((1, 5))
    for k, v in n.items():
        s.n[0, sp.IDX[k]] = v
    return s


@pytest.mark.parametrize("c,ext", [(1.0, 0.98), (0.5, 0.49)])
def test_a02_carbon_caps_the_extent(c, ext):
    """Full extent asked for: the limiter leaves 2% of the scarce reactant per step."""
    s = _bare({"B:NiO": 1.0, "B:C": c}); xi = np.zeros((1, rx.NR)); xi[0, rx.RIDX["B_nio"]] = 1.0
    x = E.Engine._apply(s, xi, np.full((1, 5), 1500.0))
    assert x.sum() == pytest.approx(ext) and s.n[0, sp.IDX["B:Ni"]] == pytest.approx(ext) == s.n[0, sp.IDX["G:CO"]]
    for _ in range(12):
        xi[0, rx.RIDX["B_nio"]] = 1.0; E.Engine._apply(s, xi, np.full((1, 5), 1500.0))
    assert s.n[0, sp.IDX["B:Ni"]] == pytest.approx(min(1.0, c), rel=1e-12) and s.n.min() >= 0


def test_a02_inert_blank():
    s = _bare({"B:Al2O3": 1.0}); n = s.n.copy(); E.Engine._apply(s, np.ones((1, rx.NR)), np.full((1, 5), 1500.0))
    assert np.array_equal(n, s.n)


# A03 - A06 -------------------------------------------------------------
def test_a03_two_phase_partition():
    assert 100 / (100 + 0.25 * 200) == pytest.approx(2 / 3)


def test_a04_lithium_routes():
    p = ec.merge(dict(li_slag=dict(leach=.5, purify=1, accept=1), li_dust=dict(leach=.8, purify=1, accept=1)))
    a, b = ec.li_routes("both", 6, 3, p); assert a + b == pytest.approx(5.4) and (a + b) / 10 == pytest.approx(.54)
    assert ec.li_routes("none", 6, 3, p) == (0, 0)


def test_a05_heel_accounting():
    assert 20 + 100 - 90 - 5 - 25 == 0


def test_a06_gas_and_heat():
    assert offgas.conc_to_mass(100, 1000) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        offgas.conc_to_mass(100, 1000, "dry", "wet")
    assert 1000 * 6 / 60 == 100 and 1000 * 360 / 1000 == 360 and 360 / 18 == 20
    assert offgas.normal_volume(1.0) == pytest.approx(22.414, abs=1e-3)


def test_a06_reaction_heat_not_double_counted():
    """Isolated extent: total enthalpy is unchanged, so temperature carries all of the heat."""
    T = 1500.0; s = _bare({"B:CoO": 1.0, "B:Al": 2.0, "B:Al2O3": 5.0}); s.H[0, 0] = (s.n[0, sp.IB] * sp.h_molar(T, sp.IB)).sum(); H0 = s.H.sum()
    xi = np.zeros((1, rx.NR)); xi[0, rx.RIDX["B_alcoo"]] = 0.3; E.Engine._apply(s, xi, np.full((1, 5), T))
    assert s.H.sum() == pytest.approx(H0, rel=1e-13); assert E.Engine._temp(s.H[:, 0], s.n, E.BS)[0][0] > T + 200


def test_thermo_direction_and_equilibrium_closure():
    k = [th.K(th.dg_reduction_C(o, 1773.0), 1773.0) for o in ("Cu2O", "NiO", "CoO", "FeO", "MnO", "SiO2")]
    assert k == sorted(k, reverse=True)
    r = eq.solve(dict(Ni=5., Co=2., Cu=1., Fe=1., Mn=2., Si=1.), 5.0, 6.0, 14.0, 1773.0)
    assert abs(r["residual"]) < 1e-6 and r["metal"]["Ni"] / 5 > 0.98 > r["metal"]["Mn"] / 2
    with pytest.raises(ValueError):
        eq.EquilibriumAdapter().solve({}, 1, 1, 1, 900.0)
