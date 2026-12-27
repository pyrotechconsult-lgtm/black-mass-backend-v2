import copy
import numpy as np
import pytest
from twin import timeline as tl, config as cf, species as sp, engine as E, vessel as vs
from control import optimize, validate, fallback, closedloop
from learning import infer
from estimation.reconcile import reconcile


@pytest.fixture(scope="module")
def run():
    R = tl.run(dict(duration_h=8)); return R, tl.summarise(R)


def prev(c):
    return dict(power=c["power_kw"], o2=c["o2_nm3_h"], flux=c["flux_kg_h"], feed=c["feed_kg_h"], carbon=c["carbon_kg_h"])


@pytest.mark.parametrize("sc", [dict(), dict(profile="LFP"), dict(profile="LCO", furnace_type="ac_arc"), dict(preset="commercial", feed_kg_h=3000, power_kw=3300, flux_kg_h=330, carbon_kg_h=45), dict(preset="pilot", feed_kg_h=300, power_kw=450, flux_kg_h=33, carbon_kg_h=5, sidewall="copper"), dict(moisture_pct=8, limestone=True, cuo_kg_h=200)])
def test_a08_mass_and_energy_close(sc):
    R = tl.run({**sc, "duration_h": 6}); s, e = R["state"], R["eng"]; S = tl.summarise(R)
    assert max(r["closure"] for r in S["matrix"]) < 1e-8 and s.n.min() >= 0
    assert abs(e.energy_residual(s)[0]) / s.ein[0, 0] < 1e-8


def test_a08_step_halving_converges():
    T = {dt: np.array([r["T_slag"] for r in tl.run(dict(duration_h=4, dt_s=dt), record_s=600)["series"]][1:]) for dt in (60, 30, 15)}
    e1, e2 = np.abs(T[60] - T[15]).max(), np.abs(T[30] - T[15]).max()
    assert e2 < e1 and e2 < 6.0


def test_a07_heel_is_not_production(run):
    R, S = run; al = S["streams"]["alloy_tap"]["elements"]["Ni"]; d = S["inventory"]["alloy stock"]
    assert S["quantities"]["alloy_el"]["Ni"] == pytest.approx(al + d["end"]["Ni"] - d["start"]["Ni"])


def test_a07_tap_moves_inventory_once():
    c, e, s = cf.build(dict()); m0 = (s.n[0, E.MS_] * E.MWM).sum(); s.n[0, E.MS_] *= 2; kg, _ = e.tap(s, "metal", True)
    assert (s.n[0, E.MS_] * E.MWM).sum() + kg[0] == pytest.approx(2 * m0)


def test_a07_replay_is_deterministic():
    a = tl.run(dict(duration_h=2))["series"][-1]; b = tl.run(dict(duration_h=2))["series"][-1]; assert a == b


def test_a09_ml_guards():
    good = np.array(infer.card()["mean"])
    assert infer.correction(good, "NMC", 1250)[1]["g"] == 1
    assert infer.correction(good, "NMC", 1250, enabled=False) == (0.0, dict(g=0.0, reason="DISABLED"))
    assert infer.correction(good * 5, "NMC", 1250)[1]["reason"] == "OOD"
    assert infer.correction(good, "LFP", 1250)[1]["reason"] == "UNSUPPORTED_FAMILY"
    assert infer.correction(good, "NMC", 1250, today="2030-01-01")[1]["reason"] == "EXPIRED"
    assert infer.correction(good * np.nan, "NMC", 1250)[1]["reason"] == "MISSING_FEATURE"


def test_a09_lfp_has_no_nickel_recovery():
    S = tl.summarise(tl.run(dict(profile="LFP", duration_h=2))); assert S["kpi"]["rec"]["Ni"] is None and S["kpi"]["rec"]["Co"] is None


def test_a10_mpc_respects_limits_and_reoptimises():
    R = tl.run(dict(duration_h=1)); c, s = R["cfg"], R["state"]; p = prev(c)
    a = optimize.solve(c, s, p, 1.0, R["prices"]); assert a["status"] == "OPTIMAL" and validate.check(c, s, p, a, 1.0)[0]
    assert abs(a["first"]["power"] - p["power"]) <= a["limits"]["power_ramp"] + 1e-6
    c2 = {**c, "tariff_inr_kwh": 60.0}; b = optimize.solve(c2, s, p, 1.0, R["prices"]); assert b["best"]["J"] != a["best"]["J"] and b["best"]["terms"]["kwh"] <= a["best"]["terms"]["kwh"] + 1e-9


def test_a10_empty_feasible_set_returns_null():
    R = tl.run(dict(duration_h=1)); c = {**R["cfg"], "target_c": 1300.0}
    a = optimize.solve(c, R["state"], prev(c), 1.0, R["prices"]); assert a["status"] == "INFEASIBLE" and a["first"] is None


def test_a10_validator_rejects_bad_sequences():
    R = tl.run(dict(duration_h=1)); c, s = R["cfg"], R["state"]; p = prev(c); a = optimize.solve(c, s, p, 1.0, R["prices"])
    b = copy.deepcopy(a); b["sequence"]["power"][0] = p["power"] * 1.5; assert not validate.check(c, s, p, b, 1.0)[0]
    b = copy.deepcopy(a); b["sequence"]["o2"][1] = float("nan"); assert not validate.check(c, s, p, b, 1.0)[0]


@pytest.mark.parametrize("fault", ["analyzer_loss", "cooling_anomaly", "stale_critical", "comms_loss", "high_moisture", "gas_train_outage"])
def test_a11_guards_withhold(fault):
    c = cf.resolve(dict(fault=fault)); from twin import assay as asy
    assert fallback.guards(c, asy.flags(c["assay"], c["moisture_pct"], c["chem"]))


def test_a11_solver_timeout_is_null():
    R = tl.run(dict(duration_h=1, fault="solver_timeout")); a = optimize.solve(R["cfg"], R["state"], prev(R["cfg"]), 1.0, R["prices"])
    assert a["status"] == "TIMEOUT" and a["first"] is None


def test_a12_cost_audit():
    from twin import economics as ec
    assert 1200 * 8 == 9600
    R = tl.run(dict(duration_h=2, power_kw=1200)); S = tl.summarise(R); e = [x for x in S["economics"]["lines"] if x["item"] == "Electricity"][0]
    assert -e["amount"] / S["kpi"]["dry_feed_t"] == pytest.approx(9600, rel=1e-3)
    assert S["economics"]["net"] == pytest.approx(sum(x["amount"] for x in S["economics"]["lines"]), abs=0.05)


def test_reconciliation_closes_and_flags():
    r = reconcile([100, 90, 5, 1], [1, 1, .2, .1], [1, -1, -1, -1]); assert r["x"] @ np.array([1, -1, -1, -1]) == pytest.approx(0, abs=1e-9)
    assert reconcile([100, 60, 5, 1], [1, 1, .2, .1], [1, -1, -1, -1])["gross_error"]


def test_closed_loop_beats_hold_on_energy_and_estimates_mismatch():
    q = closedloop.compare(dict(duration_h=3), modes=("hold", "mpc")); h, m = q["table"]
    assert m["sec_matched"] < h["sec_matched"] and m["iae"] < h["iae"] and m["advice"] == 1.0
    e = q["runs"]["mpc"]["observations"][-1]["est"]; assert 1.0 < e["th_loss"] < 1.25 and 1.0 < e["th_c"] < 1.12


def test_higher_recovery_can_cost_money():
    """A hotter bath recovers more nickel yet earns less once energy and lithium loss are counted."""
    a = tl.summarise(tl.run(dict(control="pi", target_c=1500))); b = tl.summarise(tl.run(dict(control="pi", target_c=1600, start_c=1500)))
    assert b["kpi"]["rec"]["Ni"] > a["kpi"]["rec"]["Ni"] and b["economics"]["net_per_t"] < a["economics"]["net_per_t"]
