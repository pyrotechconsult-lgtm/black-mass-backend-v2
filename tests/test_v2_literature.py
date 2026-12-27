"""Checks added with revision 2: pretreatment, evidence layer, targets and the published-case scores."""
import json
from pathlib import Path
import pytest
from twin import config as cf, evidence as ev, slag as sg, timeline as tl
from validation import fit as F
from conftest import FIX

RES = json.loads((Path(F.__file__).parent / "results.json").read_text())


@pytest.fixture(scope="module")
def pre():
    return tl.summarise(tl.run(dict(duration_h=4, control="pi", li_pre_pct=55, c_removed_pct=40)))


def test_pretreatment_balances_per_kg_charged():
    a = cf.resolve({})["assay"]; c = cf.resolve(dict(li_pre_pct=55, c_removed_pct=50)); p = c["pre"]; b = c["assay"]
    for e in ("Ni", "Co", "Mn", "P", "F"):
        assert b[e] / 100 == pytest.approx(a[e] / 100 * p["purchased_kg"], rel=1e-9)
    assert b["Li"] / 100 + p["li_kg"] == pytest.approx(a["Li"] / 100 * p["purchased_kg"], rel=1e-9)
    assert b["C"] / 100 + p["c_kg"] + p["li_kg"] * 12.011 / 13.88 == pytest.approx(a["C"] / 100 * p["purchased_kg"], rel=1e-9)
    assert p["purchased_kg"] > 1 and sum(b.values()) < 100.5


def test_pretreatment_is_applied_once():
    c = cf.resolve(dict(li_pre_pct=55)); again = cf.resolve(c); assert again["assay"]["Li"] == c["assay"]["Li"] and again["pre"] == c["pre"]


def test_pretreated_campaign_closes_and_pays_for_its_steps(pre):
    assert pre["kpi"]["mass_closure"] < 1e-8 and pre["kpi"]["heat_closure"] < 1e-8
    it = {x["item"]: x["amount"] for x in pre["economics"]["lines"]}
    assert it["Early lithium recovery step"] < 0 and it["Graphite removal step"] < 0 and it["Li recovered before smelting (elemental)"] > 0
    base = tl.summarise(tl.run(dict(duration_h=4, control="pi"))); b = {x["item"]: x["amount"] for x in base["economics"]["lines"]}
    assert it["Black mass purchase"] < b["Black mass purchase"]              # more material is bought per tonne charged
    assert pre["kpi"]["li_saleable_pct"] > base["kpi"]["li_saleable_pct"]


def test_targets_and_low_lithium_case():
    pr = dict(downstream_yield=dict(Ni=.97, Co=.95, Cu=.95), li_slag=dict(leach=.9, purify=.85, accept=.95), li_pre=dict(purify=.85, accept=.95))
    dl = {e: dict(alloy=98., input_kg=1.) for e in ("Ni", "Co", "Cu")}; t = ev.targets(dl, 60.0, pr)
    r = {x["metal"]: x for x in t["eu"][0]["rows"]}; assert r["Ni"]["meets"] and r["Li"]["meets"] and r["Li"]["target"] == 50
    assert not {x["metal"]: x for x in t["eu"][1]["rows"]}["Li"]["meets"] and t["li_low"] == pytest.approx(69 * .72675, abs=.1)


def test_second_alloy_screen():
    assert ev.two_alloys(dict(Cu=50, Co=30, Fe=8, Ni=10))["likely"] and not ev.two_alloys(dict(Cu=8, Co=20, Ni=66))["likely"]
    t = ev.two_alloys(dict(Cu=50, Co=30, Fe=8, Ni=10)); assert t["co_rich"]["Co"] > t["cu_rich"]["Co"] and t["cu_rich"]["Cu"] > t["co_rich"]["Cu"]


def test_every_reference_resolves():
    lib = ev.library(); ids = {r["id"] for r in lib["references"]}
    assert all(r["url"].startswith("https://") and r["seen"] in ("full", "extract", "abstract") for r in lib["references"])
    assert all(p["ref"] in ids for p in lib["parameters"]) and [r["n"] for r in lib["references"]] == list(range(1, len(ids) + 1))


def test_two_patent_windows():
    import numpy as np
    rows = sg.window_checks({k: np.array([10.0]) for k in sg.OX}); assert {r["patent"][-7:] for r in rows} == {"661,638", "438,209"}


def test_lithium_loss_grows_with_temperature_and_time_of_exposure():
    lo, hi = F.simulate("E2")["Li_slagging"][0], F.simulate("E5")["Li_slagging"][0]; assert lo > hi


def test_manganese_follows_bath_oxygen():
    """Same constants: a more reducing bath puts more Mn in the alloy, in both large-heat cases."""
    for n in ("P3", "L1"):
        v = [r["alloy_Mn"] for r in RES["mn_oxygen"] if r["case"] == n]; assert v == sorted(v) and v[0] < 0.5 < 2.5 < v[-1]


def test_heldout_lithium_error_is_lower_than_revision_1():
    s = {(r["group"], r["role"]): r for r in RES["summary"]}
    for g in ("Li to slag, 1600 C (% of input)", "Li to slag, 1700-1800 C (% of input)"):
        assert s[(g, "hold-out")]["mae"] < 0.5 * s[(g, "hold-out")]["mae_v1"]


def test_literature_endpoint_and_new_inputs(client):
    r = client.get("/api/v1/reference/literature"); assert r.status_code == 200 and len(r.json()["references"]) >= 21
    s = client.post("/api/v1/simulate", json={**FIX, "li_pre_pct": 55, "c_removed_pct": 30, "duration_h": 1}); assert s.status_code == 200
    for k in ("targets", "benchmarks", "ladder", "two_alloys", "slag_window"):
        assert s.json()["summary"][k]
    assert client.post("/api/v1/simulate", json={**FIX, "li_pre_pct": 95}).status_code == 422
