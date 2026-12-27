import json
import math
from conftest import FIX


def test_fixture_contract(base):
    assert base["meta"]["status"] == "SYNTHETIC / UNCALIBRATED"
    for k in ("resolved", "series", "summary", "advice", "geometry", "alarms", "equilibrium"):
        assert k in base
    assert base["advice"]["status"] in ("OPTIMAL", "INFEASIBLE") and "actuation" in base["advice"]
    json.dumps(base, allow_nan=False)


def test_validation_errors(client):
    p = lambda **k: client.post("/api/v1/simulate", json={**FIX, **k}).status_code
    assert p(extra=1) == 422 and p(power_kw=-1) == 422 and p(profile="XYZ") == 422 and p(assay={"Ni": 99, "Co": 50}) == 422 and p(power_kw=9000) == 422
    assert client.post("/api/v1/simulate", content='{"feed_kg_h": NaN}', headers={"content-type": "application/json"}).status_code == 422


def test_faults_withhold(client):
    for f in ("cooling_anomaly", "comms_loss", "high_moisture"):
        a = client.post("/api/v1/simulate", json={**FIX, "fault": f, "duration_h": 1}).json()["advice"]; assert a["status"] == "WITHHELD" and a["first"] is None and a["reasons"]
    a = client.post("/api/v1/simulate", json={**FIX, "profile": "LFP", "duration_h": 1}).json()["advice"]; assert a["status"] == "WITHHELD"


def test_run_lifecycle_isolation_and_idempotence(client):
    a, b = (client.post("/api/v1/runs", json=FIX).json()["run_id"] for _ in range(2)); u = f"/api/v1/runs/{a}"
    r = client.post(u + "/step", json=dict(expected_revision=0, duration_s=1800)); assert r.status_code == 200 and r.json()["revision"] == 1
    assert client.post(u + "/step", json=dict(expected_revision=0, duration_s=600)).status_code == 409
    assert client.get(f"/api/v1/runs/{b}/state").json()["t_h"] == 0
    ev = dict(event_id="m1", type="measurement", event_time_h=.4, available_time_h=.5, payload=dict(tag="bath_degC", value=1490))
    p = lambda e: client.post(u + "/events", json=dict(events=[e]))
    assert p(ev).json()["results"][0]["status"] == "new" and p(ev).json()["results"][0]["status"] == "duplicate"
    assert p({**ev, "payload": {"value": 1}}).status_code == 409 and p({**ev, "event_id": "f", "available_time_h": 9}).status_code == 422
    f = client.post(u + "/forecast", json=dict(setpoints=dict(power_kw=1000))).json(); assert f["mutated"] is False and f["candidate"]["T"][-1] < f["hold"]["T"][-1]
    assert client.get(u + "/state").json()["revision"] == 1
    assert client.post(u + "/advice", json={}).json()["first"]; assert client.post(u + "/acknowledgements", json=dict(identity="op", decision="reviewed", advice_revision=1)).json()["actuated"] is False
    x = client.get(u + "/export").json(); assert x["sha256"] and abs(x["mass_residual_kg"]["Ni"]) < 1e-8
    assert "event: advice" in client.get(u + "/stream?once=true").text
    assert client.get("/api/v1/runs/none/state").status_code == 404


def test_restart_reproduces(client):
    a, b = (client.post("/api/v1/runs", json=FIX).json()["run_id"] for _ in range(2)); st = lambda i, r, d: client.post(f"/api/v1/runs/{i}/step", json=dict(expected_revision=r, duration_s=d)).json()
    st(a, 0, 3600); [st(b, i, 900) for i in range(4)]                    # every call reloads the persisted state
    x, y = (client.get(f"/api/v1/runs/{i}/state").json()["state"]["T_slag"] for i in (a, b)); assert math.isclose(x, y, abs_tol=0.5)


def test_cors_and_health(client):
    ok = client.options("/api/v1/simulate", headers={"Origin": "https://frontend.example", "Access-Control-Request-Method": "POST"}); assert ok.headers["access-control-allow-origin"] == "https://frontend.example"
    no = client.options("/api/v1/simulate", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"}); assert "access-control-allow-origin" not in no.headers
    assert client.get("/healthz").json() == {"status": "ok"} and client.get("/readyz").status_code == 200


def test_auth_roles(client, monkeypatch):
    from app import settings
    monkeypatch.setattr(settings, "API_KEYS", {"v": "viewer", "o": "operator"}); g = lambda k=None: client.post("/api/v1/runs", json=FIX, headers={"X-API-Key": k} if k else {}).status_code
    assert (g(), g("bad"), g("v"), g("o")) == (401, 403, 403, 201)


def test_no_plant_write_route(client):
    p = client.get("/openapi.json").json()["paths"]; assert not [x for x in p if any(w in x.lower() for w in ("write", "command", "actuate", "dcs", "plc"))]


def test_assay_endpoint(client):
    r = client.post("/api/v1/assays/validate", json=dict(lots=[dict(lot_id="A", mass_kg=1000, basis="wet", moisture_pct=8, assay=dict(Ni=15, C=20)), dict(lot_id="B", mass_kg=500, assay=dict(Ni=2, C=20))])).json()
    assert abs(r["blend"]["assay"]["Ni"] - 100 * 148 / 1420) < 1e-9 and r["admissible"] is False


def test_jobs_and_reference(client):
    import time
    j = client.post("/api/v1/jobs", json=dict(kind="monte_carlo", scenario=FIX, draws=8)).json()["job_id"]
    for _ in range(100):
        s = client.get(f"/api/v1/jobs/{j}").json()
        if s["status"] in ("done", "failed"):
            break
        time.sleep(.1)
    assert s["status"] == "done" and len(s["result"]["cases"]) == 2
    for w in ("thermo", "kinetics", "validation", "model-card", "prices"):
        assert client.get(f"/api/v1/reference/{w}").status_code == 200
    assert client.post("/api/v1/slag", json=dict(T_c=1500, wt=dict(SiO2=20, CaO=20, Al2O3=20, Li2O=15, MnO=20, MgO=5))).json()["viscosity"] > 0
