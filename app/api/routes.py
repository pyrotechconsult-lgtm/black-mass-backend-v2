"""Versioned API.  Simulation only: there is no route that writes to plant equipment."""
from __future__ import annotations
import asyncio
import hashlib
import json
import math
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import StreamingResponse
from app import settings
from app.schemas import models as M
from app.store import Store, load_state
from control import closedloop, fallback, optimize, predict, validate
from estimation.reconcile import campaign as reconcile_campaign
from learning import infer
from learning.features import vector
from twin import assay as asy, config as cf, economics as ec, engine as E, equilibrium, evidence as ev, reactions as rx, scenarios, slag as sg, species as sp, thermo as th, timeline as tl, vessel as vs
from twin.version import API_VERSION, APP_VERSION, MODEL_REVISION, PRODUCT, STATUS_BANNER

r = APIRouter(prefix="/api/v1")
STORE = Store(settings.DB_PATH)
POOL = ThreadPoolExecutor(max_workers=settings.JOB_WORKERS)
JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()


def clean(o):
    """Plain JSON types only; NaN and Infinity become null."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items() if k != "_resolved"}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    return o


def role(x_api_key: str | None = Header(None)):
    if not settings.API_KEYS:
        return "demo"
    if x_api_key is None:
        raise HTTPException(401, "API key required")
    if x_api_key not in settings.API_KEYS:
        raise HTTPException(403, "API key not recognised")
    return settings.API_KEYS[x_api_key]


def operator(who: str = Depends(role)):
    if who not in ("demo", "operator", "engineer"):
        raise HTTPException(403, "operator role required")
    return who


META = lambda: dict(product=PRODUCT, status=STATUS_BANNER, model_revision=MODEL_REVISION, api_version=API_VERSION, app_version=APP_VERSION)


def _scn(m: M.Scenario):
    d = m.model_dump(); pr = d.pop("prices", None)
    if pr:
        bad = [k for k in pr if k not in ec.PRICES]
        if bad:
            raise HTTPException(422, f"unknown price fields: {bad}")
        _finite(pr)
    return d, pr


def _finite(o):
    for v in o.values():
        if isinstance(v, dict):
            _finite(v)
        elif isinstance(v, (int, float)) and (not math.isfinite(v) or v < 0):
            raise HTTPException(422, "prices must be finite and non-negative")


def _advice_block(c, s, eng, set_, t_h, pr, deadline=20.0):
    """One guarded MPC decision from a state.  Shared by /simulate and /runs/{id}/advice."""
    fl = asy.flags(c["assay"], c["moisture_pct"], c["chem"]); why = fallback.guards(c, fl, t_h)
    base = dict(at_h=round(t_h, 4), valid_until_h=round(t_h + optimizer_period(), 4), actuation="none: advice is recorded, never sent to equipment", model_revision=MODEL_REVISION)
    if c["hybrid"]:
        q, ml = infer.correction(vector(eng, s)[0], c["chem"], set_["power"])
    else:
        q, ml = 0.0, dict(g=0.0, reason="DISABLED")
    base["ml"] = ml
    if why:
        return dict(status="WITHHELD", first=None, reasons=fallback.explain(why), **base)
    sol = optimize.solve(c, s, set_, t_h, pr, None, q, deadline_s=deadline)
    if sol["first"]:
        ok, f = validate.check(c, s, set_, sol, t_h, None, q); sol["validator"] = dict(ok=ok, findings=f)
        if not ok:
            sol.update(status="WITHHELD", first=None, reasons=["VALIDATOR_REJECT"] + f)
    sol["reasons"] = fallback.explain(sol.get("reasons", [])); sol["why"] = _why(sol, set_, c)
    return {**sol, **base, "previous": set_}


def optimizer_period():
    return 1 / 6


def _why(sol, prev, c):
    if not sol.get("first") or not sol.get("best"):
        return None
    h, b = sol["hold"], sol["best"]; dk = b["terms"]["kwh"] - h["terms"]["kwh"]; dT = b["traj"]["T"][-1] - h["traj"]["T"][-1]
    dn = (b["terms"]["revenue"] - b["terms"]["cost"]) - (h["terms"]["revenue"] - h["terms"]["cost"])
    return dict(kwh=round(dk, 1), T_end=round(dT, 1), contribution_inr=round(dn, 0), text=f"Over the next hour the proposed sequence uses {abs(dk):.0f} kWh {'less' if dk < 0 else 'more'} than holding and ends {abs(dT):.0f} °C {'cooler' if dT < 0 else 'hotter'}, against a {c['target_c']:.0f} °C target.")


def _simulate(d, pr):
    R = tl.run(d, prices=pr); S = tl.summarise(R); c = R["cfg"]; s = R["state"]
    u = R["series"][-1]; set_ = dict(power=u["power_kw"], o2=c["o2_nm3_h"], flux=c["flux_kg_h"], feed=c["feed_kg_h"], carbon=c["carbon_kg_h"])
    _, res, diag = cf._recon(c["assay"], c["layered"], c["metal_al"])
    adv = _advice_block(c, s, R["eng"], set_, s.t / 3600, R["prices"])
    return clean(dict(meta=META(), request=d, resolved=c, series=R["series"], walls=R["walls"], summary=S, advice=adv, equilibrium=equilibrium.for_feed(c), reconciliation=reconcile_campaign(S["matrix"], c["seed"]),
                      assay=dict(reconciled=res, diagnostics=diag, species=cf._recon(c["assay"], c["layered"], c["metal_al"])[0], flags=asy.flags(c["assay"], c["moisture_pct"], c["chem"])),
                      geometry=_geometry(c), alarms=_alarms(R, S, adv)))


def _geometry(c):
    p = vs.PRESETS[c["preset"]]; ft = vs.FURNACE_TYPES[c["furnace_type"]]
    return dict(d=c["diameter_m"], h=c["height_m"], lining=c["lining_mm"] / 1000, insulation=c["insulation_mm"] / 1000, shell=c["shell_mm"] / 1000, roof=c["roof_mm"] / 1000, electrodes=ft["electrodes"], d_el=p["d_el"], type=c["furnace_type"], sidewall=c["sidewall"])


def _alarms(R, S, adv):
    c = R["cfg"]; lim = optimize.limits(c); out = []; on = {}
    checks = [("BATH_HIGH", "Bath temperature above the operating ceiling", lambda x: x["T_slag"] > lim["T_max"], "high"), ("SLAG_COLD", "Slag superheat below limit", lambda x: x["superheat"] < lim["slag_superheat_min"], "high"),
              ("ALLOY_COLD", "Alloy superheat below limit", lambda x: x["superheat_alloy"] < lim["alloy_superheat_min"], "high"), ("CHAR_HIGH", "Char bank building up: oxygen short", lambda x: x["m_char"] > 28 * vs.areas(c["diameter_m"], 1)["bath"], "medium"),
              ("WEAR", "Refractory attack above 1 kg/h", lambda x: x["wear_kg_h"] > 1.0 * max(c["feed_kg_h"] / 1000, .3), "medium"), ("ROOF_HOT", "Roof hot face above 1700 C", lambda x: x["T_roof"] > 1700, "high"), ("LOSS_CO", "CoO in slag above 0.5%", lambda x: x["s_CoO"] > 0.5, "medium"), ("LEVEL", "Bath level above 55% of height", lambda x: x["z_metal"] + x["z_slag"] > lim["level_max"], "high")]
    for x in R["series"]:
        for code, text, fn, pri in checks:
            a = fn(x)
            if a and code not in on:
                on[code] = dict(code=code, text=text, priority=pri, on_h=x["t_h"], off_h=None); out.append(on[code])
            elif not a and code in on:
                on.pop(code)["off_h"] = x["t_h"]
    if c["fault"] != "none":
        out.append(dict(code="FAULT", text=cf.FAULTS[c["fault"]], priority="high", on_h=0.0, off_h=None))
    return sorted(out, key=lambda a: a["on_h"])[:60]


@lru_cache(maxsize=24)
def _cached(key):
    d, pr = json.loads(key)
    return _simulate(d, pr)


@r.get("/capabilities")
def capabilities():
    return clean(dict(**META(), modes=settings.ENABLED_MODES, operator_advisory="disabled until site acceptance", actuation=False, routes=["slag", "dust", "both", "none"], units="SI internally; display units in series keys",
                      profiles={k: dict(label=v["label"], chem=v["chem"], assay=v["assay"], in_scope=v["chem"] in asy.VALIDATED_SCOPE) for k, v in asy.PROFILES.items() if k != "LAB_LCO"}, presets={k: v for k, v in vs.PRESETS.items() if k != "lab"}, furnace_types=vs.FURNACE_TYPES, refractories=vs.REFRACTORIES, insulations=vs.INSULATIONS,
                      faults=cf.FAULTS, defaults=cf.DEFAULTS, prices=ec.PRICES, elements=sp.ELEMENTS, reactions=[dict(id=a, group=g, text=t, stoich=rx.stoich_text(i), dh298=round(float(rx.DH298[i]), 1)) for i, (a, g, t) in enumerate(zip(rx.RID, rx.GROUP, rx.TEXT))]))


@r.post("/simulate", summary="Open-loop or PI campaign with full ledgers and one guarded MPC decision")
def simulate(m: M.Scenario, who: str = Depends(role)):
    d, pr = _scn(m)
    try:
        return _cached(json.dumps([d, pr], sort_keys=True))
    except asy.AssayError as e:
        raise HTTPException(422, str(e))


@r.post("/assays/validate", summary="Basis conversion, blending, species reconstruction and admissibility")
def assays_validate(m: M.AssayRequest, who: str = Depends(role)):
    try:
        rows, lots, water = [], [], 0.0
        for L in m.lots:
            asy.check(L.assay); dry, w = asy.wet_to_dry(L.mass_kg, L.moisture_pct / 100) if L.basis == "wet" else (L.mass_kg, L.mass_kg * L.moisture_pct / (100 - L.moisture_pct)); water += w
            rows.append(dict(lot_id=L.lot_id, dry_kg=dry, water_kg=w, element_kg={e: dry * v / 100 for e, v in L.assay.items()}, below_detection=L.below_detection)); lots.append((dry, L.assay))
        tot, bl = asy.blend(lots); wt, res, diag = asy.reconstruct(bl, None, m.layered, m.metal_al)
        ranges = {s: asy.feasible_range(bl, s) for s in ("C", "Al", "Cu", "Li2CO3", "LiF", "NiO")}
        moist = 100 * water / (tot + water); fl = asy.flags(bl, moist, "NMC")
        return clean(dict(meta=META(), lots=rows, blend=dict(dry_kg=tot, water_kg=water, moisture_pct=moist, assay=bl), species=wt, closure=res, diagnostics=diag, feasible_ranges_wt=ranges, flags=fl, admissible=not any(f["level"] == "block" for f in fl)))
    except asy.AssayError as e:
        raise HTTPException(422, str(e))


# ---------------------------------------------------------------- stateful runs
def _load(rid):
    row = STORE.get(rid)
    if row is None:
        raise HTTPException(404, "run not found")
    c = json.loads(row["cfg"]); c["_resolved"] = True
    s = load_state(row["state"]); eng = E.Engine(cf.params(c), 1); eng._wall_setup(s.tw, c["dt_s"])
    return row, c, json.loads(row["setpoints"]), s, eng, json.loads(row["series"])


@r.post("/runs", status_code=201)
def create_run(m: M.Scenario, who: str = Depends(operator)):
    d, pr = _scn(m)
    c, eng, s = cf.build(d); rid = uuid.uuid4().hex; c = clean(c); c["prices"] = pr
    set_ = dict(power=c["power_kw"], o2=c["o2_nm3_h"], flux=c["flux_kg_h"], feed=c["feed_kg_h"], carbon=c["carbon_kg_h"])
    STORE.create(rid, c, set_, s, None)
    return dict(meta=META(), run_id=rid, revision=0, resolved=c, setpoints=set_)


@r.post("/runs/{rid}/step")
def step_run(rid: str, m: M.StepRequest, who: str = Depends(operator)):
    with _LOCK:
        row, c, set_, s, eng, series = _load(rid)
        if row["revision"] != m.expected_revision:
            raise HTTPException(409, f"revision is {row['revision']}, expected {m.expected_revision}")
        dt = c["dt_s"]; n = m.duration_s / dt
        if abs(n - round(n)) > 1e-9:
            raise HTTPException(422, f"duration_s must be a multiple of dt_s={dt}")
        if m.setpoints:
            for a, b in dict(power="power_kw", o2="o2_nm3_h", flux="flux_kg_h", feed="feed_kg_h", carbon="carbon_kg_h").items():
                v = getattr(m.setpoints, b)
                if v is not None:
                    set_[a] = v
        u = cf.inputs(c, 1, feed=set_["feed"], power=set_["power"], flux=set_["flux"], carbon=set_["carbon"], o2=set_["o2"]); u["_feed"], u["_flux"], u["_carbon"] = (np.array([set_[k]]) for k in ("feed", "flux", "carbon"))
        taps = []
        for _ in range(int(round(n))):
            eng.advance(s, u, dt); t = s.t / 3600
            for kind, per in (("slag", c["slag_tap_h"]), ("metal", c["metal_tap_h"])):
                if predict._due(t, per, dt):
                    tp = tl._tap(eng, s, kind, len(taps) + 1); tp["id"] = f"AUTO-{kind}-{t:.4f}"
                    if STORE.add_event(rid, "tap", tp["id"], t, t, clean(tp)) == "new":
                        taps.append(tp)
        snap = clean(tl.snapshot(eng, s, c, u)); snap.pop("_rates", None); series.append(snap)
        rev = STORE.update(rid, m.expected_revision, set_, s, series[-2000:])
        if rev is None:
            raise HTTPException(409, "concurrent update")
    return dict(run_id=rid, revision=rev, t_h=snap["t_h"], state=snap, taps=clean(taps), setpoints=set_)


@r.post("/runs/{rid}/events")
def add_events(rid: str, m: M.EventBatch, who: str = Depends(operator)):
    with _LOCK:
        row, c, set_, s, eng, series = _load(rid); now = s.t / 3600; out = []; changed = False
        for e in m.events:
            if e.available_time_h > now + 1e-9 or e.event_time_h > e.available_time_h + 1e-9:
                raise HTTPException(422, f"{e.event_id}: event lies in the future of the run clock or was available before it happened")
        for e in m.events:
            st = STORE.add_event(rid, e.type, e.event_id, e.event_time_h, e.available_time_h, e.payload)
            if st == "conflict":
                raise HTTPException(409, f"{e.event_id}: same id with different content")
            res = dict(event_id=e.event_id, status=st)
            if st == "new" and e.type == "tap":
                kind = e.payload.get("kind")
                if kind not in ("slag", "metal"):
                    raise HTTPException(422, "tap payload needs kind = slag or metal")
                res["tap"] = clean(tl._tap(eng, s, kind, 0)); changed = True
            out.append(res)
        rev = row["revision"]
        if changed:
            rev = STORE.update(rid, rev, set_, s, series)
    return dict(run_id=rid, revision=rev, results=out)


@r.get("/runs/{rid}/state")
def run_state(rid: str, who: str = Depends(role)):
    row, c, set_, s, eng, series = _load(rid)
    return clean(dict(meta=META(), run_id=rid, revision=row["revision"], t_h=s.t / 3600, time_basis="run hours; ISO 8601 UTC for recorded stamps", setpoints=set_, state=series[-1] if series else None, mass_residual_kg=dict(zip(sp.ELEMENTS, eng.mass_residual(s)[0])), energy_residual_kj=eng.energy_residual(s)[0], series=series))


@r.post("/runs/{rid}/forecast")
def forecast(rid: str, m: M.ForecastRequest, who: str = Depends(role)):
    row, c, set_, s, eng, _ = _load(rid)
    if not s.last:
        raise HTTPException(409, "advance the run at least one step before forecasting")
    N = m.horizon_min // 10; cand = dict(set_)
    if m.setpoints:
        for a, b in dict(power="power_kw", o2="o2_nm3_h", flux="flux_kg_h", feed="feed_kg_h", carbon="carbon_kg_h").items():
            v = getattr(m.setpoints, b); cand[a] = set_[a] if v is None else v
    mv = {k: np.array([[set_[k]] * N, [cand[k]] * N], float) for k in ("power", "o2", "flux", "feed", "carbon")}
    q = predict.rollout(predict.make_engine(c, 2), s, c, mv, 600.0, 60.0, s.t / 3600); f = lambda i: {k: q[k][i].tolist() for k in ("T", "Tm", "liq", "liq_m", "roof", "gas", "char", "CoO")}
    return clean(dict(run_id=rid, revision=row["revision"], t_h=[s.t / 3600 + (i + 1) / 6 for i in range(N)], hold=f(0), candidate=f(1), setpoints=dict(hold=set_, candidate=cand), mutated=False))


@r.post("/runs/{rid}/advice")
def advice(rid: str, m: M.AdviceRequest, who: str = Depends(role)):
    row, c, set_, s, eng, _ = _load(rid)
    if not s.last:
        raise HTTPException(409, "advance the run at least one step before asking for advice")
    a = clean(_advice_block(c, s, eng, set_, s.t / 3600, ec.merge(c.get("prices")), m.deadline_s)); a.update(run_id=rid, revision=row["revision"], meta=META())
    STORE.add_event(rid, "advice", f"ADV-{row['revision']}-{uuid.uuid4().hex[:8]}", s.t / 3600, s.t / 3600, {k: a.get(k) for k in ("status", "first", "reasons", "valid_until_h", "solve_s", "improvement")})
    return a


@r.post("/runs/{rid}/acknowledgements", status_code=201)
def acknowledge(rid: str, m: M.Ack, who: str = Depends(operator)):
    row, _, _, s, _, _ = _load(rid); eid = f"ACK-{uuid.uuid4().hex[:10]}"
    STORE.add_event(rid, "acknowledgement", eid, s.t / 3600, s.t / 3600, {**m.model_dump(), "role": who})
    return dict(run_id=rid, event_id=eid, recorded=True, actuated=False)


@r.get("/runs/{rid}/export")
def export(rid: str, who: str = Depends(role)):
    row, c, set_, s, eng, series = _load(rid)
    body = clean(dict(meta=META(), run_id=rid, revision=row["revision"], input=c, setpoints=set_, series=series, events=STORE.events(rid), mass_residual_kg=dict(zip(sp.ELEMENTS, eng.mass_residual(s)[0])), provenance=dict(thermo="rounded handbook values", kinetics="reduced model identified on open literature", prices="illustrative")))
    body["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


@r.get("/runs/{rid}/stream")
async def stream(rid: str, request: Request, last_event_id: str | None = Header(None), once: bool = False, who: str = Depends(role)):
    if STORE.get(rid) is None:
        raise HTTPException(404, "run not found")
    try:
        cur = int(last_event_id or 0)
    except ValueError:
        raise HTTPException(422, "Last-Event-ID must be an integer cursor")

    async def gen():
        nonlocal cur
        for _ in range(1 if once else 900):
            for e in STORE.events(rid, cur):
                cur = e["seq"]; yield f"id: {cur}\nevent: {e['type']}\ndata: {json.dumps(e)}\n\n"
            if once or await request.is_disconnected():
                return
            yield ": keep-alive\n\n"
            await asyncio.sleep(1.0)
    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------- long jobs
def _job(jid, m: M.JobRequest):
    J = JOBS[jid]
    try:
        d, pr = _scn(m.scenario)

        def prog(x, note=""):
            J.update(progress=round(float(x), 3), note=str(note))
        J["status"] = "running"
        if m.kind == "closed_loop":
            q = closedloop.compare(d, pr, prog); keep = {}
            for k, v in q["runs"].items():
                ser = [{a: b for a, b in x.items() if a != "_rates"} for x in v["R"]["series"]]
                keep[k] = dict(series=ser, taps=v["R"]["taps"], kpi=v["S"]["kpi"], control=v["S"]["control"], economics=v["S"]["economics"], products=v["S"]["products"], decisions=v["decisions"], observations=v["observations"], lab=v["lab"], archived=v["estimator_archive"])
            res = dict(meta=META(), resolved=q["cfg"], table=q["table"], runs=keep, mismatch_hidden_from_controller=dict(__import__("adapters.virtual_plant", fromlist=["x"]).MISMATCH, structural_loss="superheat, power and charge cover"))
        elif m.kind == "scenarios":
            res = dict(meta=META(), rows=scenarios.cases(d, pr, prog))
        else:
            res = dict(meta=META(), **scenarios.monte_carlo(d, m.draws, d["seed"], pr))
        J.update(status="done", progress=1.0, result=clean(res), finished=time.time())
    except Exception as e:                                          # reported to the caller, never swallowed
        J.update(status="failed", error=f"{type(e).__name__}: {e}")


def _precomputed(kind, m):
    """Packaged result for the default closed-loop case, used only when model and inputs match."""
    f = Path(__file__).resolve().parents[2] / "examples" / f"precomputed_{kind}.json"
    if f.exists():
        z = json.loads(f.read_text())
        if z["model_revision"] == MODEL_REVISION and z["request"] == m.model_dump(mode="json"):
            return z["result"]
    return None


@r.post("/jobs", status_code=202)
def start_job(m: M.JobRequest, who: str = Depends(operator)):
    if sum(j["status"] in ("queued", "running") for j in JOBS.values()) >= 6:
        raise HTTPException(503, "job queue is full, retry later")
    if len(JOBS) > 40:
        for k in sorted((k for k, j in JOBS.items() if j["status"] in ("done", "failed")), key=lambda k: JOBS[k]["created"])[:20]:
            JOBS.pop(k, None)
    jid = uuid.uuid4().hex; JOBS[jid] = dict(id=jid, kind=m.kind, status="queued", progress=0.0, note="", created=time.time())
    pre = _precomputed(m.kind, m)
    if pre is not None:
        JOBS[jid].update(status="done", progress=1.0, result=pre, note="packaged result for this exact input and model revision")
    else:
        POOL.submit(_job, jid, m)
    return dict(job_id=jid, status=JOBS[jid]["status"])


@r.get("/jobs/{jid}")
def get_job(jid: str, who: str = Depends(role)):
    if jid not in JOBS:
        raise HTTPException(404, "job not found (jobs are held in memory and cleared on restart)")
    return JOBS[jid]


# ---------------------------------------------------------------- reference data
@lru_cache(maxsize=1)
def _validation():
    f = Path(__file__).resolve().parents[2] / "validation" / "results.json"
    return json.loads(f.read_text()) if f.exists() else dict(error="run: python -m validation.run")


@r.get("/reference/{what}")
def reference(what: str):
    T = np.linspace(873, 2073, 49)
    if what == "thermo":
        red = {o: (th.dg_reduction_C(o, T) / 1000).round(2).tolist() for o in ("Cu2O", "NiO", "CoO", "FeO", "MnO", "SiO2", "Li2O")}
        co = {o: th.K(th.dg_reduction_CO(o, T), T) for o in ("Cu2O", "NiO", "CoO", "FeO", "MnO")}
        return clean(dict(T_c=(T - 273.15).round(1).tolist(), ellingham={k: v.round(2).tolist() for k, v in th.ellingham(T).items()}, reduction_C=red, log10K_CO={k: np.log10(v).round(3).tolist() for k, v in co.items()}, log10K_C={o: np.log10(th.K(th.dg_reduction_C(o, T), T)).round(3).tolist() for o in red}, log10_pO2_C_CO=np.log10(th.po2_c_co(T)).round(3).tolist(),
                          basis="kJ per mol O2 (Ellingham) and per mol oxide (reduction); rounded linear fits", gamma_slag=th.GAMMA_SLAG, gamma_metal=th.GAMMA_METAL))
    if what == "kinetics":
        Tk = np.linspace(873, 1873, 41)
        return clean(dict(T_c=(Tk - 273.15).tolist(), k={a: (b[0] * np.exp(-b[1] / 8.314 * (1 / Tk - 1 / 1273.15))).tolist() for a, b in E._BED.items()}, params={a: dict(k1273=b[0], Ea_kJ=b[1] / 1000, text=rx.TEXT[rx.RIDX[a]]) for a, b in E._BED.items()}, constants=E.KIN))
    if what == "validation":
        return _validation()
    if what == "model-card":
        return infer.card()
    if what == "prices":
        return ec.PRICES
    if what == "literature":
        return ev.library()
    raise HTTPException(404, "unknown reference; use thermo, kinetics, validation, literature, model-card or prices")


@r.post("/slag", summary="Slag property calculator for a typed composition")
def slag_calc(body: dict, who: str = Depends(role)):
    try:
        t = float(body.get("T_c", 1500)); w = {k: float(body.get("wt", {}).get(k, 0.0)) for k in sg.OX}
    except (TypeError, ValueError):
        raise HTTPException(422, "T_c and wt values must be numeric")
    tot = sum(w.values())
    if not (1000 <= t <= 2000) or tot <= 0 or any(v < 0 or not math.isfinite(v) for v in w.values()):
        raise HTTPException(422, "T_c must be 1000-2000 and the composition non-negative with a positive total")
    w = {k: np.array([v * 100 / tot]) for k, v in w.items()}; L = float(sg.liquidus_c(w)[0]); fs = sg.solid_fraction(np.array([t]), np.array([L])); Ts = np.linspace(1250, 1700, 46)
    return clean(dict(liquidus_c=L, superheat=t - L, solid_fraction=fs[0], viscosity=sg.viscosity(w, np.array([t]), fs)[0], density=sg.density(w)[0], R_index=sg.r_index(w)[0], mgo_2h=sg.mgo_two_hour(sg.r_index(w))[0], conductivity=sg.conductivity(w, np.array([t]))[0], window=sg.window_checks(w),
                      curve=dict(T_c=Ts, mu=[float(sg.viscosity(w, np.array([x]), sg.solid_fraction(np.array([x]), np.array([L])))[0]) for x in Ts])))
