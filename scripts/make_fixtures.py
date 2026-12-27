"""Regenerate examples/: request fixture, historian CSV, tag dictionary, packaged closed-loop case."""
import csv
import datetime as dt
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from twin import config as cf
from adapters.virtual_plant import VirtualPlant

EX = Path(__file__).resolve().parent.parent / "examples"
FIX = dict(profile="NMC", feed_kg_h=1000, power_kw=1250, target_c=1500, tariff_inr_kwh=8, flux_kg_h=110, carbon_kg_h=15, hybrid=True, route="slag", fault="none")


def historian():
    c = cf.resolve(dict(duration_h=4)); vp = VirtualPlant(c, 7); u = cf.inputs(c); t0 = dt.datetime(2026, 1, 5, 0, 30, tzinfo=dt.timezone.utc); rows, seq = [], 0
    tg = [("bath_degC", "degC", "bath_degC", 4), ("active_power_kW", "kW", "active_power_kW", 4), ("gas_Nm3_h", "Nm3/h", "gas_nm3_h", 12), ("CO_dry_pct", "pct_dry", "CO_dry_pct", .7), ("shell_degC", "degC", "shell_degC", 1)]
    for k in range(480):
        vp.step(u, 30.0); t = t0 + dt.timedelta(seconds=30 * (k + 1))
        if (k + 1) % 10 == 0:
            m = vp.measure()
            for tag, un, key, s in tg:
                seq += 1; lag = 90 if "gas" in tag or "CO" in tag else 2
                rows.append(dict(tag_id=tag, location="furnace", asset_id="EAF-DEMO", lot_id="LOT-SYN-01", event_time=t.isoformat().replace("+00:00", "Z"), available_time=(t + dt.timedelta(seconds=lag)).isoformat().replace("+00:00", "Z"), unit=un, value=round(m[key], 3), uncertainty=s, quality="good", source="SYNTHETIC", calibration_revision="none", sequence=seq, sample_id=""))
        if (k + 1) % 240 == 0:
            vp.tap("slag", (k + 1) / 120); L = vp.lab[-1]; seq += 1
            rows.append(dict(tag_id="slag_CoO_wt_pct", location="slag tap", asset_id="EAF-DEMO", lot_id="LOT-SYN-01", event_time=t.isoformat().replace("+00:00", "Z"), available_time=(t + dt.timedelta(minutes=45)).isoformat().replace("+00:00", "Z"), unit="wt_pct", value=round(L["wt"]["Co"] * 1.271, 4), uncertainty=.02, quality="lab", source="SYNTHETIC", calibration_revision="none", sequence=seq, sample_id=f"SLAG-{(k+1)//240:02d}"))
    with open(EX / "historian_fixture.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)


def precomputed():
    from app.schemas.models import JobRequest
    from app.api import routes
    m = JobRequest(kind="closed_loop"); routes.JOBS["x"] = dict(id="x"); f = EX / "precomputed_closed_loop.json"; f.unlink(missing_ok=True)
    routes._job("x", m); assert routes.JOBS["x"]["status"] == "done", routes.JOBS["x"]
    f.write_text(json.dumps(dict(model_revision=routes.MODEL_REVISION, request=m.model_dump(mode="json"), result=routes.JOBS["x"]["result"]), separators=(",", ":")))


if __name__ == "__main__":
    EX.mkdir(exist_ok=True); (EX / "request_nmc.json").write_text(json.dumps(FIX, indent=2)); historian(); precomputed(); print("fixtures written")
