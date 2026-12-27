"""Command line ledger:  python cli.py examples/request_nmc.json [--hours 8] [--json out.json]"""
import argparse
import json
from app.schemas.models import Scenario
from twin import timeline as tl
from twin.version import MODEL_REVISION, STATUS_BANNER

ap = argparse.ArgumentParser(description="Element and energy ledger for one campaign"); ap.add_argument("request", nargs="?", default="examples/request_nmc.json"); ap.add_argument("--hours", type=float); ap.add_argument("--json")
a = ap.parse_args(); d = Scenario(**json.load(open(a.request, encoding="utf-8"))).model_dump(); pr = d.pop("prices", None)
if a.hours:
    d["duration_h"] = a.hours
S = tl.summarise(tl.run(d, prices=pr)); k = S["kpi"]
print(f"{STATUS_BANNER}   model {MODEL_REVISION}\n")
print(f"{'kg':<4}" + "".join(f"{h:>12}" for h in ("in", "alloy taps", "slag taps", "gas+dust", "stock chg", "residual")))
for m in S["matrix"]:
    i = sum(m[x] for x in ("feed", "flux", "carbon", "electrode", "gas_in", "refractory"))
    if i > 1e-6:
        print(f"{m['element']:<4}{i:12.3f}{m['alloy_tap']:12.3f}{m['slag_tap']:12.3f}{m['offgas'] + m['mech_dust']:12.3f}{m['d_alloy'] + m['d_slag'] + m['d_other']:12.3f}{m['residual']:12.1e}")
h = S["heat"]; print("\nkWh   metered", h["meter"], " electrical loss", h["electrical_loss"]); [print(f"      {n:<24}{float(v):>12.1f}") for n, v in h["outputs"].items()]
print(f"      residual {h['residual_exact_kj']} kJ\n\n{k['sec_kwh_t']} kWh/t dry, Ni/Co/Cu to alloy {k['rec']['Ni']}/{k['rec']['Co']}/{k['rec']['Cu']} %, Li to slag {k['li_to_slag']} %")
if a.json:
    from app.api.routes import clean
    json.dump(clean(S), open(a.json, "w", encoding="utf-8"), indent=1)
