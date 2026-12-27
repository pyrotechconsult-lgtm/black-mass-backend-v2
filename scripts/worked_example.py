"""Print the worked decision and a failed case as Markdown:  python scripts/worked_example.py > docs/worked_example.md"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
from control import optimize, validate, closedloop
from twin import timeline as tl, economics as ec, config as cf

FIX = json.load(open(Path(__file__).resolve().parent.parent / "examples" / "request_nmc.json"))
C = closedloop.compare({**FIX, "duration_h": 3.0}, modes=("mpc",)); M = C["runs"]["mpc"]
D = [d for d in M["decisions"] if d.get("detail")][0]; X = D["detail"]; o = [z for z in M["observations"] if z["t_h"] == D["t_h"]][0]; n = [z for z in M["observations"] if z["t_h"] > D["t_h"]][0]
p = print; f = lambda v, d=1: f"{v:,.{d}f}"
p("# Worked case: one predictive-control decision\n\nSynthetic, uncalibrated. Reproduce with `python scripts/worked_example.py`. Prices are illustrative, INR.\n")
p(f"**Time {D['t_h']:.2f} h.** Estimator before the solve: slag {o['est']['T']:.1f} °C (± {o['est']['T_sd']:.1f}), heat-loss factor {o['est']['th_loss']:.3f}, feed-carbon factor {o['est']['th_c']:.3f}. True plant slag {o['true_T']:.1f} °C, not known to the controller.\n")
p(f"Settings before: {D['prev']['power']:.0f} kW, O2 {D['prev']['o2']:.1f} Nm3/h, flux {D['prev']['flux']:.0f} kg/h, feed {D['prev']['feed']:.0f} kg/h dry.\n")
p(f"## Candidate set\n\n{D['n_candidates']} sequences x 3 uncertainty cases, six blocks of 10 min. Best eight shown; {len(X['excluded'])} listed as excluded.\n")
p("| Rank | Power now, kW | Power later, kW | O2, Nm3/h | Flux, kg/h | End T, °C | Objective |\n|---|---|---|---|---|---|---|")
for i, c in enumerate(X["candidates"][:8]):
    p(f"| {i+1} | {f(c['moves']['power'][0],0)} | {f(c['moves']['power'][-1],0)} | {f(c['moves']['o2'][0])} | {f(c['moves']['flux'][0])} | {f(c['traj']['T'][-1])} | {f(c['J'],3)} |")
if X["excluded"]:
    p("\nExcluded moves and the limit that removed them:\n\n| Power now, kW | Power later, kW | Limit | Margin |\n|---|---|---|---|")
    for c in X["excluded"][:5]:
        k = min(c["margins"], key=c["margins"].get); p(f"| {f(c['moves']['power'][0],0)} | {f(c['moves']['power'][-1],0)} | {k} | {f(c['margins'][k])} |")
p("\n## Objective contributions, next hour\n\n| Term | Hold | Chosen |\n|---|---|---|")
for k, t in dict(kwh="Energy, kWh", cost="Interval cost, INR", revenue="Interval value, INR", tracking="Tracking", movement="Movement", terminal="Terminal", energy="Energy weight", soft_slack="Soft slack").items():
    p(f"| {t} | {f(X['hold']['terms'][k],2)} | {f(X['best']['terms'][k],2)} |")
p(f"| **Objective J** | {f(X['hold']['J'],3)} | {f(X['best']['J'],3)} |\n\nFirst action: **{D['first']['power']:.0f} kW, O2 {D['first']['o2']:.1f} Nm3/h, flux {D['first']['flux']:.1f} kg/h**. Later moves are forecasts and are re-solved at the next cycle.\n")
p("## Predicted and realised, 10 min later\n\n| Quantity | Predicted | Next estimate | Realised in the plant |\n|---|---|---|---|")
p(f"| Slag temperature, °C | {f(D['predicted_T'])} | {f(n['est']['T'])} | {f(n['true_T'])} |\n")
S = M["S"]; p("## Campaign ledger after 3 h, kg\n\n| Element | In | Alloy taps | Slag taps | Gas and dust | Stock change | Residual |\n|---|---|---|---|---|---|---|")
for m in S["matrix"]:
    i = sum(m[x] for x in ("feed", "flux", "carbon", "electrode", "gas_in", "refractory"))
    if m["element"] in ("Ni", "Co", "Cu", "Li", "Mn", "Fe", "P", "C", "F"):
        p(f"| {m['element']} | {f(i,2)} | {f(m['alloy_tap'],2)} | {f(m['slag_tap'],2)} | {f(m['offgas']+m['mech_dust'],2)} | {f(m['d_alloy']+m['d_slag']+m['d_other'],2)} | {m['residual']:.0e} |")
k = S["kpi"]; p(f"\nEnergy {f(S['heat']['meter'],0)} kWh, {f(k['sec_kwh_t'],0)} kWh/t dry over {k['dry_feed_t']:.2f} t. The alloy pool had not reached its 4 h tap, so all alloy is stock change and none is claimed as tapped.\n")
p("## Failed case: no proposal\n")
R = tl.run({**FIX, "duration_h": 1.0}); c = {**R["cfg"], "target_c": 1300.0}; s = optimize.solve(c, R["state"], dict(power=c["power_kw"], o2=c["o2_nm3_h"], flux=c["flux_kg_h"], feed=c["feed_kg_h"], carbon=c["carbon_kg_h"]), 1.0, R["prices"])
p(f"Same furnace after 1 h with the target set to 1,300 °C, which puts the ceiling at {s['limits']['T_max']:.0f} °C, below what the bath can reach in time.\n\nStatus **{s['status']}**, first move **{s['first']}**, reasons: {', '.join(s['reasons'])}. {s['n_candidates']} candidates were tried and none met every hard limit in all uncertainty cases. The controller returns null and reuses nothing.")
