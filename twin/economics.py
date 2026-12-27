"""Stream-based cost and value ledger.  All prices are ILLUSTRATIVE scenario inputs in INR."""
from __future__ import annotations
import copy

PRICES = dict(
    currency="INR", price_date="scenario input, not market data",
    metal_inr_kg=dict(Ni=1400.0, Co=2600.0, Cu=850.0, Li=5300.0), payable=dict(Ni=0.78, Co=0.74, Cu=0.72, Li=0.70),
    downstream_yield=dict(Ni=0.97, Co=0.95, Cu=0.95),
    li_slag=dict(leach=0.90, purify=0.85, accept=0.95, cost_inr_t_slag=16000.0), li_dust=dict(leach=0.92, purify=0.85, accept=0.95, cost_inr_t_dust=14000.0),
    li_pre=dict(purify=0.85, accept=0.95, cost_inr_t_feed=7000.0), c_removal_inr_kg=6.0,
    feed_inr_t=235000.0, refining_inr_t_alloy=62000.0, impurity=dict(Fe_free=6.0, Fe_inr_pct_t=900.0, P_free=0.30, P_inr_01pct_t=1500.0, Mn_free=3.0, Mn_inr_pct_t=700.0),
    flux_inr_kg=9.0, carbon_inr_kg=38.0, o2_inr_nm3=9.0, n2_inr_nm3=5.0, electrode_inr_kg=520.0, refractory_inr_kg=210.0, lime_inr_kg=11.0,
    cooling_inr_m3=6.0, gas_clean_inr_t=2200.0, slag_disposal_inr_t=1800.0, dust_disposal_inr_t=9000.0, labour_inr_t=6500.0,
    demand_inr_kw_month=450.0, co2_inr_t=0.0, grid_kgco2_kwh=0.71, collector_inr_kg=780.0,
)


def merge(over: dict | None):
    p = copy.deepcopy(PRICES)
    for k, v in (over or {}).items():
        if v is None:
            continue
        if isinstance(v, dict) and isinstance(p.get(k), dict):
            p[k].update({a: b for a, b in v.items() if b is not None})
        else:
            p[k] = v
    return p


def li_routes(route: str, li_slag_kg: float, li_dust_kg: float, pr: dict):
    """Saleable elemental Li per qualified route.  'none' or an unavailable route earns nothing."""
    s, d = pr["li_slag"], pr["li_dust"]
    a = li_slag_kg * s["leach"] * s["purify"] * s["accept"] if route in ("slag", "both") else 0.0
    b = li_dust_kg * d["leach"] * d["purify"] * d["accept"] if route in ("dust", "both") else 0.0
    return a, b


def ledger(q: dict, route: str, tariff: float, pr: dict, mode="modelled"):
    """q: physical quantities.  Returns signed line items and totals (+ revenue, - cost)."""
    L = []

    def add(name, qty, unit, price, sign, boundary):
        L.append(dict(item=name, quantity=round(float(qty), 4), unit=unit, unit_price=round(float(price), 4), amount=round(float(sign * qty * price), 2), boundary=boundary))
    for e in ("Ni", "Co", "Cu"):
        add(f"{e} payable in alloy", q["alloy_el"].get(e, 0) * pr["downstream_yield"][e], "kg", pr["metal_inr_kg"][e] * pr["payable"][e], 1, "product")
    a, b = li_routes(route, q["li_slag"], q["li_dust"], pr)
    lp = pr["metal_inr_kg"]["Li"] * pr["payable"]["Li"]
    add("Li from slag route (elemental)", a, "kg", lp, 1, "downstream"); add("Li from dust route (elemental)", b, "kg", lp, 1, "downstream")
    pre = q.get("li_pre", 0.0) * pr["li_pre"]["purify"] * pr["li_pre"]["accept"]
    if q.get("li_pre"):
        add("Li recovered before smelting (elemental)", pre, "kg", lp, 1, "pretreatment"); add("Early lithium recovery step", q["purchased_kg"] / 1000, "t", pr["li_pre"]["cost_inr_t_feed"], -1, "pretreatment")
    if q.get("c_removed"):
        add("Graphite removal step", q["c_removed"], "kg", pr["c_removal_inr_kg"], -1, "pretreatment")
    ta = q["alloy_kg"] / 1000
    im = pr["impurity"]; w = q["alloy_wt"]
    pen = max(w.get("Fe", 0) - im["Fe_free"], 0) * im["Fe_inr_pct_t"] + max(w.get("P", 0) - im["P_free"], 0) * 10 * im["P_inr_01pct_t"] + max(w.get("Mn", 0) - im["Mn_free"], 0) * im["Mn_inr_pct_t"]
    add("Alloy impurity penalty", ta, "t", pen, -1, "product")
    add("Black mass purchase", q.get("purchased_kg", q["feed_dry_kg"]) / 1000, "t", pr["feed_inr_t"], -1, "feed")
    add("Electricity", q["kwh"], "kWh", tariff, -1, "furnace")
    add("Demand charge share", q["kw_peak"] * q["hours"] / 720.0, "kW-month", pr["demand_inr_kw_month"], -1, "furnace")
    add("Flux", q["flux_kg"], "kg", pr["flux_inr_kg"], -1, "furnace"); add("Added reductant", q["carbon_kg"], "kg", pr["carbon_inr_kg"], -1, "furnace")
    add("Oxygen", q["o2_nm3"], "Nm3", pr["o2_inr_nm3"], -1, "furnace"); add("Nitrogen", q["n2_nm3"], "Nm3", pr["n2_inr_nm3"], -1, "furnace")
    add("Electrodes", q["electrode_kg"], "kg", pr["electrode_inr_kg"], -1, "furnace"); add("Refractory wear", q["refractory_kg"], "kg", pr["refractory_inr_kg"], -1, "furnace")
    if q.get("cuo_kg"):
        add("Copper oxide collector", q["cuo_kg"], "kg", pr["collector_inr_kg"], -1, "furnace")
    add("Cooling water", q["cooling_kwh"] * 0.0861, "m3 (10 K rise)", pr["cooling_inr_m3"], -1, "furnace")
    add("Gas cleaning", q["feed_dry_kg"] / 1000, "t feed", pr["gas_clean_inr_t"], -1, "gas train"); add("Scrubbing lime", q["lime_kg"], "kg", pr["lime_inr_kg"], -1, "gas train")
    add("Alloy refining", ta, "t", pr["refining_inr_t_alloy"], -1, "downstream")
    if route in ("slag", "both"):
        add("Slag leaching route", q["slag_kg"] / 1000, "t", pr["li_slag"]["cost_inr_t_slag"], -1, "downstream")
    else:
        add("Slag disposal", q["slag_kg"] / 1000, "t", pr["slag_disposal_inr_t"], -1, "residue")
    if route in ("dust", "both"):
        add("Dust leaching route", q["dust_kg"] / 1000, "t", pr["li_dust"]["cost_inr_t_dust"], -1, "downstream")
    else:
        add("Dust handling", q["dust_kg"] / 1000, "t", pr["dust_disposal_inr_t"], -1, "residue")
    add("Variable labour", q["feed_dry_kg"] / 1000, "t", pr["labour_inr_t"], -1, "plant")
    if pr["co2_inr_t"]:
        add("Carbon cost", (q["direct_co2_kg"] + q["kwh"] * pr["grid_kgco2_kwh"]) / 1000, "t", pr["co2_inr_t"], -1, "plant")
    rev = sum(x["amount"] for x in L if x["amount"] > 0); cost = -sum(x["amount"] for x in L if x["amount"] < 0)
    t = max(q["feed_dry_kg"] / 1000, 1e-9)
    feed = q.get("purchased_kg", q["feed_dry_kg"]) / 1000 * pr["feed_inr_t"]
    kwh_t = q["kwh"] / t
    net = rev - cost
    return dict(lines=L, revenue=round(rev, 2), cost=round(cost, 2), net=round(net, 2), net_per_t=round(net / t, 2), conversion_cost_per_t=round((cost - feed) / t, 2),
                breakeven_tariff=round(tariff + net / q["kwh"], 3) if q["kwh"] > 1e-6 else None, li_saleable_kg=round(a + b + pre, 4),
                lce_equivalent_kg=round((a + b + pre) * 73.886 / (2 * 6.94), 4), electricity_per_t=round(kwh_t * tariff, 2), mode=mode, currency=pr["currency"])
