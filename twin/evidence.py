"""Published evidence carried with the model: benchmarks, second-alloy check, recovery targets,
open gaps, plant measurements to make, and the reference list.

label: measured | patent | modelled | assumed.  seen: full = read in full or in the table used,
extract = values pulled from the full text by an automated reader, check before contractual use,
abstract = abstract or search extract only.  Nothing here is fitted or feeds the solver.
"""
from __future__ import annotations
import math
from . import species as sp

D = "https://doi.org/"
REFS = [
    dict(id="som20", text="Sommerfeld M. et al., A combined pyro- and hydrometallurgical approach to recycle pyrolyzed lithium-ion battery black mass, Part 1. Metals 10 (2020) 1069", doi="10.3390/met10081069", seen="full", use="Six 1600 °C trials, feed assay, two-alloy split"),
    dict(id="luc26", text="Lucas H. et al., Large-scale feasibility of the EnAM-concept demonstrated. Journal of Sustainable Metallurgy (2026)", doi="10.1007/s40831-026-01488-x", seen="extract", use="Blind test of revision 2: 128.5 kg black mass in a 300 L oxy-gas rotary converter, metered energy"),
    dict(id="som21", text="Sommerfeld M. et al., Smelting of pyrolyzed lithium-ion battery black mass using a calcium-aluminate slag system. Proceedings of EMC 2021", doi=None, url="https://www.researchgate.net/publication/352786208_Smelting_of_Pyrolyzed_Lithium-Ion_Battery_Black_Mass_using_a_Calcium-Aluminate_Slag_System", seen="full", use="Lithium loss at 1700 and 1800 °C with lime"),
    dict(id="us638", text="Umicore, US 11,661,638 B2", doi=None, url="https://patents.google.com/patent/US11661638B2/en", seen="full", use="Four 500 kg heats, MgO tests, slag window"),
    dict(id="us209", text="Umicore, US 12,438,209 B2 (granted 7 October 2025)", doi=None, url="https://patents.google.com/patent/US12438209B2/en", seen="full", use="500 kg black mass heat, MgO tests, slag window for black mass"),
    dict(id="us579", text="Umicore, US 11,603,579 B2", doi=None, url="https://patents.google.com/patent/US11603579B2/en", seen="abstract", use="Lithium-bearing slag window, viscosity remark"),
    dict(id="rin25", text="Rinne M., Lappalainen H., Lundström M., Evaluating the possibilities and limitations of the pyrometallurgical recycling of waste Li-ion batteries using simulation and life cycle assessment. Green Chemistry 27 (2025) 2522-2537", doi="10.1039/D4GC05409A", seen="full", use="Ni and Co losses, 10% heat-loss assumption, energy"),
    dict(id="rei23", text="Reinhart L. et al., Pyrometallurgical recycling of different lithium-ion battery cell systems: economic and technical analysis. Journal of Cleaner Production 416 (2023) 137834", doi="10.1016/j.jclepro.2023.137834", seen="abstract", use="Assumed 790 kWh per t battery"),
    dict(id="bab25", text="Babanejad S. et al., An investigation on Li-ion battery recycling via in situ alloying: influence of slag composition on Li and F evaporation. Metals 15 (2025) 199", doi="10.3390/met15020199", seen="full", use="66% Li evaporation at CaO/SiO₂ 2.5, 1500 °C"),
    dict(id="hu21", text="Hu X., Mousa E., Ye G., Recovery of Co, Ni, Mn and Li from Li-ion batteries by smelting reduction, Part II: a pilot-scale demonstration. Journal of Power Sources 483 (2021) 229089", doi="10.1016/j.jpowsour.2020.229089", seen="abstract", use="Pilot arc furnace: 61 to 68% Li to flue dust"),
    dict(id="nur23", text="Nuraeni B.A. et al., carbothermic reduction kinetics of LiCoO₂. Metallurgical and Materials Transactions B 54 (2023) 602-620", doi="10.1007/s11663-022-02712-1", seen="full", use="Activation energies 121 and 95 kJ/mol"),
    dict(id="kle24", text="Klemettinen A. et al., Towards integration of Ni-slag cleaning process and lithium-ion battery recycling for an efficient recovery of valuable metals. Metallurgical and Materials Transactions B 55 (2024) 3372-3386", doi="10.1007/s11663-024-03185-0", seen="abstract", use="Most oxide reduction within 5 to 10 min at 1350 °C"),
    dict(id="kle22", text="Klemettinen A. et al., Time-dependent behavior of waste lithium-ion batteries in secondary copper smelting. Batteries 8 (2022) 190", doi="10.3390/batteries8100190", seen="abstract", use="Order of partition Ni, Co, Mn, Li"),
    dict(id="mou22", text="Mousa E., Hu X., Ye G., Effect of graphite on the recovery of valuable metals from spent Li-ion batteries in baths of hot metal and steel. Recycling 7 (2022) 5", doi="10.3390/recycling7010005", seen="abstract", use="Induction furnace recoveries 45 to 99%"),
    dict(id="hol21", text="Holzer A. et al., Metals 11 (2021) 149", doi="10.3390/met11010149", seen="full", use="Li and P removal through the gas"),
    dict(id="kli20", text="Klimko J. et al., Metals 10 (2020) 1558", doi="10.3390/met10111558", seen="full", use="Slag leaching for lithium"),
    dict(id="sta23", text="Stallmeister C., Friedrich B., Efficient lithium recovery from end-of-life batteries in pyrometallurgical recycling processes by early-stage separation from black mass. Proceedings of COM 2023, 727-737", doi="10.1007/978-3-031-38141-6_97", seen="abstract", use="55.4% Li removed before smelting"),
    dict(id="wit21", text="Wittkowski A. et al., Speciation of manganese in a synthetic recycling slag relevant for lithium recycling from lithium-ion batteries. Metals 11 (2021) 188", doi="10.3390/met11020188", seen="abstract", use="Mn-rich slag forms spinel in place of LiAlO₂"),
    dict(id="kon17", text="Konar B., Van Ende M.-A., Jung I.-H., Li-O and Li₂O-SiO₂ systems. Journal of the European Ceramic Society 37 (2017) 2189-2207", doi="10.1016/j.jeurceramsoc.2016.12.041", seen="abstract", use="Assessed Li₂O-SiO₂ data for a licensed database"),
    dict(id="jou20", text="Joubert H., Kotze I., J. S. Afr. Inst. Min. Metall. 120 (2020) 97", doi=None, url="https://www.saimm.co.za/", seen="full", use="Freeze lining and wall film, ilmenite furnace"),
    dict(id="eu", text="Regulation (EU) 2023/1542, Annex XII, as summarised by the European Commission, 4 July 2025", doi=None, url="https://environment.ec.europa.eu/news/new-rules-boost-recycling-efficiency-waste-batteries-2025-07-04_en", seen="full", use="Material recovery targets"),
    dict(id="ind", text="India, Battery Waste Management Rules 2022 and amendments, IEA policy record", doi=None, url="https://www.iea.org/policies/25166-battery-waste-management-rules-2022", seen="abstract", use="90% recovery by dry battery weight from 2026-27"),
]
for _i, _r in enumerate(REFS, 1):
    _r["n"] = _i
    if _r.get("doi"):
        _r["url"] = D + _r["doi"]

GAPS = [
    "Activity of Li₂O in molten silicate and aluminate slag at 1400 to 1700 °C, and lithium loss rate under an arc",
    "Viscosity, liquidus and electrical conductivity of slag with 15 to 25% Li₂O and 15 to 25% MnO",
    "Rate constants for NiO, CoO and MnO dissolved in battery slag reacting with carbon",
    "Lining wear in mm per day against slag composition for battery slag",
    "Metered kWh per tonne for an electric black mass furnace. The one metered figure found is for a 300 L oxy-gas converter",
    "Tap-by-tap plant data from any industrial operator, and bath oxygen potential measured by sensor",
    "Phosphorus partition between slag and Ni-Co alloy",
    "Total heat loss and open-bath radiation of 1 to 5 MW battery furnaces",
]
MEASURE = [
    ("Slag and alloy samples every 10 to 15 min in feeding and hold, with off-gas CO, CO₂ and O₂ and bath temperature", "Mn split, Co loss, reaction rates"),
    ("Mass balance per heat, including baghouse dust assayed for Li, F, Co and Ni", "Lithium to gas or to slag, dust carry-over"),
    ("Cooling-water flow and temperature rise per panel, shell thermography, log of port openings", "Wall loss and radiation through openings"),
    ("Viscosity and liquidus of the site slag in the laboratory", "Settling, tapping, superheat limit"),
    ("MgO in slag per heat and lining profile by laser or ultrasound", "Wear rate against composition"),
    ("C, F, P, moisture and Al of every lot", "Oxygen demand, gas treatment, alloy grade"),
    ("Slow-cooled alloy sections", "Whether a second, Cu-rich metal forms"),
    ("Voltage, current and electrode position with slag temperature", "Arc and slag heating shares"),
]
EU = [("31 December 2027", dict(Ni=90., Co=90., Cu=90., Li=50.)), ("31 December 2031", dict(Ni=95., Co=95., Cu=95., Li=80.))]
# measured split of each metal between the Co-rich and Cu-rich liquids, trials 3 and 4 (% of input)
SPLIT = dict(Co=(73.0, 8.2), Ni=(29.9, 60.8), Cu=(10.5, 82.8), Mn=(15.5, 51.5))


def two_alloys(wt: dict):
    """Second-liquid screen from alloy wt%.  Shares follow the measured split of Metals 10,1069."""
    cu = wt.get("Cu", 0.0); cofe = wt.get("Co", 0.0) + wt.get("Fe", 0.0)
    likely = 25 < cu < 85 and cofe > 15
    a = {e: wt.get(e, 0.0) * x / (x + y) for e, (x, y) in SPLIT.items()}; b = {e: wt.get(e, 0.0) * y / (x + y) for e, (x, y) in SPLIT.items()}
    ta, tb = sum(a.values()) + wt.get("Fe", 0.0), sum(b.values())
    return dict(likely=bool(likely), Cu=round(cu, 2), CoFe=round(cofe, 2), rule="Cu 25 to 85% with Co + Fe above 15%", ref="som20",
                co_rich=dict(share=round(100 * ta / max(ta + tb, 1e-9), 1), **{e: round(100 * v / max(ta, 1e-9), 1) for e, v in a.items()}) if likely else None,
                cu_rich=dict(share=round(100 * tb / max(ta + tb, 1e-9), 1), **{e: round(100 * v / max(tb, 1e-9), 1) for e, v in b.items()}) if likely else None)


LI_LOW = 69.0        # % of Li kept in slag in the only pilot black mass trial near 1500 °C (luc26)


def targets(dl: dict, li_saleable_pct, pr: dict, li_pre_pct=0.0, route="slag"):
    """Smelter recovery times the assumed downstream yield, against EU material-recovery targets.
    Losses before the black mass was made are not included, so this is an upper bound."""
    rec = {e: (dl[e]["alloy"] * pr["downstream_yield"][e] if e in dl and dl[e]["input_kg"] > 1e-3 else None) for e in ("Ni", "Co", "Cu")}
    rec["Li"] = li_saleable_pct
    out = []
    for when, t in EU:
        out.append(dict(date=when, rows=[dict(metal=e, target=t[e], chain=None if v is None else round(v, 1), meets=None if v is None else bool(v >= t[e])) for e, v in rec.items()]))
    s = pr["li_slag"]; p = pr["li_pre"]
    low = li_pre_pct * p["purify"] * p["accept"] + (1 - li_pre_pct / 100) * LI_LOW * s["leach"] * s["purify"] * s["accept"] if route in ("slag", "both") else None
    return dict(eu=out, li_low=None if low is None else round(low, 1), li_low_basis=f"lithium recovery if only {LI_LOW:.0f}% of the charged lithium stays in the slag, as measured in a 300 L converter", basis="smelter model × assumed downstream yields; losses in dismantling and shredding not included", india="India asks for 90% recovery of battery materials by dry battery weight from 2026-27. That needs the whole battery balance, so it cannot be judged from black mass alone.", refs=["eu", "ind", "luc26"])


def benchmarks(S: dict, c: dict, last: dict, series: list):
    """Campaign results beside published ranges."""
    k, H, dl = S["kpi"], S["heat"], S["distribution"]; t = max(k["dry_feed_t"], 1e-9)
    tot = sum(H["inputs"].values()) + max(-H["outputs"]["reaction_and_fusion"], 0)
    loss = sum(H["outputs"][x] for x in ("sidewall_cooling", "hearth_cooling", "roof_cooling", "openings_and_ports"))
    ab = math.pi * c["diameter_m"] ** 2 / 4; q_open = H["outputs"]["openings_and_ports"] / c["duration_h"] / max(ab * c["open_frac"], 1e-9) if c["open_frac"] else None
    li = dl.get("Li", {}); sh = sum(x["superheat"] for x in series) / len(series)
    R = [("Ni to alloy", dl.get("Ni", {}).get("alloy"), "%", 98, 99, "modelled", "rin25", "NMC flowsheet, loss 1 to 2%"),
         ("Co to alloy", dl.get("Co", {}).get("alloy"), "%", 95, 97, "modelled", "rin25", "NMC flowsheet, loss 3 to 5%"),
         ("Li to slag", li.get("slag"), "%", 64.1, 82.4, "measured", "som20", "silica flux, 1600 °C, 3.5 kg. A 300 L converter kept 69 to 77%. A pilot arc furnace sent 61 to 68% to dust"),
         ("Oxygen potential, log pO₂", last.get("log_pO2"), "atm", -12, -7, "patent", "us209", "stated operating window"),
         ("MnO in slag", last["s_MnO"], "wt %", 25, 70, "patent", "us209", "window for black mass, full MgO protection"),
         ("Li₂O in slag", last["s_Li2O"], "wt %", 3, 20, "patent", "us579", "above 20% viscosity called impractical"),
         ("Al₂O₃ + 0.5 MnO", last["s_Al2O3"] + .5 * last["s_MnO"], "wt %", 0, 45, "patent", "us209", "keeps the slag fluid"),
         ("R index", last["R_index"], "", 2, 9, "patent", "us209", "range of the tested slags"),
         ("MgO in slag", last["s_MgO"], "wt %", 1.1, 3.3, "patent", "us209", "slags with R above 2"),
         ("MgO lost from lining", k["refractory_kg"] / t, "kg/t", 0, 5.8, "patent", "us209", "2.9 kg in one 500 kg heat, 1 m furnace"),
         ("Slag superheat, mean", sh, "°C", 0, 100, "patent", "us209", "advice to stay within 100 °C of the liquidus"),
         ("Wall, roof and opening loss", 100 * loss / max(tot, 1e-9), "% of heat in", 0, 20, "assumed", "rin25", "assumed 10%, tested 0 to 20%. No measurement found"),
         ("Electricity", k["sec_kwh_t"], "kWh/t", 0, 790, "assumed", "rei23", "790 kWh per t of battery, an assumption by its authors"),
         ("Radiation through openings", q_open, "kW/m²", 380, 470, "modelled", None, "black-body estimate for a 1500 °C bath, emissivity 0.7 to 0.85")]
    return [dict(name=a, value=None if v is None else round(float(v), 3), unit=u, lo=lo, hi=hi, inside=None if v is None else bool(lo <= v <= hi), label=lb, ref=r, note=n) for a, v, u, lo, hi, lb, r, n in R]


def library():
    P = [("Li to slag", "64 to 82", "% of input", "silica-alumina slag, 1600 °C, graphite crucible", "measured", "som20"), ("Li to slag", "17 to 44", "% of input", "calcium aluminate slag, 1700 to 1800 °C", "measured", "som21"),
         ("Li to flue dust", "61 to 68", "% of input", "pilot arc furnace, above 1500 °C", "measured", "hu21"), ("Li evaporation", "66 ± 9 per step of CaO/SiO₂", "% of input", "iron oxide added, 1500 °C, 1 h, 20 g", "measured", "bab25"), ("Li removed before smelting", "55.4", "% of input", "carbothermal treatment and water leach", "measured", "sta23"),
         ("Ni, Co, Cu recovered", "99 / 98 / 99 at best, 45 / 38 / 55 at worst", "%", "150 kg induction furnace", "measured", "mou22"), ("Alloy Ni, Co, Cu", "69.1 / 23.2 / 3.3", "wt %", "500 kg black mass, 1500 to 1550 °C", "patent", "us209"),
         ("Li to slag / to off-gas", "69 / 20 for black mass, 77 / 11 for cells", "% of input", "300 L oxy-gas rotary converter, 1450 to 1550 °C", "measured", "luc26"), ("Mn to alloy", "45 for black mass, 83 for cells", "% of input", "same converter", "measured", "luc26"),
         ("Metered energy, burner and auxiliaries", "about 8,500 for black mass, 5,290 for cells", "kWh/t", "same converter, batches below 200 kg", "measured", "luc26"),
         ("Mn to slag", "14 to 76", "% of input", "six similar 3.5 kg charges", "measured", "som20"), ("Activation energy, LiCoO₂ + C", "121 ± 14, then 95 ± 18", "kJ/mol", "700 to 1100 °C, argon", "measured", "nur23"), ("Time for most oxide reduction", "5 to 10", "min", "1350 °C, argon", "measured", "kle24"),
         ("MgO in slag after 2 h", "1.1 to 3.3 at R above 2, 9.0 to 15.7 at R near 1", "wt %", "MgO crucible, 1500 to 1650 °C", "patent", "us209"), ("Furnace heat loss", "10", "% of heat in", "flowsheet model", "assumed", "rin25"), ("Furnace electricity", "790", "kWh/t battery", "cost model", "assumed", "rei23")]
    return dict(parameters=[dict(name=a, value=b, unit=u, conditions=c, label=l, ref=r) for a, b, u, c, l, r in P], gaps=GAPS, measurements=[dict(rank=i + 1, what=a, closes=b) for i, (a, b) in enumerate(MEASURE)], references=REFS)
