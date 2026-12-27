"""python -m validation.run  -> validation/results.json with per-quantity errors.

Every case is scored twice with the same accounting: with the bms-fp-1.0.0 constants and with the
current ones.  For the 1.0.0 constants the E and P cases are a blind test: they were not available
when that revision was built.
"""
import json
from pathlib import Path
import numpy as np
from twin.engine import KIN
from twin.version import MODEL_REVISION
from . import blind as X, fit as F, literature as L
from .identify import CAL

V1 = dict(r_mn=.00109, r_si=.00292, al_mn=.0336, al_si=.00766, k_sc=1.78e-4, k_sm=2.74e-4, r_fe=.171, r_p=.45, xp=.5, k_li=.03, hot_dT=190., lig_si=5.25, lig_al=6.5, lig_ca=0., k_lif=.45, gv_phi=.6, nc_ref=.35, lg_p=0., c_ent=0., gmn_cu=0.)
SRC = {"A": "Metals 10, 1069 (2020)", "B": "US 11,661,638 B2", "E": "Sommerfeld et al., EMC 2021", "P": "US 12,438,209 B2", "L": "Lucas et al., J. Sustain. Metall. (2026)"}
UNIT = dict(slag_kg="kg", metal_kg="kg", alloy_kg="kg")
S_OX = ("SiO2", "Al2O3", "CaO", "slag_SiO2", "slag_CaO", "slag_Al2O3", "slag_MnO", "slag_Li2O")
GROUPS = {"Product mass (relative %)": lambda r: r["quantity"].endswith("_kg"), "Major alloy metals Ni, Co, Cu": lambda r: r["quantity"] in ("alloy_Ni", "alloy_Co", "alloy_Cu"), "Alloy Fe, Mn": lambda r: r["quantity"] in ("alloy_Fe", "alloy_Mn"),
          "Major slag oxides": lambda r: r["quantity"] in S_OX, "Total lithium in slag as Li2O": lambda r: r["quantity"] == "slag_Li2O", "MgO pick-up": lambda r: r["quantity"] == "slag_MgO", "Ni, Co, Cu lost to slag": lambda r: r["quantity"] in ("Co_slag", "Ni_slag", "Cu_slag", "slag_Ni", "slag_Co", "slag_Cu"),
          "Li to slag, 1600 C (% of input)": lambda r: r["quantity"] == "Li_slagging" and r["case"][0] == "A", "Li to slag, 1700-1800 C (% of input)": lambda r: r["quantity"] == "Li_slagging" and r["case"][0] == "E", "Mn to slag (% of input)": lambda r: r["quantity"] == "Mn_slagging"}


def summary(rows, field="predicted"):
    out = []
    for g, f in GROUPS.items():
        for role in ("calibration", "hold-out"):
            e = [(r[field] - r["observed"]) * (100 / r["observed"] if g.startswith("Product") else 1) for r in rows if f(r) and r["role"] == role]
            if e:
                out.append(dict(group=g, role=role, n=len(e), mae=round(float(np.mean(np.abs(e))), 3), bias=round(float(np.mean(e)), 3), worst=round(float(max(e, key=abs)), 3)))
    return out


def mn_oxygen():
    """Mn in alloy against the oxygen potential imposed on the bath, constants unchanged."""
    out = []; keep = F._prep
    for n in ("P3", "L1"):
        o = F.observed(n)
        for p in (-9.0, -11.0, -12.5):
            def prep(name, p=p):
                c, a, b, d = keep(name); return c, a, dict(b, po2=p), d
            F._prep = prep; r = F.simulate(n, [{}]); F._prep = keep
            out.append(dict(case=n, log_pO2=round(float(r["log_pO2"][0]), 1), alloy_Mn=round(float(r["alloy_Mn"][0]), 2), observed_Mn=o["alloy_Mn"], slag_Co=round(float(r["slag_Co"][0]), 2), observed_Co=o.get("slag_Co", o.get("Co_slag"))))
    return out


def main():
    rows, cases = [], []
    for n in F.ALL:
        r, o = F.simulate(n, [V1, {}]), F.observed(n); role = "calibration" if n in CAL else "blind" if n in F.BLIND2 else "hold-out"
        cases.append(dict(id=n, source=SRC[n[0]], role=role, observed=o, predicted={k: round(float(r[k][1]), 4) for k in o}, predicted_v1={k: round(float(r[k][0]), 4) for k in o}))
        for k, v in o.items():
            rows.append(dict(case=n, role=role, quantity=k, observed=round(float(v), 4), predicted=round(float(r[k][1]), 4), predicted_v1=round(float(r[k][0]), 4), error=round(float(r[k][1] - v), 4), unit=UNIT.get(k, "% of input" if "slagging" in k or k == "Mn_to_alloy" else "wt%")))
    s2, s1 = summary(rows), summary(rows, "predicted_v1")
    for a, b in zip(s2, s1):
        a["mae_v1"], a["bias_v1"] = b["mae"], b["bias"]
    bl = [r for r in rows if r["case"][0] in "EPL"]; m2 = L.mgo_checks(); mb = X.mgo_rows()
    out = dict(model_revision=MODEL_REVISION, constants={k: KIN[k] for k in V1}, constants_v1=V1, cases=cases, rows=rows, summary=s2, blind_v1=[dict(case=r["case"], quantity=r["quantity"], observed=r["observed"], predicted_v1=r["predicted_v1"], predicted=r["predicted"], unit=r["unit"]) for r in bl], film=L.film_checks(), mgo=m2, mgo_blind=mb, mn_oxygen=mn_oxygen(),
               mgo_blind_mae=round(float(np.mean([abs(x["predicted"] - x["observed"]) for x in mb])), 2),
               notes=["Feeding time, air ingress and starter pools are not reported in the sources and are assumptions. In the EMC 2021 trials the copper oxide dose per trial is not reported either, so the midpoint of the stated range is used.",
                      "Cases E1 to E6 and P3 were found after revision 1.0.0 was finished. Scored with the 1.0.0 constants they are a true blind test. Four of them (E1, E4, E6, P3) were then used to refit, so for revision 2 only E2, E3 and E5 are outside the fit.",
                      "Case L1 was found after the revision 2 constants were fixed and was not used to change them, so it is a blind test of both revisions. The furnace was gas fired and rotated, the bath oxygen potential was not reported (1e-9 atm assumed), and about 21 kg of charge stayed inside, so product mass is not compared.",
                      "Total lithium in slag is compared as Li2O, including lithium present as LiF. Revision 1.0.0 compared the Li2O species alone.",
                      "Phosphorus partition rests on one heat (P3) and was set by hand. Treat it as a placeholder.",
                      "Holzer et al. (Metals 11, 149) report 76-97% Li removal through the gas in a thin-film inductive reactor. That geometry is not modelled; it bounds the volatile route only."])
    Path(__file__).with_name("results.json").write_text(json.dumps(out, indent=1)); return out


if __name__ == "__main__":
    for s in main()["summary"]:
        print(f"{s['group']:40s} {s['role']:12s} n={s['n']:2d}  MAE v1 {s['mae_v1']:7.2f}  v2 {s['mae']:7.2f}  bias v2 {s['bias']:7.2f}  worst {s['worst']:7.2f}")
