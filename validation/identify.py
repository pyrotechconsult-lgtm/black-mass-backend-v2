"""Identify the reduced-model constants on the calibration cases only (Levenberg-Marquardt).

    python -m validation.identify            (about ten minutes on two cores)
Priors keep every constant near its starting value.  Hold-out cases are never evaluated here.
Copy accepted values into twin/engine.py KIN and bump MODEL_REVISION.
"""
import json, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from validation import fit as F
from twin.engine import KIN

CAL = ["A1", "A3", "A4", "B-Ex3", "B-Ex4", "E1", "E4", "E6", "P3"]
HOLD = ["A2", "A5", "A6", "B-Ex5", "B-Ex6", "E2", "E3", "E5"]
# name: (log-scale?, prior width)
PAR = dict(r_mn=(1, .8), r_si=(1, .8), al_mn=(1, .8), al_si=(1, .8), k_sc=(1, .4), k_sm=(1, .5), r_fe=(1, .6), r_p=(1, 1.5), xp=(1, 1.5), k_li=(1, .9), hot_dT=(1, .5),
           lig_si=(0, 1.5), lig_al=(0, 2.0), lig_ca=(0, 4.0), k_lif=(1, .8), gv_phi=(1, 1.0), nc_ref=(1, .7), lg_p=(0, 2.0), c_ent=(0, .002))
W = dict(A=dict(slag_kg=.1, metal_kg=.2, SiO2=4, Al2O3=4, Li_slagging=6, Mn_slagging=10, Co_slag=.25, Cu_slag=.4),
         E=dict(Li_slagging=5, CaO=6, Al2O3=6, Mn_in_slag=.25, Co_slag=.15, Cu_slag=.3, F_in_slag=.5),
         B=dict(alloy_kg=12, slag_kg=15, alloy_Mn=.8, alloy_Fe=1., slag_Co=.4, slag_Cu=.4, slag_Fe=.8, slag_SiO2=3, slag_CaO=3, slag_Al2O3=3, slag_Li2O=1.5, slag_MnO=2.5, slag_MgO=2.),
         P=dict(alloy_kg=8, slag_kg=10, alloy_Mn=1.0, alloy_P=.1, slag_Co=.3, slag_Cu=.3, slag_SiO2=3, slag_CaO=3, slag_Al2O3=3, slag_Li2O=1.5, slag_MnO=2.5, slag_MgO=2., slag_P2O5=.25))


def job(a):
    n, kins = a; r, o = F.simulate(n, kins), F.observed(n)
    return np.nan_to_num(np.array([np.clip((r[k] - o[k]) / s, -8, 8) for k, s in W[n[0]].items()]).T, nan=8.0)      # [B, m]


def main(iters=6):
    names = list(PAR); lg = np.array([PAR[k][0] for k in names], bool); wd = np.array([PAR[k][1] for k in names])
    x0 = np.array([np.log(max(KIN[k], 1e-9)) if l else KIN[k] for k, l in zip(names, lg)])
    ex = ProcessPoolExecutor(2)

    def dec(x):
        y = np.where(lg, np.exp(x), x); d = dict(zip(names, map(float, y))); d["c_ent"] = max(d["c_ent"], 0); d["gv_phi"] = min(d["gv_phi"], .95); return d

    def ev(X):
        R = list(ex.map(job, [(c, [dec(x) for x in X]) for c in CAL]))
        return np.concatenate(R + [(np.array(X) - x0) / wd * .6], 1)
    x = x0.copy(); lam = 1.; r = ev([x])[0]; t = time.time(); print("start", round(r @ r, 1), flush=True)
    for it in range(iters):
        h = .1 * wd; Rj = ev([x + h[i] * np.eye(len(x))[i] for i in range(len(x))]); Jc = ((Rj - r) / h[:, None]).T * wd
        tr = [x + wd * np.clip(-np.linalg.solve(Jc.T @ Jc + l * np.eye(len(x)), Jc.T @ r), -1, 1) for l in (lam / 6, lam / 2, lam, lam * 3, lam * 10, lam * 40)]
        rr = ev(tr); c = (rr ** 2).sum(1); i = int(np.argmin(c))
        if c[i] < r @ r - .05:
            x, r = tr[i], rr[i]; lam = max(lam * [1 / 6, .5, 1, 3, 10, 40][i], 1e-3)
        else:
            lam *= 60
        print(it, round(r @ r, 1), round(time.time() - t), json.dumps({k: float(f"{v:.3g}") for k, v in dec(x).items()}), flush=True)
        if lam > 1e4:
            break
    return dec(x)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
