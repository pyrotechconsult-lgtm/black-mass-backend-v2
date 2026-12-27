"""Train the heat-loss residual on SYNTHETIC virtual-plant campaigns.

    python -m learning.train
Split: whole campaigns in time order (train / calibration / test) plus a held-out feed family.
Label: extra heat loss (kW) that makes the physics model reproduce the next 10 min of measured
bath temperature, i.e. a discrepancy a real plant could compute.  Ridge regression first,
gradient boosting only as a comparison.  Synthetic skill proves wiring, not plant accuracy.
"""
from __future__ import annotations
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from twin import config as cf, engine as E, species as sp
from twin.version import MODEL_REVISION
from adapters.virtual_plant import VirtualPlant
from .features import FEATURES, vector

WIN, DT = 600.0, 60.0


def campaign(k, profile, rng, hours=5.0):
    """Returns rows of (features, label, persistence error, physics error) for one campaign."""
    pw = 1250 * rng.uniform(0.62, 1.05); c = cf.resolve(dict(profile=profile, power_kw=float(pw), flux_kg_h=float(rng.uniform(80, 160)), duration_h=hours, start_c=float(rng.uniform(1450, 1560))))
    c["_resolved"] = True
    vp = VirtualPlant(c, seed=1000 + k, mismatch=dict(th_loss=1.0, th_kin=float(rng.uniform(0.8, 1.1)), th_c=1.0, th_dust=float(rng.uniform(0.9, 1.4))))
    X, y, eper, ephy = [], [], [], []; P = c["power_kw"]
    n = int(hours * 3600 / WIN)
    for i in range(n):
        if i % 6 == 0 and i:
            P = float(np.clip(P * rng.uniform(0.85, 1.15), 650, 1500))
        u = cf.inputs(c, 1, power=P)
        keep = vp.s.copy() if i else None
        T0 = float(vp.eng.temps(vp.s)[0][0]) - 273.15
        if i:
            feat = vector(vp.eng, vp.s, T0 + rng.normal(0, 4))[0]
        for _ in range(int(WIN / DT)):
            vp.step(u, DT)
        T1 = float(vp.eng.temps(vp.s)[0][0]) - 273.15
        if i:
            par = cf.params(c); B = 2; par["q_ml"] = np.array([0.0, 60.0]); eng = E.Engine(par, B); s = keep.tile(B)
            for _ in range(int(WIN / DT)):
                eng.step(s, cf.inputs(c, B, power=P), DT)
            Tp = eng.temps(s)[0] - 273.15; gain = (Tp[1] - Tp[0]) / 60.0
            obs = T1 + rng.normal(0, 1.0)
            X.append(feat); y.append((obs - Tp[0]) / gain); eper.append(T1 - T0); ephy.append((T1 - Tp[0], gain))
        if (i + 1) % 12 == 0:
            vp.tap("slag", i * WIN / 3600)
        if (i + 1) % 24 == 0:
            vp.tap("metal", i * WIN / 3600)
    return np.array(X), np.array(y), np.array(eper), np.array(ephy), k


def main(out="model_cards"):
    rng = np.random.default_rng(20261227)
    fam = ["NMC", "NMC", "LCO", "NMC", "NCA"]
    C = [campaign(k, "NMC" if k % 3 else "LCO", rng) for k in range(20)]; H = [campaign(100 + k, "NCA", rng) for k in range(3)]
    tr, ca, te = C[:13], C[13:16], C[16:]
    st = lambda L, i: np.concatenate([c[i] for c in L])
    X, y = st(tr, 0), st(tr, 1); mean, std = X.mean(0), X.std(0) + 1e-9
    Z = (X - mean) / std; best = None
    for lam in (0.1, 1, 10, 100):                                # chosen on the calibration campaigns
        w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
        e = np.abs((st(ca, 0) - mean) / std @ w + y.mean() - st(ca, 1)).mean()
        if best is None or e < best[0]:
            best = (e, lam, w)
    _, lam, w = best; b = float(y.mean())
    pred = lambda A: (A - mean) / std @ w + b
    cov = np.cov(X.T) + np.diag((0.05 * std) ** 2); Ci = np.linalg.inv(cov)
    d = np.sqrt(np.einsum("ij,jk,ik->i", X - mean, Ci, X - mean)); q90 = float(np.quantile(np.abs(pred(st(ca, 0)) - st(ca, 1)), 0.9))

    def score(S):
        A, lab, per, ph = st(S, 0), st(S, 1), st(S, 2), st(S, 3); q = pred(A); eh = ph[:, 0] - ph[:, 1] * q
        f = lambda v: dict(mae=round(float(np.abs(v).mean()), 3), bias=round(float(v.mean()), 3), rmse=round(float(np.sqrt((v ** 2).mean())), 3), p95=round(float(np.quantile(np.abs(v), .95)), 3))
        return dict(persistence=f(per), physics=f(ph[:, 0]), hybrid=f(eh), coverage90=round(float((np.abs(q - lab) <= q90).mean()), 3), n=len(lab))
    rep = dict(train=score(tr), calibration=score(ca), test=score(te), heldout_family_NCA=score(H))
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        g = HistGradientBoostingRegressor(max_iter=120, max_depth=3, random_state=0).fit(X, y)
        ph = st(te, 3); rep["gbm_test_mae"] = round(float(np.abs(ph[:, 0] - ph[:, 1] * g.predict(st(te, 0))).mean()), 3)
    except ImportError:
        rep["gbm_test_mae"] = None
    card = dict(name="heat_residual_v1", status="SYNTHETIC / UNCALIBRATED", target="unmodelled furnace heat loss, kW", model="ridge regression, 6 inputs", base_model=MODEL_REVISION, features=FEATURES,
                mean=mean.round(6).tolist(), std=std.round(6).tolist(), coef=w.round(6).tolist(), intercept=round(b, 6), cov_inv=Ci.tolist(), ood=dict(d95=round(float(np.quantile(d, .95)), 4), d_max=round(float(d.max() * 1.25), 4)),
                interval90=round(q90, 3), bound_frac=0.15, power_ref=1250.0, families=["NMC", "LCO", "NCA"], ridge_lambda=lam, seed=20261227, split="13 train / 3 calibration / 4 test campaigns in order, 3 NCA campaigns held out",
                scores=rep, scores_unit="C error of a 10 min bath-temperature forecast", trained="2026-12-27", expires="2027-12-27", training_hash=hashlib.sha256(X.tobytes() + y.tobytes()).hexdigest()[:16],
                versions=dict(python=sys.version.split()[0], numpy=np.__version__), approval="NOT APPROVED for plant use", rollback="physics-only (hybrid=false)")
    card["sha256"] = hashlib.sha256(json.dumps(card, sort_keys=True).encode()).hexdigest()
    Path(out).mkdir(exist_ok=True); (Path(out) / "heat_residual_v1.json").write_text(json.dumps(card, indent=1, sort_keys=True))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
