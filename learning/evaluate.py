"""Ablation on fresh synthetic campaigns: physics-only vs hybrid at 10 and 60 min horizons.

    python -m learning.evaluate
"""
from __future__ import annotations
import json
import numpy as np
from twin import config as cf, engine as E
from adapters.virtual_plant import VirtualPlant
from .features import vector
from .infer import correction


def run(n=4, hours=4.0, seed=900):
    rng = np.random.default_rng(seed); err = {10: ([], []), 60: ([], [])}; g = []
    for k in range(n):
        c = cf.resolve(dict(power_kw=float(rng.uniform(800, 1250)), duration_h=hours)); vp = VirtualPlant(c, seed=seed + k, mismatch=dict(th_loss=1.0, th_c=1.0, th_kin=0.9, th_dust=1.1))
        u = cf.inputs(c, 1); snaps = []; T = []
        for i in range(int(hours * 6)):
            if i:
                q, info = correction(vector(vp.eng, vp.s)[0], c["chem"], c["power_kw"]); snaps.append((i, vp.s.copy(), q)); g.append(info["g"])
            for _ in range(10):
                vp.step(u, 60.0)
            T.append(float(vp.eng.temps(vp.s)[0][0]))
        for i, s0, q in snaps:
            if i + 6 > len(T) or i % 3:
                continue
            par = cf.params(c); par["q_ml"] = np.array([0.0, q]); eng = E.Engine(par, 2); s = s0.tile(2); ub = cf.inputs(c, 2)
            for m in range(60):
                eng.step(s, ub, 60.0)
                if m + 1 in err:
                    t = eng.temps(s)[0]; ref = T[i + (m + 1) // 10 - 1]
                    err[m + 1][0].append(t[0] - ref); err[m + 1][1].append(t[1] - ref)
    f = lambda v: dict(mae=round(float(np.abs(v).mean()), 2), bias=round(float(np.mean(v)), 2), rmse=round(float(np.sqrt(np.mean(np.square(v)))), 2))
    return {f"{h} min": dict(physics=f(a), hybrid=f(b), n=len(a)) for h, (a, b) in err.items()} | dict(mean_trust=round(float(np.mean(g)), 3))


if __name__ == "__main__":
    print(json.dumps(run(), indent=1))
