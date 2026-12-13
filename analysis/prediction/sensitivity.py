# -*- coding: utf-8 -*-
"""RELAY -- prediction pipeline, calibration-driven variant.
Usage: python sensitivity.py LO HI MODE TAG
  LO/HI : winsorisation percentiles applied to the three signals (unsupervised; no outcome information used)
  MODE  : full | lm2 (2-year landmark: drop events/censoring within the first 2 y) | t2d_nohba1c (T2D only, baseline HbA1c < 48 mmol/mol)
In the output, model 'M2' is the winsorised three-signal model and 'M2raw' the original linear model (reported as sensitivity)."""
import os  # Release path configuration; no scientific specification changed.
import os, sys, json, time
sys.path.insert(0, os.path.expanduser(os.path.join(os.environ.get("RELAY_CODE_ROOT", "analysis"), 'prediction')))
lo, hi, mode, tag = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]
import predict as P
import numpy as np, pandas as pd
from multiprocessing import Pool
OUT = os.path.expanduser((os.environ.get('RELAY_WORK_ROOT', 'work') + '/prediction/figdata/pred_%s/') % tag); os.makedirs(OUT, exist_ok=True); P.OUTDIR = OUT
z = lambda v: (v - v.mean()) / v.std()
def w(v):
    a, b = np.percentile(v, [lo, hi]); return z(np.clip(v, a, b))
S = {k: w(P.SIG[k]) for k in "MIH"}
XS, mk, M1c = P.XS, P.mk, P.M1c
XS["M2raw"] = XS["M2"]
XS["M2"] = mk(M1c, [S["M"], S["I"], S["H"]])
XS["M2_M"] = mk(M1c, [S["M"]]); XS["M2_I"] = mk(M1c, [S["I"]]); XS["M2_H"] = mk(M1c, [S["H"]])
XS["M2q"] = mk(M1c, [S["M"], S["I"], S["H"], S["M"] ** 2, S["I"] ** 2, S["H"] ** 2])
P.MODELS = list(XS.keys()); P.CIFM = ["M0", "M1", "M2", "M2raw", "M2q"]
if mode == "lm2":
    new = {}
    for o, s in P.OUTS.items():
        k2 = s["keep"] & (s["t"] > 2.0)
        new[o] = dict(keep=k2, t=np.where(k2, s["t"] - 2.0, 1.0), hit=s["hit"] * k2, comp=s["comp"] * k2, st=s["st"])
    P.OUTS = new
elif mode == "t2d_nohba1c":
    hb = P.D.hba1c0.values[P.ix]; thr = 48.0 if np.nanmedian(hb) > 20 else 6.5
    s = P.OUTS["T2D"]; k2 = s["keep"] & (hb < thr)
    P.OUTS = {"T2D": dict(keep=k2, t=np.where(k2, s["t"], 1.0), hit=s["hit"] * k2, comp=s["comp"] * k2, st=s["st"])}
    print("HbA1c threshold", thr, "n", int(k2.sum()), "events", int((s["hit"] * k2).sum()))
t0 = time.time()
jobs = [(o, f) for o in P.OUTS for f in range(5)]
with Pool(60) as pool: res = pool.map(P.task, jobs, chunksize=1)
print("stage1", round(time.time() - t0), flush=True)
n = P.n
OOF = {o: {k: np.full(n, np.nan) for k in (["lp_" + m for m in P.MODELS] + ["cif_" + m for m in P.CIFM])} for o in P.OUTS}
for r in res:
    for k_, v in r.items():
        if k_ in ("o", "f", "te"): continue
        OOF[r["o"]][k_][r["te"]] = v
del res
P.OOF = OOF
with Pool(len(P.OUTS)) as pool:
    outs = pool.map(P.metrics, list(P.OUTS)); hrs = pool.map(P.hr_full, list(P.OUTS))
for nm, j in (("metrics", 0), ("calibration", 1), ("capture", 2), ("subgroups", 3), ("curves", 4)):
    pd.DataFrame([r for o in outs for r in o[j]]).to_csv(OUT + "pred_%s.csv" % nm, index=False, float_format="%.5g")
pd.DataFrame([r for o in hrs for r in o]).to_csv(OUT + "pred_hr_M2.csv", index=False, float_format="%.5g")
json.dump(dict(n_sample=int(n), models=P.MODELS, winsor=[lo, hi], mode=mode), open(OUT + "pred_meta.json", "w"))
print("ALL DONE", round(time.time() - t0), flush=True)
