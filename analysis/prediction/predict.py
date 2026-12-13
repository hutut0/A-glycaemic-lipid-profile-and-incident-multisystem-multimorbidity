# -*- coding: utf-8 -*-
"""RELAY -- multi-system disease prediction from routine blood signals (UK Biobank).
Pre-specified design (see the original study prespecification (not bundled), section 3.2):
  outcomes : 9 incident diseases, all-cause death, any-of-9, >=2 systems, injury (negative control)
  models   : M0 age+sex | M1 + ethnicity, Townsend, smoking, BMI, SBP, medication | M2 = M1 + METAB, INFL, HEP
             sensitivity: single signals added to M1; M3 = M1 + 6 components + eGFR; M2q = M2 + squared signals
  validation: 5-fold internal-external cross-validation by assessment centre (all fitting inside training folds)
  metrics  : Harrell C (pooled out-of-fold), delta-C with 200 bootstrap resamples, 10-y AUC, calibration slope,
             competing-risk-aware 10-y calibration by decile (Aalen-Johansen), top-quintile capture and NRI.
Only aggregated summaries are written to figdata/ (no individual-level rows)."""
import os  # Release path configuration; no scientific specification changed.
import os, sys, time, warnings, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
warnings.filterwarnings("ignore")
HERE = os.path.expanduser(os.path.join(os.environ.get("RELAY_CODE_ROOT", "analysis"), 'prediction'))
sys.path.insert(0, HERE)
from cox import cox_fit, breslow_cumhaz, harrell_c, aj_cif, aj_curve, _cindex
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.metrics import roc_auc_score

OUTDIR = os.path.expanduser((os.environ.get('RELAY_WORK_ROOT', 'work') + '/prediction/figdata/pred/'))
os.makedirs(OUTDIR, exist_ok=True)
src = open(os.path.expanduser(os.path.join(os.environ.get("RELAY_CODE_ROOT", "analysis"), 'ukb/core/phenotype.py'))).read().split(
    "# =====================================================================================  E1")[0]
sys.argv = ["phenotype.py", "none"]
G = {"__name__": "relay_head"}
exec(compile(src, "phenotype_head", "exec"), G)
D, base, surv, cens, tm = G["D"], G["base"], G["surv"], G["cens"], G["tm"]
N = len(D)

# ------------------------------------------------------------------ sample and covariates
ok = base & D.bmi0.notna().values & D.sbp_0.notna().values & D.med0.notna().values & D.smkf.notna().values
ix = np.flatnonzero(ok)
n = len(ix)
tm("analysis sample", n)
z = lambda v: (v - np.nanmean(v)) / np.nanstd(v)
age = D.age0.values[ix]
cov = dict(age=z(age), age2=z((age - age.mean()) ** 2), sex=D.sex.values[ix].astype(float), white=D.white.values[ix].astype(float),
           tdi=z(D.tdi.values[ix]), smk1=(D.smkf.values[ix] == 1).astype(float), smk2=(D.smkf.values[ix] == 2).astype(float),
           bmi=z(D.bmi0.values[ix]), sbp=z(D.sbp_0.values[ix]), med=D.med0.values[ix].astype(float))
SIG = {k: D[k].values[ix].astype(float) for k in ("M", "I", "H")}
COMP = ["c0_lcrp", "c0_lnlr", "c0_tyg", "c0_hba1c", "c0_hdl", "c0_lggt"]
egfr = z(D.egfr0.values[ix])
egfr = np.where(np.isnan(egfr), 0.0, egfr)
M0c = ["age", "age2", "sex"]
M1c = M0c + ["white", "tdi", "smk1", "smk2", "bmi", "sbp", "med"]
mk = lambda cols, extra=(): np.ascontiguousarray(np.column_stack([cov[c] for c in cols] + list(extra)), dtype=np.float64)
XS = {"M0": mk(M0c), "M1": mk(M1c)}
XS["M2"] = mk(M1c, [SIG["M"], SIG["I"], SIG["H"]])
XS["M2_M"] = mk(M1c, [SIG["M"]]); XS["M2_I"] = mk(M1c, [SIG["I"]]); XS["M2_H"] = mk(M1c, [SIG["H"]])
XS["M3"] = mk(M1c, [np.nan_to_num(D[c].values[ix]) for c in COMP] + [egfr])
XS["M2q"] = mk(M1c, [SIG["M"], SIG["I"], SIG["H"], SIG["M"] ** 2, SIG["I"] ** 2, SIG["H"] ** 2])
MODELS = list(XS.keys())
CIFM = ["M0", "M1", "M2"]
# ------------------------------------------------------------------ folds by assessment centre
ctr = D.ctr0.values[ix]
uc, cn = np.unique(ctr, return_counts=True)
fold_of = {}
tot = np.zeros(5)
for c, k in sorted(zip(uc, cn), key=lambda x: -x[1]):
    f = int(np.argmin(tot)); fold_of[c] = f; tot[f] += k
fold = np.array([fold_of[c] for c in ctr])
pd.DataFrame(dict(fold=range(5), n=tot.astype(int), centres=[sum(1 for c in fold_of if fold_of[c] == f) for f in range(5)])).to_csv(OUTDIR + "pred_folds.csv", index=False)
# ------------------------------------------------------------------ outcomes
DIS = ["T2D", "CKD", "CHD", "HF", "AF", "Stroke", "Dementia", "COPD", "Liver"]
prev_any = np.zeros(N, bool)
for o in DIS:
    x = D[o + "_dt"]; prev_any |= (x.notna() & (x <= D.date0)).values
dth_flag = (D.death_dt.notna() & (D.death_dt <= cens)).values
OUTS = {}
for o, col, extra_excl in [(o, o + "_dt", False) for o in DIS] + [("death", "death_dt", False), ("AnyDisease", "anysys_dt", True),
                                                                   ("Multimorbidity", "multisys_dt", True), ("Injury", "Injury_dt", False)]:
    y, py = surv(D[col], D.date0)
    keep = ok & ~np.isnan(y) & (py > 0)
    if extra_excl: keep &= ~prev_any
    keep = keep[ix]; hit = (y[ix] == 1); t = py[ix]
    comp = (~hit) & dth_flag[ix] if o != "death" else np.zeros(n, bool)
    st = np.where(hit, 1, np.where(comp, 2, 0))
    OUTS[o] = dict(keep=keep, t=np.where(keep, t, 1.0), hit=(hit & keep).astype(float), comp=(comp & keep).astype(float), st=st)
    tm("outcome", o, int(keep.sum()), int((hit & keep).sum()))
GRID = np.arange(0, 10.001, 0.25)

def cif_pred(lpc, H0c, lpd, H0d, tau_idx=-1):
    ec, ed = np.exp(lpc), (np.exp(lpd) if lpd is not None else None)
    cif = np.zeros(len(lpc)); Sprev = np.ones(len(lpc))
    for k in range(1, len(GRID)):
        dc = (H0c[k] - H0c[k - 1]) * ec
        dd = (H0d[k] - H0d[k - 1]) * ed if ed is not None else 0.0
        Snext = Sprev * np.exp(-(dc + dd))
        cif += dc / (dc + dd + 1e-300) * (Sprev - Snext)
        Sprev = Snext
    return cif

def task(a):
    o, f = a
    S = OUTS[o]; keep = S["keep"]
    tr = keep & (fold != f); te = keep & (fold == f)
    res = {"o": o, "f": f, "te": np.flatnonzero(te)}
    ttr, htr = S["t"][tr], S["hit"][tr]
    for m in MODELS:
        X = XS[m]; b, se, ll = cox_fit(X[tr], ttr, htr)
        lp = X[te] @ b; res["lp_" + m] = lp
        if m in CIFM:
            H0 = breslow_cumhaz(X[tr], ttr, htr, b, GRID)
            if o == "death":
                res["cif_" + m] = 1 - np.exp(-H0[-1] * np.exp(lp))
            else:
                bd, _, _ = cox_fit(X[tr], ttr, S["comp"][tr])
                Hd = breslow_cumhaz(X[tr], ttr, S["comp"][tr], bd, GRID)
                res["cif_" + m] = cif_pred(lp, H0, X[te] @ bd, Hd)
    return res

def metrics(o):
    S = OUTS[o]; k = S["keep"]
    t, h, st = S["t"][k], S["hit"][k], S["st"][k]
    lp = {m: OOF[o]["lp_" + m][k] for m in MODELS}
    cif = {m: OOF[o]["cif_" + m][k] for m in CIFM}
    age_k, sex_k = age[k], D.sex.values[ix][k]
    fo = fold[k]
    rows, cal, cap, sub = [], [], [], []
    ranks = {}
    for m in MODELS:
        u, r = np.unique(lp[m], return_inverse=True); ranks[m] = ((r + 1).astype(np.int64), len(u))
    nn = len(t)
    rng = np.random.RandomState(7 + sum(map(ord, o)))
    B = 200
    bt = {m: np.empty(B) for m in MODELS}
    for b in range(B):
        ii = rng.randint(0, nn, nn)
        for m in MODELS:
            r, nr = ranks[m]
            c, ti, tt = _cindex(lp[m][ii], t[ii], h[ii], r[ii], nr)
            bt[m][b] = (c + 0.5 * ti) / tt
    cpt = {m: harrell_c(lp[m], t, h) for m in MODELS}
    fc = {m: [harrell_c(lp[m][fo == f], t[fo == f], h[fo == f]) for f in range(5)] for m in ("M1", "M2")}
    case10 = (h == 1) & (t <= 10); ctrl10 = (t > 10) | ((st == 2) & (t <= 10))
    for m in MODELS:
        d = bt[m] - bt["M1"]
        dpt = cpt[m] - cpt["M1"]
        r = dict(outcome=o, model=m, n=nn, events=int(h.sum()), events10=int(case10.sum()), C=cpt[m],
                 C_lo=np.percentile(bt[m], 2.5), C_hi=np.percentile(bt[m], 97.5), dC_vs_M1=dpt,
                 dC_lo=np.percentile(d, 2.5), dC_hi=np.percentile(d, 97.5),
                 dC_P=float(2 * min((d <= 0).mean(), (d >= 0).mean())) if m != "M1" else np.nan)
        if m in ("M1", "M2"):
            r.update(C_fold_min=min(fc[m]), C_fold_max=max(fc[m]))
        if m in CIFM:
            sel = case10 | ctrl10
            try: r["AUC10"] = roc_auc_score(case10[sel], lp[m][sel])
            except Exception: r["AUC10"] = np.nan
            b1, s1, _ = cox_fit(lp[m][:, None], t, h); r["cal_slope"] = b1[0]; r["cal_slope_se"] = s1[0]
        rows.append(r)
    # calibration deciles and capture
    for m in ("M1", "M2"):
        q = np.quantile(cif[m], np.linspace(0, 1, 11)); q[-1] += 1
        dec = np.clip(np.searchsorted(q, cif[m], side="right") - 1, 0, 9)
        for d_ in range(10):
            s = dec == d_
            cal.append(dict(outcome=o, model=m, decile=d_ + 1, n=int(s.sum()), pred=float(cif[m][s].mean()),
                            obs=aj_cif(t[s], st[s], 10.0) if s.sum() > 50 else np.nan, events10=int(case10[s].sum())))
    thr = {m: np.quantile(cif[m], 0.8) for m in ("M1", "M2")}
    f1, f2 = cif["M1"] >= thr["M1"], cif["M2"] >= thr["M2"]
    def capstats(ii):
        c_, k_ = case10[ii], ctrl10[ii]
        return (f1[ii][c_].mean(), f2[ii][c_].mean(), f1[ii][k_].mean(), f2[ii][k_].mean())
    pt = capstats(np.arange(nn)); bs = np.array([capstats(rng.randint(0, nn, nn)) for _ in range(100)])
    nri_e = pt[1] - pt[0]; nri_n = pt[2] - pt[3]
    be = bs[:, 1] - bs[:, 0]; bn_ = bs[:, 2] - bs[:, 3]
    cap.append(dict(outcome=o, sens_top20_M1=pt[0], sens_top20_M2=pt[1], flag_ctrl_M1=pt[2], flag_ctrl_M2=pt[3],
                    NRI_event=nri_e, NRI_event_lo=np.percentile(be, 2.5), NRI_event_hi=np.percentile(be, 97.5),
                    NRI_nonevent=nri_n, NRI_nonevent_lo=np.percentile(bn_, 2.5), NRI_nonevent_hi=np.percentile(bn_, 97.5),
                    NRI_total=nri_e + nri_n, NRI_total_lo=np.percentile(be + bn_, 2.5), NRI_total_hi=np.percentile(be + bn_, 97.5)))
    # subgroups
    for lab, msk in (("age<60", age_k < 60), ("age>=60", age_k >= 60), ("men", sex_k == 1), ("women", sex_k == 0)):
        if h[msk].sum() < 50: continue
        c1 = harrell_c(lp["M1"][msk], t[msk], h[msk]); c2 = harrell_c(lp["M2"][msk], t[msk], h[msk])
        ii0 = np.flatnonzero(msk); dd = []
        for _ in range(100):
            ii = rng.choice(ii0, len(ii0))
            dd.append(harrell_c(lp["M2"][ii], t[ii], h[ii]) - harrell_c(lp["M1"][ii], t[ii], h[ii]))
        sub.append(dict(outcome=o, subgroup=lab, n=int(msk.sum()), events=int(h[msk].sum()), C_M1=c1, C_M2=c2, dC=c2 - c1,
                        dC_lo=np.percentile(dd, 2.5), dC_hi=np.percentile(dd, 97.5)))
    # curves for composite outcomes
    curves = []
    if o in ("AnyDisease", "Multimorbidity", "T2D", "CHD", "COPD", "Liver", "death"):
        gg = np.arange(0, 12.01, 0.5)
        for m in ("M1", "M2"):
            q = np.quantile(cif[m], [0.1, 0.9]); grp = np.where(cif[m] <= q[0], "D1", np.where(cif[m] >= q[1], "D10", "D2-9"))
            for gname in ("D1", "D2-9", "D10"):
                s = grp == gname
                cv = aj_curve(t[s], st[s], gg)
                for g_, c_ in zip(gg, cv): curves.append(dict(outcome=o, model=m, group=gname, t=g_, cif=c_, n=int(s.sum())))
    # full-sample hazard ratios (M2) and LR test M2 vs M1
    return rows, cal, cap, sub, curves

def hr_full(o):
    S = OUTS[o]; k = S["keep"]
    b, se, ll = cox_fit(XS["M2"][k], S["t"][k], S["hit"][k]); b1, se1, ll1 = cox_fit(XS["M1"][k], S["t"][k], S["hit"][k])
    out = []
    for j, nm in enumerate(["METAB", "INFL", "HEP"]):
        jj = XS["M2"].shape[1] - 3 + j
        out.append(dict(outcome=o, signal=nm, HR=np.exp(b[jj]), lo=np.exp(b[jj] - 1.96 * se[jj]), hi=np.exp(b[jj] + 1.96 * se[jj]),
                        p=float(2 * __import__("scipy.stats", fromlist=["norm"]).norm.sf(abs(b[jj] / se[jj]))), n=int(k.sum()), events=int(S["hit"][k].sum()),
                        LR_chi2_3df=2 * (ll - ll1)))
    return out

if __name__ == "__main__":
    t0 = time.time()
    jobs = [(o, f) for o in OUTS for f in range(5)]
    with Pool(60) as pool: res = pool.map(task, jobs, chunksize=1)
    tm("stage 1 (CV fits) done", round(time.time() - t0))
    OOF = {o: {k: np.full(n, np.nan) for k in (["lp_" + m for m in MODELS] + ["cif_" + m for m in CIFM])} for o in OUTS}
    for r in res:
        for k_, v in r.items():
            if k_ in ("o", "f", "te"): continue
            OOF[r["o"]][k_][r["te"]] = v
    del res
    with Pool(len(OUTS)) as pool:
        outs = pool.map(metrics, list(OUTS)); hrs = pool.map(hr_full, list(OUTS))
    tm("stage 2 (metrics) done", round(time.time() - t0))
    pd.DataFrame([r for o in outs for r in o[0]]).to_csv(OUTDIR + "pred_metrics.csv", index=False, float_format="%.5g")
    pd.DataFrame([r for o in outs for r in o[1]]).to_csv(OUTDIR + "pred_calibration.csv", index=False, float_format="%.5g")
    pd.DataFrame([r for o in outs for r in o[2]]).to_csv(OUTDIR + "pred_capture.csv", index=False, float_format="%.5g")
    pd.DataFrame([r for o in outs for r in o[3]]).to_csv(OUTDIR + "pred_subgroups.csv", index=False, float_format="%.5g")
    pd.DataFrame([r for o in outs for r in o[4]]).to_csv(OUTDIR + "pred_curves.csv", index=False, float_format="%.5g")
    pd.DataFrame([r for o in hrs for r in o]).to_csv(OUTDIR + "pred_hr_M2.csv", index=False, float_format="%.5g")
    json.dump(dict(n_sample=int(n), models=MODELS, folds=5, grid_years=10), open(OUTDIR + "pred_meta.json", "w"))
    tm("ALL DONE", round(time.time() - t0))
