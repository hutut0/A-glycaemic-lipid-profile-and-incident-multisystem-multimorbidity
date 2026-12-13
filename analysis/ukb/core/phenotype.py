"""RELAY phenotypic modules (observational layer). Reads cohort.parquet (read-only, input storage) + RELAY extra.parquet (working storage);
writes only to work/ukb_core/out.
E1 measurement reliability & trajectories | E2 organ fingerprints, organ-age equivalents, decline rates, disease RR table
E7 threshold adjudication (is the M x H additive synergy explained by multiplicative / non-linear main effects?)
E8 joint multi-mediator decomposition (VAT hub vs organ-specific paths) | E9 lung components in never-smokers | E10 age windows"""
import os  # Release path configuration; no scientific specification changed.
import os, sys, time, warnings, gc
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"): os.environ[_v] = "1"
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import norm, chi2
from multiprocessing import Pool
warnings.filterwarnings("ignore")
W = (os.environ.get('RELAY_UKB_PIPELINE_ROOT', 'data/ukb_pipeline') + ''); WO = (os.environ.get('RELAY_WORK_ROOT', 'work') + ''); V = WO + "/ukb_core"; OV = V + "/out/"
STEP = sys.argv[1:] or ["e1", "e2", "e7", "e8", "e9", "e10"]
T0 = time.time()
def tm(*a): print(f"[{time.time()-T0:6.0f}s]", *a, flush=True)
D = pd.read_parquet(W + "/pheno/cohort.parquet")
D = D.merge(pd.read_parquet(V + "/pheno/extra.parquet"), on="eid", how="left"); N = len(D); tm("loaded", D.shape)
cens = pd.Timestamp(D.cens_dt.iloc[0]); endfu = D.death_dt.where(D.death_dt.notna() & (D.death_dt < cens), cens)
yrs = lambda a, b: (a - b).dt.days / 365.25
OUTC = ["T2D", "CKD", "CHD", "HF", "AF", "Stroke", "Dementia", "COPD", "Liver", "Injury"]
SYS = {"cardiac": ["CHD", "HF", "AF"], "cerebral": ["Stroke", "Dementia"], "renal": ["CKD"], "metabolic": ["T2D"], "hepatic": ["Liver"], "pulmonary": ["COPD"]}
sysfirst = {s: pd.concat([D[o + "_dt"] for o in oo], axis=1).min(axis=1) for s, oo in SYS.items()}
def sys_dates(t0, k, excl=()):
    M_ = np.stack([((sysfirst[s].where(sysfirst[s] > t0) - t0).dt.days).values.astype(float) for s in SYS if s not in excl], axis=1)
    return t0 + pd.to_timedelta(np.sort(M_, axis=1)[:, k - 1], unit="D")
D["anysys_dt"], D["multisys_dt"] = sys_dates(D.date0, 1), sys_dates(D.date0, 2)
D["anysysNM_dt"], D["multisysNM_dt"] = sys_dates(D.date0, 1, ("metabolic",)), sys_dates(D.date0, 2, ("metabolic",))
D["anysys1_dt"], D["anysysNM1_dt"] = sys_dates(D.date1, 1), sys_dates(D.date1, 1, ("metabolic",))
D["anysys2_dt"] = sys_dates(D.date2, 1)
D["deathcvd_dt"] = D.death_dt.where(D.cod.fillna("").str.startswith("I"))
def surv(ev, t0):
    prev = (ev.notna() & (ev <= t0)).values
    hit = ev.notna() & (ev > t0) & (ev <= endfu)
    py = yrs(ev.where(hit, endfu), t0).values
    return np.where(prev, np.nan, hit.astype(float).values), py
CAT = ("smkf", "ctr0", "ctr1", "ctr2", "dec")
def design(df):
    fc = [c for c in df.columns if c in CAT]
    X = pd.get_dummies(df.astype({c: "category" for c in fc}), columns=fc, drop_first=True, dtype=float)
    X = X.loc[:, X.std() > 0]; X.insert(0, "const", 1.0); return X
def pois(y, py, cl, mask, minev=20):
    dd = pd.concat([pd.Series(y, name="_y"), pd.Series(py, name="_t"), D[cl].reset_index(drop=True)], axis=1)[mask].dropna()
    dd = dd[dd._t > 0]
    if len(dd) < 500 or dd._y.sum() < minev: return None
    X = design(dd.drop(columns=["_y", "_t"]))
    r = sm.GLM(dd._y.values, X.values.astype(float), family=sm.families.Poisson(), offset=np.log(dd._t.values)).fit(cov_type="HC0")
    return r, list(X.columns), len(dd), int(dd._y.sum())
def ols(y, cl, mask, wcol=None):
    cc = cl + ([wcol] if wcol else [])
    dd = pd.concat([pd.Series(y, name="_y"), D[cc].reset_index(drop=True)], axis=1)[mask].dropna()
    if len(dd) < 300: return None
    X = design(dd.drop(columns=["_y"] + ([wcol] if wcol else [])))
    if wcol: r = sm.WLS(dd._y.values, X.values.astype(float), weights=dd[wcol].values).fit(cov_type="HC1")
    else: r = sm.OLS(dd._y.values, X.values.astype(float)).fit(cov_type="HC1")
    return r, list(X.columns), len(dd)
def pois_fast(X, y, off, maxit=60, tol=1e-10):
    """Poisson MLE by Newton-IRLS with step halving (numpy, single-thread); returns params and fitted mean."""
    b = np.zeros(X.shape[1]); b[0] = np.log(y.sum() / np.exp(off).sum())
    eta = X @ b + off; mu = np.exp(eta); ll = np.sum(y * eta - mu)
    for _ in range(maxit):
        g = X.T @ (y - mu); H = (X * mu[:, None]).T @ X
        step = np.linalg.lstsq(H, g, rcond=None)[0]; t = 1.0
        while True:
            bn = b + t * step; etan = X @ bn + off; mun = np.exp(np.clip(etan, -50, 50)); lln = np.sum(y * etan - mun)
            if lln >= ll - 1e-12 or t < 1e-5: break
            t /= 2
        conv = abs(lln - ll) < tol * (abs(ll) + 1); b, eta, mu, ll = bn, etan, mun, lln
        if conv: break
    return b, mu
def coef(r, cl, t):
    if t not in cl: return np.nan, np.nan
    i = cl.index(t); return r.params[i], r.bse[i]
def evalue(rr, lo, hi):
    f = lambda x: x + np.sqrt(x * (x - 1)) if x >= 1 else np.nan
    if rr >= 1: return f(rr), (f(lo) if lo > 1 else 1.0)
    return f(1 / rr), (f(1 / hi) if hi < 1 else 1.0)
zs = lambda x, m: (x - np.nanmean(x[m])) / np.nanstd(x[m])
D["age0sq"] = D.age0 ** 2; D["ht0sq"] = D.ht0 ** 2
D["yrs01"] = yrs(D.date1, D.date0); D["yrs02"] = yrs(D.date2, D.date0)
base = (D.ok0 == 1).values & D[["age0", "sex", "white", "tdi", "smkf", "ctr0"]].notna().all(axis=1).values
tm("base n", int(base.sum()))
L_ = lambda x: np.log(np.clip(x, 1e-3, None))
RAW = {"lcrp": (L_(D.crp0), L_(D.crp1)), "lneut": (L_(D.neut0), L_(D.neut1)), "lnlr": (L_(D.neut0 / D.lymph0), L_(D.neut1 / D.lymph1)),
       "tyg": (np.log(D.tg0 * 88.57 * D.glu0 * 18.016 / 2), np.log(D.tg1 * 88.57 * D.glu1 * 18.016 / 2)), "hba1c": (D.hba1c0, D.hba1c1),
       "hdl": (D.hdl0, D.hdl1), "lggt": (L_(D.ggt0), L_(D.ggt1)), "lalt": (L_(D.alt0), L_(D.alt1)), "ldl": (D.ldl0, D.ldl1)}
for k, (a, b) in RAW.items():
    a = pd.Series(np.asarray(a, float)).replace([np.inf, -np.inf], np.nan).values; b = pd.Series(np.asarray(b, float)).replace([np.inf, -np.inf], np.nan).values
    mu, sd = np.nanmean(a[base]), np.nanstd(a[base]); D["c0_" + k] = (a - mu) / sd; D["c1_" + k] = (b - mu) / sd
# =====================================================================================  E1
if "e1" in STEP:
    rows = []
    pairs = {"INFL": ("I", "I_1"), "METAB": ("M", "M_1"), "HEP": ("H", "H_1")}
    pairs.update({k: ("c0_" + k, "c1_" + k) for k in RAW})
    for lab, (c0, c1) in pairs.items():
        m = base & D[c0].notna().values & D[c1].notna().values; x0, x1 = D[c0].values[m], D[c1].values[m]
        b = np.cov(x0, x1)[0, 1] / np.var(x0, ddof=1); r = np.corrcoef(x0, x1)[0, 1]
        gm = (x0 + x1) / 2; msb = 2 * np.var(gm, ddof=1); msw = np.sum((x0 - x1) ** 2) / 2 / len(x0)
        icc = (msb - msw) / (msb + msw)
        se_b = np.sqrt(np.var(x1 - b * x0, ddof=2) / np.sum((x0 - x0.mean()) ** 2))
        rows.append(dict(marker=lab, n=int(m.sum()), RDR=b, RDR_se=se_b, pearson_r=r, ICC=icc, mean_change_SD=float(np.mean(x1 - x0)),
                         sd_change=float(np.std(x1 - x0)), years=float(np.nanmean(D.yrs01.values[m]))))
    pd.DataFrame(rows).to_csv(OV + "e1_reliability.csv", index=False, float_format="%.5g"); tm("E1 reliability")
    tr = []; us = []
    for k, k1 in (("I", "I_1"), ("M", "M_1"), ("H", "H_1")):
        q = np.nanquantile(D[k].values[(D.ok0 == 1).values], 0.75)
        h0, h1 = (D[k] >= q).values, (D[k1] >= q).values
        m = base & D[k].notna().values & D[k1].notna().values & D.date1.notna().values
        D["_tr"] = np.where(~m, np.nan, np.select([~h0 & ~h1, h0 & ~h1, ~h0 & h1, h0 & h1], [0, 1, 2, 3]))
        for c, nm in ((1, "transient"), (2, "incident"), (3, "persistent")): D["_t" + nm] = (D._tr == c).astype(float).where(D._tr.notna())
        D["_x0"] = D[k]; D["_xu"] = (D[k] + D[k1]) / 2
        for o in ["anysys1", "anysysNM1", "death", "T2D", "CHD", "HF", "CKD", "COPD", "Liver"]:
            ev = D[o + "_dt"] if o + "_dt" in D else D["death_dt"]
            y, py = surv(ev, D.date1)
            f = pois(y, py, ["_ttransient", "_tincident", "_tpersistent", "age1", "sex", "white", "tdi", "smkf"], m)
            if f:
                r, cl, n, e = f
                for nm in ("transient", "incident", "persistent"):
                    b, s = coef(r, cl, "_t" + nm)
                    tr.append(dict(arm=k, outcome=o, category=nm, n=n, events=e, n_cat=int(np.nansum(D["_t" + nm].values[m])), RR=np.exp(b),
                                   lo=np.exp(b - 1.96 * s), hi=np.exp(b + 1.96 * s), p=2 * norm.sf(abs(b / s))))
            for lab, xc in (("baseline_single", "_x0"), ("usual_level_mean2", "_xu")):
                f = pois(y, py, [xc, "age1", "sex", "white", "tdi", "smkf"], m)
                if f:
                    r, cl, n, e = f; b, s = coef(r, cl, xc)
                    us.append(dict(arm=k, outcome=o, exposure=lab, n=n, events=e, logRR=b, se=s, RR=np.exp(b), p=2 * norm.sf(abs(b / s))))
        tm("E1 trajectory", k)
    pd.DataFrame(tr).to_csv(OV + "e1_trajectory.csv", index=False, float_format="%.5g")
    pd.DataFrame(us).to_csv(OV + "e1_usual_level.csv", index=False, float_format="%.5g")
    cc = [c for c in ["I", "M", "H", "bmiz"] + ["c0_" + k for k in RAW] + ["ltl_z"] if c in D.columns]
    D.loc[base, cc].corr().to_csv(OV + "e1_corr.csv", float_format="%.4f"); tm("E1 done")
# =====================================================================================  E2
IMGV = ["PDFF_log", "VAT_log", "thigh_muscle", "LVEF", "LVEDVi", "LVmass_i", "AscAo_distens", "LV_GCS", "LV_GLS", "cIMT", "ASI2",
        "WMH_log", "brain_vol_n", "hippo", "FEV1_2", "grip_2", "fluid_2", "lrt_2"]
EXI = {"WMH_log": ["scal"], "brain_vol_n": ["scal"], "hippo": ["scal"], "FEV1_2": ["ht2"], "thigh_muscle": ["ht2"], "grip_2": ["ht2"]}
def ageeq(r, cl, arm, agec):
    i, j = cl.index(arm), cl.index(agec); b, a = r.params[i], r.params[j]; Vc = r.cov_params()
    Vc = Vc.values if hasattr(Vc, "values") else Vc
    g = np.array([1 / a, -b / a ** 2]); s = float(np.sqrt(g @ np.array([[Vc[i, i], Vc[i, j]], [Vc[j, i], Vc[j, j]]]) @ g))
    return b / a, s, a, np.sqrt(Vc[j, j])
if "e2" in STEP:
    im = D.date2.notna().values
    prev_any = np.zeros(N, bool)
    for o in OUTC[:-1]:
        x = D[o + "_dt"]; prev_any |= (x.notna() & (x <= D.date0)).values
    D["prev_any"] = prev_any.astype(float)
    bb = base & D.bmi0.notna().values
    S = D.loc[bb, ["age0", "sex", "white", "tdi", "bmi0", "med0", "I", "M", "H", "prev_any", "smkf", "ctr0"]].copy()
    S["age0sq"] = S.age0 ** 2; S["bmisq"] = S.bmi0 ** 2; S = design(S)
    lr = sm.GLM(im[bb].astype(float), S.values.astype(float), family=sm.families.Binomial()).fit()
    p_ = lr.predict(S.values.astype(float)); w = np.full(N, np.nan); w[bb] = np.mean(im[bb]) / p_
    lo_, hi_ = np.nanpercentile(w[bb & im], [1, 99]); D["ipw"] = np.clip(w, lo_, hi_)
    pd.Series({"n_base": int(bb.sum()), "n_img": int((bb & im).sum()), "w_p1": lo_, "w_p99": hi_,
               "c_stat_proxy_mean_p_img": float(np.mean(p_[im[bb]])), "mean_p_nonimg": float(np.mean(p_[~im[bb]]))}).to_csv(OV + "e2_ipw_summary.csv", header=False)
    rows = []
    for v in IMGV:
        y = D["o_" + v].values; mm = base & im & ~np.isnan(y); y = zs(y, mm)
        M1 = ["I", "M", "H", "age2", "sex", "white", "tdi", "smkf", "ctr2", "yrs02"] + EXI.get(v, [])
        for mod, cl, wc in (("M1", M1, None), ("M2", M1 + ["bmi0", "med0"], None), ("M3_IPW", M1 + ["bmi0", "med0"], "ipw")):
            f = ols(y, cl, mm, wc)
            if f is None: continue
            r, cn, n = f
            for k in "IMH":
                b, s = coef(r, cn, k); ae, aes, ba, bas = ageeq(r, cn, k, "age2")
                rows.append(dict(domain="imaging", outcome=v, model=mod, arm=k, n=n, beta=b, se=s, p=2 * norm.sf(abs(b / s)), beta_age=ba, se_age=bas,
                                 age_eq_yrs=ae, age_eq_se=aes, age_t=ba / bas))
        tm("E2 imaging", v)
    BF = {"FEV1_0": ("fev1_0", ["ht0"]), "grip_0": ("grip_0", ["ht0"]), "ASI_0": ("asi_0", []), "eGFRcys_0": ("egfrc0", []),
          "SBP_0": ("sbp_0", []), "fluid_0": ("fluid_0", []), "lrt_0": ("lrt_0", []), "LTL_z": ("ltl_z", [])}
    for lab, (c, ex) in BF.items():
        if c not in D.columns or D[c].notna().sum() < 1000: continue
        mm = base & D[c].notna().values; y = zs(D[c].values, mm)
        M1 = ["I", "M", "H", "age0", "sex", "white", "tdi", "smkf", "ctr0"] + ex
        for mod, cl in (("M1", M1), ("M2", M1 + ["bmi0", "med0"])):
            f = ols(y, cl, mm)
            if f is None: continue
            r, cn, n = f
            for k in "IMH":
                b, s = coef(r, cn, k); ae, aes, ba, bas = ageeq(r, cn, k, "age0")
                rows.append(dict(domain="baseline_function", outcome=lab, model=mod, arm=k, n=n, beta=b, se=s, p=2 * norm.sf(abs(b / s)), beta_age=ba,
                                 se_age=bas, age_eq_yrs=ae, age_eq_se=aes, age_t=ba / bas))
        tm("E2 baseline", lab)
    pd.DataFrame(rows).to_csv(OV + "e2_fingerprint_ageeq.csv", index=False, float_format="%.5g")
    RT = {"dFEV1_02": ("fev1_0", "fev1_2", "yrs02", ["ht0"]), "dgrip_02": ("grip_0", "grip_2", "yrs02", ["ht0"]), "dASI_02": ("asi_0", "asi_2", "yrs02", []),
          "dfluid_02": ("fluid_0", "fluid_2", "yrs02", []), "dSBP_02": ("sbp_0", "sbp_2", "yrs02", []),
          "dFEV1_01": ("fev1_0", "fev1_1", "yrs01", ["ht0"]), "dgrip_01": ("grip_0", "grip_1", "yrs01", ["ht0"]), "dASI_01": ("asi_0", "asi_1", "yrs01", []),
          "deGFRcys_01": ("egfrc0", "egfrc1", "yrs01", [])}
    rr = []
    for lab, (c0, c1, yc, ex) in RT.items():
        rate = ((D[c1] - D[c0]) / D[yc]).where(D[yc] > 1).values
        mm = base & np.isfinite(rate); lo, hi = np.nanpercentile(rate[mm], [0.5, 99.5]); rate = np.clip(rate, lo, hi)
        D["_rate"] = rate; D["_b0"] = D[c0]
        M1 = ["I", "M", "H", "age0", "sex", "white", "tdi", "smkf", "ctr0"] + ex
        for mod, cl in (("M1", M1), ("M2", M1 + ["bmi0", "med0"]), ("M2_adjbaseline", M1 + ["bmi0", "med0", "_b0"])):
            f = ols(rate, cl, mm)
            if f is None: continue
            r, cn, n = f
            for k in "IMH":
                b, s = coef(r, cn, k); ae, aes, ba, bas = ageeq(r, cn, k, "age0")
                rr.append(dict(outcome=lab, model=mod, arm=k, n=n, mean_rate=float(np.mean(rate[mm])), beta_per_yr=b, se=s, p=2 * norm.sf(abs(b / s)),
                               pct_of_mean_decline=100 * b / abs(np.mean(rate[mm])), beta_age=ba, age_eq_yrs=ae, age_eq_se=aes, age_t=ba / bas))
        tm("E2 rate", lab)
    pd.DataFrame(rr).to_csv(OV + "e2_decline_rates.csv", index=False, float_format="%.5g")
    dr = []
    OUTD = OUTC + ["anysys", "multisys", "anysysNM", "multisysNM", "death", "deathcvd"]
    for o in OUTD:
        y, py = surv(D[o + "_dt"], D.date0)
        M1 = ["age0", "age0sq", "sex", "white", "tdi", "smkf", "ctr0"]
        for mod, arms, extra in (("M1_mutual", ["I", "M", "H"], []), ("M2_mutual_bmi_med", ["I", "M", "H"], ["bmi0", "med0"]),
                                 ("M1_single_I", ["I"], []), ("M1_single_M", ["M"], []), ("M1_single_H", ["H"], [])):
            f = pois(y, py, arms + M1 + extra, base)
            if f is None: continue
            r, cn, n, e = f
            for k in arms:
                b, s = coef(r, cn, k); R, lo, hi = np.exp(b), np.exp(b - 1.96 * s), np.exp(b + 1.96 * s); ev_, evl = evalue(R, lo, hi)
                dr.append(dict(outcome=o, model=mod, arm=k, n=n, events=e, logRR=b, se=s, RR=R, lo=lo, hi=hi, p=2 * norm.sf(abs(b / s)), Evalue=ev_, Evalue_CI=evl))
        tm("E2 disease", o)
    pd.DataFrame(dr).to_csv(OV + "e2_disease_rr.csv", index=False, float_format="%.5g")
    ob = []
    mI = (D.grp == "IMG").values
    for v in IMGV:
        y = D["ri_" + v].values
        for mod, cl in (("uni_INFL", ["gp_INFL"]), ("uni_METAB", ["gp_METAB"]), ("uni_HEP", ["gp_HEP"]), ("uni_bmi", ["gp_bmi"]),
                        ("mutual", ["gp_INFL", "gp_METAB", "gp_HEP"]), ("mutual_bmi", ["gp_INFL", "gp_METAB", "gp_HEP", "gp_bmi"])):
            f = ols(y, cl, mI & ~np.isnan(y))
            if f is None: continue
            r, cn, n = f
            for k in cl:
                b, s = coef(r, cn, k); ob.append(dict(outcome=v, model=mod, exposure=k[3:], n=n, beta=b, se=s, p=2 * norm.sf(abs(b / s))))
    pd.DataFrame(ob).to_csv(OV + "e2_obs_ri_gwasscale.csv", index=False, float_format="%.5g"); tm("E2 done")
# =====================================================================================  E7
def rcs(x, q=(5, 27.5, 50, 72.5, 95)):
    k = np.nanpercentile(x, q); K = len(k); out = [x]; nm = (k[-1] - k[0]) ** 2
    for j in range(K - 2):
        out.append((np.maximum(x - k[j], 0) ** 3 - np.maximum(x - k[K - 2], 0) ** 3 * (k[K - 1] - k[j]) / (k[K - 1] - k[K - 2])
                    + np.maximum(x - k[K - 1], 0) ** 3 * (k[K - 2] - k[j]) / (k[K - 1] - k[K - 2])) / nm)
    return np.c_[tuple(out)]
E7O = ["T2D", "multisys", "anysys", "anysysNM", "multisysNM", "CKD", "CHD", "HF", "Liver"]
def e7_boot(args):
    o, seed = args
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(G7[o]["y"]), len(G7[o]["y"]))
    return e7_core(G7[o], idx)
def e7_core(g, idx=None):
    y, py, Xs, grp = g["y"], g["py"], g["Xs"], g["grp"]
    if idx is not None: y, py, Xs, grp = y[idx], py[idx], Xs[idx], grp[idx]
    rate = lambda m, v: v[m].sum() / py[m].sum()
    ro = [rate(grp == c, y) for c in range(4)]
    RERI_obs = (ro[3] - ro[1] - ro[2] + ro[0]) / ro[0]
    _, mu = pois_fast(Xs, y, np.log(py))
    rp = [mu[grp == c].sum() / py[grp == c].sum() for c in range(4)]
    RERI_pred = (rp[3] - rp[1] - rp[2] + rp[0]) / rp[0]
    return RERI_obs, RERI_pred, [r / ro[0] for r in ro], [r / rp[0] for r in rp]
G7 = {}
if "e7" in STEP:
    D["g10"] = ((D.M_hi == 1) & (D.H_hi == 0)).astype(float); D["g01"] = ((D.M_hi == 0) & (D.H_hi == 1)).astype(float); D["g11"] = ((D.M_hi == 1) & (D.H_hi == 1)).astype(float)
    D["MxH"] = D.M * D.H
    for nm, x in (("M", D.M.values), ("H", D.H.values), ("I", D.I.values)):
        B = rcs(x)
        for j in range(B.shape[1]): D[f"rc{nm}{j}"] = B[:, j]
    RCM, RCH, RCI = [f"rcM{j}" for j in range(4)], [f"rcH{j}" for j in range(4)], [f"rcI{j}" for j in range(4)]
    cov7 = ["age0", "age0sq", "sex", "white", "tdi", "smkf", "ctr0"]
    rows = []
    for o in E7O:
        y, py = surv(D[o + "_dt"], D.date0)
        fA = pois(y, py, ["g10", "g01", "g11", "I_hi"] + cov7, base)
        fB = pois(y, py, ["M_hi", "H_hi", "I_hi"] + cov7, base)
        fS0 = pois(y, py, RCM + RCH + RCI + cov7, base); fS1 = pois(y, py, RCM + RCH + RCI + ["MxH"] + cov7, base)
        fL0 = pois(y, py, ["M", "H", "I"] + cov7, base)
        r, cl, n, ev = fA; ix = [cl.index(c) for c in ("g10", "g01", "g11")]; b = r.params[ix]; Vv = r.cov_params()[np.ix_(ix, ix)]; RR = np.exp(b)
        reri = RR[2] - RR[0] - RR[1] + 1; gr = np.array([-RR[0], -RR[1], RR[2]]); se = float(np.sqrt(gr @ Vv @ gr))
        cm = np.array([-1, -1, 1]); lmi = float(cm @ b); lmis = float(np.sqrt(cm @ Vv @ cm))
        rb, clb = fB[0], fB[1]; iM, iH = clb.index("M_hi"), clb.index("H_hi"); RM, RH = np.exp(rb.params[iM]), np.exp(rb.params[iH]); VB = rb.cov_params()
        gB = np.array([RM * (RH - 1), RH * (RM - 1)]); seB = float(np.sqrt(gB @ VB[np.ix_([iM, iH], [iM, iH])] @ gB))
        lr = 2 * (fS1[0].llf - fS0[0].llf); bx, sx = coef(fS1[0], fS1[1], "MxH")
        # model-implied RERI: predicted rates of the four observed groups from no-interaction models
        dd = pd.concat([pd.Series(y, name="_y"), pd.Series(py, name="_t"), D[RCM + RCH + RCI + cov7 + ["M", "H", "I", "g10", "g01", "g11"]].reset_index(drop=True)], axis=1)[base].dropna()
        dd = dd[dd._t > 0]; grp = (dd.g10 * 1 + dd.g01 * 2 + dd.g11 * 3).astype(int).values
        Xs = design(dd[RCM + RCH + RCI + cov7]).values.astype(float); Xl = design(dd[["M", "H", "I"] + cov7]).values.astype(float)
        G7[o] = dict(y=dd._y.values, py=dd._t.values, Xs=Xs, grp=grp)
        ro, rp, RRo, RRp = e7_core(G7[o]); _, rpl, _, RRl = e7_core(dict(y=dd._y.values, py=dd._t.values, Xs=Xl, grp=grp))
        if o == E7O[0]:
            _sm = sm.GLM(dd._y.values, Xs, family=sm.families.Poisson(), offset=np.log(dd._t.values)).fit(); _fb, _ = pois_fast(Xs, dd._y.values, np.log(dd._t.values))
            tm("E7 check pois_fast vs statsmodels max|dparam|", float(np.max(np.abs(_sm.params - _fb))))
        rows.append(dict(outcome=o, n=n, events=ev, RR10=RR[0], RR01=RR[1], RR11=RR[2], RERI_adj=reri, RERI_adj_se=se, RERI_adj_p=2 * norm.sf(abs(reri / se)),
                         MI_ratio=np.exp(lmi), MI_lo=np.exp(lmi - 1.96 * lmis), MI_hi=np.exp(lmi + 1.96 * lmis), MI_p=2 * norm.sf(abs(lmi / lmis)),
                         RR_Mhi_noint=RM, RR_Hhi_noint=RH, RERI_implied_multiplicative=(RM - 1) * (RH - 1), RERI_impl_mult_se=seB,
                         RERI_crude_obs=ro, RERI_pred_spline_noint=rp, RERI_pred_linear_noint=rpl,
                         crude_RR10=RRo[1], crude_RR01=RRo[2], crude_RR11=RRo[3], pred_RR10=RRp[1], pred_RR01=RRp[2], pred_RR11=RRp[3],
                         frac_explained_spline=rp / ro if ro != 0 else np.nan, frac_explained_linear=rpl / ro if ro != 0 else np.nan,
                         LRT_MxH_beyond_splines=lr, LRT_p=chi2.sf(lr, 1), b_MxH=bx, se_MxH=sx))
        tm("E7 RERI", o)
    gc.collect(); gc.freeze()
    with Pool(30) as pool:
        bres = {o: pool.map(e7_boot, [(o, 1000 + s) for s in range(200)]) for o in ["T2D", "multisys", "anysysNM", "CKD", "CHD"]}
    for rw in rows:
        if rw["outcome"] in bres:
            a = np.array([(x[0], x[1], x[0] - x[1]) for x in bres[rw["outcome"]]])
            for j, nm in enumerate(("RERI_crude_obs", "RERI_pred_spline_noint", "RERI_obs_minus_pred")):
                rw[nm + "_lo"], rw[nm + "_hi"] = np.percentile(a[:, j], [2.5, 97.5])
    pd.DataFrame(rows).to_csv(OV + "e7_threshold_reri.csv", index=False, float_format="%.5g"); tm("E7 bootstrap done")
    G7.clear()
    qs = np.nanpercentile(D.M.values[base], np.arange(10, 91, 2.5))
    tygraw = np.log(D.tg0 * 88.57 * D.glu0 * 18.016 / 2).values
    def seg_one(o):
        y, py = surv(D[o + "_dt"], D.date0)
        f0 = pois(y, py, ["M", "H", "I"] + cov7, base); dev = []
        for c in qs:
            D["_hinge"] = np.maximum(D.M - c, 0); f = pois(y, py, ["M", "_hinge", "H", "I"] + cov7, base)
            dev.append((c, f[0].llf, coef(f[0], f[1], "M"), coef(f[0], f[1], "_hinge")))
        ll = np.array([d[1] for d in dev]); i = int(np.argmax(ll)); ci = qs[2 * (ll[i] - ll) < 3.84]
        c, _, (b1, s1), (b2, s2) = dev[i]; nb = base & (np.abs(D.M.values - c) < 0.05)
        return dict(outcome=o, scale="log_rate", breakpoint_M=c, bp_lo=ci.min(), bp_hi=ci.max(), slope_below=b1, slope_below_se=s1,
                    slope_change=b2, slope_change_se=s2, LRT_vs_linear=2 * (ll[i] - f0[0].llf), p_naive=chi2.sf(2 * (ll[i] - f0[0].llf), 1),
                    hba1c_at_bp=float(np.nanmedian(D.hba1c0.values[nb])), tyg_at_bp=float(np.nanmedian(tygraw[nb])), n_near_bp=int(nb.sum()))
    gc.collect(); gc.freeze()
    with Pool(7) as pool: seg = pool.map(seg_one, ["T2D", "CKD", "CHD", "HF", "anysysNM", "multisys", "Liver"])
    tm("E7 segmented")
    pd.DataFrame(seg).to_csv(OV + "e7_segmented.csv", index=False, float_format="%.5g")
    cm_ = []
    for h in (39, 42, 48):
        mm = base & (np.abs(D.hba1c0.values - h) <= 0.5)
        cm_.append(dict(anchor=f"HbA1c_{h}", M_median=float(np.nanmedian(D.M.values[mm])), M_pctile=float(np.mean(D.M.values[base] < np.nanmedian(D.M.values[mm])) * 100), n=int(mm.sum())))
    pd.DataFrame(cm_).to_csv(OV + "e7_clinical_anchor.csv", index=False, float_format="%.5g")
    dec = []; drr = []
    D["nlr0"] = D.neut0 / D.lymph0; D["tygraw0"] = np.log(D.tg0 * 88.57 * D.glu0 * 18.016 / 2)
    MK = {"M": ["hba1c0", "glu0", "tg0", "hdl0", "tygraw0", "ldl0"], "H": ["ggt0", "alt0"], "I": ["crp0", "neut0", "nlr0"]}
    for k in "IMH":
        qq = np.nanpercentile(D[k].values[base], np.arange(10, 100, 10)); D["dec"] = np.where(base & D[k].notna().values, np.digitize(D[k].values, qq) + 1, np.nan)
        for d_ in range(1, 11):
            mm = (D.dec == d_).values; r = dict(arm=k, decile=d_, n=int(mm.sum()), arm_mean=float(D[k].values[mm].mean()))
            for c in MK[k]: r[c + "_median"] = float(np.nanmedian(D[c].values[mm])); r[c + "_mean"] = float(np.nanmean(D[c].values[mm]))
            if k == "M":
                hb = D.hba1c0.values[mm]; r["pct_hba1c_39_47"] = float(np.nanmean((hb >= 39) & (hb < 48)) * 100); r["pct_hba1c_ge48"] = float(np.nanmean(hb >= 48) * 100)
                r["pct_diabdx0"] = float(np.nanmean(D.diabdx0.values[mm] == 1) * 100); r["pct_cholmed0"] = float(np.nanmean(D.cholmed0.values[mm]) * 100)
            for o in ["T2D", "CHD", "CKD", "HF", "Liver", "COPD", "anysysNM", "death"]:
                y, py = surv(D[o + "_dt"], D.date0); ok = mm & ~np.isnan(y); r[f"rate_{o}_per1000py"] = 1000 * y[ok].sum() / py[ok].sum()
            dec.append(r)
        oth = [a for a in "IMH" if a != k]
        for o in ["T2D", "CHD", "CKD", "HF", "Liver", "COPD", "anysysNM", "death"]:
            y, py = surv(D[o + "_dt"], D.date0); f = pois(y, py, ["dec"] + oth + cov7, base)
            if f:
                r, cl, n, e = f
                for d_ in range(2, 11):
                    b, s = coef(r, cl, f"dec_{float(d_)}")
                    if np.isnan(b): b, s = coef(r, cl, f"dec_{d_}")
                    drr.append(dict(arm=k, outcome=o, decile=d_, RR=np.exp(b), lo=np.exp(b - 1.96 * s), hi=np.exp(b + 1.96 * s), n=n, events=e))
        tm("E7 deciles", k)
    pd.DataFrame(dec).to_csv(OV + "e7_deciles_markers.csv", index=False, float_format="%.5g")
    pd.DataFrame(drr).to_csv(OV + "e7_decile_rr.csv", index=False, float_format="%.5g"); tm("E7 done")
# =====================================================================================  E8
MEDS = {"VAT": ("o_VAT_log", []), "PDFF": ("o_PDFF_log", []), "cIMT": ("o_cIMT", []), "LVmass": ("o_LVmass_i", []),
        "AoDist": ("o_AscAo_distens", []), "FEV1": ("o_FEV1_2", ["ht2"]), "WMH": ("o_WMH_log", ["scal"])}
SETS = {"full": ["VAT", "PDFF", "cIMT", "LVmass", "AoDist", "FEV1", "WMH"], "core": ["VAT", "PDFF", "cIMT", "FEV1"]}
G8 = {}
def e8_core(key, idx=None):
    g = G8[key]; Y, PY, A, C, Mz = g["y"], g["py"], g["A"], g["C"], g["M"]
    if idx is not None: Y, PY, A, C, Mz = Y[idx], PY[idx], A[idx], C[idx], Mz[idx]
    ls = lambda X, y: np.linalg.lstsq(X, y, rcond=None)[0]
    XA = np.c_[A, C]; K = Mz.shape[1]
    a = np.array([ls(XA, Mz[:, j])[:3] for j in range(K)])            # K x 3: arm -> mediator
    aV = np.zeros((K, 3)); d = np.zeros(K)
    for j in range(1, K):
        cf = ls(np.c_[A, Mz[:, [0]], C], Mz[:, j]); aV[j] = cf[:3]; d[j] = cf[3]
    fo, _ = pois_fast(np.c_[C, Mz, A], Y, np.log(PY)); kc = C.shape[1]
    bM, cdir = fo[kc:kc + K], fo[kc + K:kc + K + 3]
    ft, _ = pois_fast(np.c_[C, A], Y, np.log(PY)); ctot = ft[kc:kc + 3]
    out = {"total": ctot, "direct": cdir, "via_VAT_hub": a[0] * (bM[0] + np.sum(d[1:] * bM[1:]))}
    for j in range(1, K): out[f"via_{g['names'][j]}_notVAT"] = aV[j] * bM[j]
    out["total_indirect"] = out["via_VAT_hub"] + sum(out[f"via_{g['names'][j]}_notVAT"] for j in range(1, K))
    return out
def e8_boot(args):
    key, seed = args; n = len(G8[key]["y"])
    try: return e8_core(key, np.random.default_rng(seed).integers(0, n, n))
    except Exception: return None
if "e8" in STEP:
    t0 = D.date2; covs = ["age2", "sex", "white", "tdi", "smkf", "yrs02", "ctr2"]
    res = []
    for sn, ml in SETS.items():
        cols_m = [MEDS[m][0] for m in ml]; exs = sorted(set(sum([MEDS[m][1] for m in ml], [])))
        for o in ["anysys2", "CHD", "HF", "AF", "Stroke", "T2D", "CKD", "COPD", "Liver"]:
            y, py = surv(D[o + "_dt"], t0)
            dd = pd.concat([pd.Series(y, name="_y"), pd.Series(py, name="_t"), D[["I", "M", "H"] + cols_m + covs + exs].reset_index(drop=True)], axis=1)
            dd = dd[base & D.date2.notna().values].dropna(); dd = dd[dd._t > 0]
            if dd._y.sum() < 40: continue
            Mz = np.c_[tuple((dd[c].values - dd[c].mean()) / dd[c].std() for c in cols_m)]
            C = design(dd[covs + exs]).values.astype(float)
            key = f"{sn}|{o}"; G8[key] = dict(y=dd._y.values, py=dd._t.values, A=dd[["I", "M", "H"]].values, C=C, M=Mz, names=ml)
            est = e8_core(key)
            gc.collect(); gc.freeze()
            with Pool(30) as pool: bs = [b_ for b_ in pool.map(e8_boot, [(key, 7000 + s) for s in range(200)]) if b_ is not None]
            for path, v in est.items():
                bb = np.array([b_[path] for b_ in bs]); tt = np.array([b_["total"] for b_ in bs])
                for i, k in enumerate("IMH"):
                    pr = bb[:, i] / tt[:, i]
                    res.append(dict(set=sn, outcome=o, arm=k, path=path, n=len(dd), events=int(dd._y.sum()), est_logRR=v[i],
                                    lo=np.percentile(bb[:, i], 2.5), hi=np.percentile(bb[:, i], 97.5), prop_of_total=v[i] / est["total"][i],
                                    prop_lo=np.percentile(pr, 2.5), prop_hi=np.percentile(pr, 97.5)))
            G8.pop(key); tm("E8", sn, o, len(dd), int(dd._y.sum()))
    pd.DataFrame(res).to_csv(OV + "e8_joint_mediation.csv", index=False, float_format="%.5g"); tm("E8 done")
# =====================================================================================  E9
if "e9" in STEP:
    def rz(y, xc, m):
        X = D[xc]; ok = ~np.isnan(y) & X.notna().all(axis=1).values & m
        Xm = np.c_[np.ones(ok.sum()), X.values[ok].astype(float)]; b = np.linalg.lstsq(Xm, y[ok], rcond=None)[0]
        r = np.full(N, np.nan); r[ok] = y[ok] - Xm @ b; return (r - np.nanmean(r)) / np.nanstd(r)
    D["_fev1r"] = rz(D.fev1_0.values, ["age0", "age0sq", "sex", "ht0", "ht0sq"], base)
    dfev = ((D.fev1_2 - D.fev1_0) / D.yrs02).where(D.yrs02 > 1); D["_dfev"] = (dfev - dfev.mean()) / dfev.std()
    yC, pyC = surv(D["COPD_dt"], D.date0)
    SM = {"never": (D.smkf == 0).values, "ever": D.smkf.isin([1, 2]).values, "all": np.ones(N, bool)}
    EXP = {"CRP": ["c0_lcrp"], "NEUT": ["c0_lneut"], "NLR": ["c0_lnlr"], "CRP+NEUT": ["c0_lcrp", "c0_lneut"], "CRP+NEUT+M+H": ["c0_lcrp", "c0_lneut", "M", "H"]}
    res = []
    for sn, sm_ in SM.items():
        sk = ["smkf"] if sn != "never" else []
        for en, ex in EXP.items():
            f = pois(yC, pyC, ex + ["age0", "age0sq", "sex", "white", "tdi", "ctr0"] + sk, base & sm_)
            if f:
                for k in ex:
                    b, s = coef(f[0], f[1], k); res.append(dict(stratum=sn, model=en, outcome="COPD_incident", term=k, n=f[2], events=f[3], beta=b, se=s, p=2 * norm.sf(abs(b / s))))
            for lab, yv, cv in (("FEV1_baseline_resid", D._fev1r.values, ["white", "tdi"]), ("dFEV1_per_yr", D._dfev.values, ["age0", "sex", "fev1_0", "ht0", "yrs02", "white", "tdi"])):
                f = ols(yv, ex + cv + sk, base & sm_)
                if f:
                    for k in ex:
                        b, s = coef(f[0], f[1], k); res.append(dict(stratum=sn, model=en, outcome=lab, term=k, n=f[2], events=np.nan, beta=b, se=s, p=2 * norm.sf(abs(b / s))))
    pd.DataFrame(res).to_csv(OV + "e9_lung_components.csv", index=False, float_format="%.5g"); tm("E9 done")
# =====================================================================================  E10
if "e10" in STEP:
    ST = {"age_lt55": base & (D.age0 < 55).values, "age_55_64": base & (D.age0 >= 55).values & (D.age0 < 65).values, "age_ge65": base & (D.age0 >= 65).values,
          "female": base & (D.sex == 0).values, "male": base & (D.sex == 1).values}
    res = []
    qd = {k: np.nanpercentile(D[k].values[base], [25, 75]) for k in "IMH"}
    for o in ["anysysNM", "anysys", "T2D", "CHD", "HF", "CKD", "COPD", "Liver", "death"]:
        y, py = surv(D[o + "_dt"], D.date0)
        for sn, m in ST.items():
            f = pois(y, py, ["I", "M", "H", "age0", "age0sq", "sex", "white", "tdi", "smkf", "ctr0"], m)
            for k in "IMH":
                r = dict(outcome=o, stratum=sn, arm=k)
                if f:
                    b, s = coef(f[0], f[1], k); r.update(n=f[2], events=f[3], RR=np.exp(b), lo=np.exp(b - 1.96 * s), hi=np.exp(b + 1.96 * s), p=2 * norm.sf(abs(b / s)))
                ok = m & ~np.isnan(y) & D[k].notna().values
                q1, q4 = ok & (D[k].values <= qd[k][0]), ok & (D[k].values >= qd[k][1])
                d1, t1, d4, t4 = y[q1].sum(), py[q1].sum(), y[q4].sum(), py[q4].sum()
                r.update(rate_Q1=1000 * d1 / t1, rate_Q4=1000 * d4 / t4, RD_Q4_Q1=1000 * (d4 / t4 - d1 / t1), RD_se=1000 * np.sqrt(d1 / t1 ** 2 + d4 / t4 ** 2))
                res.append(r)
        tm("E10", o)
    pd.DataFrame(res).to_csv(OV + "e10_age_sex_windows.csv", index=False, float_format="%.5g"); tm("E10 done")

# =====================================================================================  E7s (RELAY sensitivity, added 2026-11-25)
# (i) prevalent / undiagnosed diabetes: exclude self-reported doctor-diagnosed diabetes (f.2443) and HbA1c>=48 at baseline;
# (ii) 2-year lag; (iii) breakpoint grid extended to 2.5-97.5th percentile + quadratic convexity test on the log-rate scale.
def e7s_task(args):
    sname, lag, o = args; msk = SETS7[sname]
    t0 = D.date0 if lag == 0 else D.date0 + pd.Timedelta(days=int(round(365.25 * lag)))
    y, py = surv(D[o + "_dt"], t0)
    fA = pois(y, py, ["g10", "g01", "g11", "I_hi"] + cov7, msk)
    fS0 = pois(y, py, RCM + RCH + RCI + cov7, msk); fS1 = pois(y, py, RCM + RCH + RCI + ["MxH"] + cov7, msk)
    r, cl, n, ev = fA; ix = [cl.index(c) for c in ("g10", "g01", "g11")]; b = r.params[ix]; Vv = r.cov_params()[np.ix_(ix, ix)]; RR = np.exp(b)
    reri = RR[2] - RR[0] - RR[1] + 1; gr = np.array([-RR[0], -RR[1], RR[2]]); se = float(np.sqrt(gr @ Vv @ gr))
    lr = 2 * (fS1[0].llf - fS0[0].llf); bx, sx = coef(fS1[0], fS1[1], "MxH")
    dd = pd.concat([pd.Series(y, name="_y"), pd.Series(py, name="_t"), D[RCM + RCH + RCI + cov7 + ["M", "H", "I", "g10", "g01", "g11"]].reset_index(drop=True)], axis=1)[msk].dropna()
    dd = dd[dd._t > 0]; grp = (dd.g10 * 1 + dd.g01 * 2 + dd.g11 * 3).astype(int).values
    Xs = design(dd[RCM + RCH + RCI + cov7]).values.astype(float); Xl = design(dd[["M", "H", "I"] + cov7]).values.astype(float)
    g = dict(y=dd._y.values, py=dd._t.values, Xs=Xs, grp=grp)
    ro, rp, RRo, RRp = e7_core(g); _, rpl, _, _ = e7_core(dict(y=dd._y.values, py=dd._t.values, Xs=Xl, grp=grp))
    row = dict(sample=sname, lag_yrs=lag, outcome=o, n=n, events=ev, RR10=RR[0], RR01=RR[1], RR11=RR[2], RERI_adj=reri, RERI_adj_se=se, RERI_adj_p=2 * norm.sf(abs(reri / se)),
               RERI_crude_obs=ro, RERI_pred_spline_noint=rp, RERI_pred_linear_noint=rpl, frac_explained_spline=rp / ro if ro != 0 else np.nan,
               crude_RR10=RRo[1], crude_RR01=RRo[2], crude_RR11=RRo[3], LRT_MxH_beyond_splines=lr, LRT_p=chi2.sf(lr, 1), b_MxH=bx, se_MxH=sx)
    keep = (sname == "S2_excl_diab_or_HbA1c48" and lag == 0 and o in ("T2D", "multisys"))
    return row, ((sname, lag, o), g) if keep else None
G7S = {}
def e7s_boot(args):
    k, seed = args; g = G7S[k]; rng = np.random.default_rng(seed); idx = rng.integers(0, len(g["y"]), len(g["y"]))
    return e7_core(g, idx)
def seg_task(args):
    sname, o = args; msk = SETS7[sname]
    y, py = surv(D[o + "_dt"], D.date0)
    dd = pd.concat([pd.Series(y, name="_y"), pd.Series(py, name="_t"), D[["M", "H", "I", "hba1c0"] + cov7].reset_index(drop=True)], axis=1)[msk]
    dd = dd.dropna(subset=["_y", "_t", "M", "H", "I"] + cov7); dd = dd[dd._t > 0]
    X0 = design(dd[["M", "H", "I"] + cov7]).values.astype(float); yy = dd._y.values; off = np.log(dd._t.values); m = dd.M.values
    _, mu0 = pois_fast(X0, yy, off); ll0 = float(np.sum(yy * np.log(mu0) - mu0))
    Xq = np.c_[X0, m ** 2]; bq, muq = pois_fast(Xq, yy, off); Hq = (Xq * muq[:, None]).T @ Xq; seq = float(np.sqrt(np.linalg.pinv(Hq)[-1, -1]))
    prof = []
    for pc, c in zip(GRIDP, GRID):
        X = np.c_[X0, np.maximum(m - c, 0)]; b, mu = pois_fast(X, yy, off)
        Hh = (X * mu[:, None]).T @ X; Vh = np.linalg.pinv(Hh)
        prof.append(dict(sample=sname, outcome=o, grid_pctile=pc, breakpoint_M=c, llf=float(np.sum(yy * np.log(mu) - mu)), slope_below=b[1], slope_below_se=float(np.sqrt(Vh[1, 1])),
                         slope_change=b[-1], slope_change_se=float(np.sqrt(Vh[-1, -1]))))
    P_ = pd.DataFrame(prof); i = int(P_.llf.idxmax()); best = P_.loc[i]; ok = 2 * (best.llf - P_.llf) < 3.84
    nb = np.abs(m - best.breakpoint_M) < 0.05
    res = dict(sample=sname, outcome=o, n=len(dd), events=int(yy.sum()), best_pctile=best.grid_pctile, breakpoint_M=best.breakpoint_M,
               bp_lo_pctile=P_.grid_pctile[ok].min(), bp_hi_pctile=P_.grid_pctile[ok].max(), at_grid_boundary=int(best.grid_pctile in (GRIDP[0], GRIDP[-1])),
               slope_below=best.slope_below, slope_below_se=best.slope_below_se, slope_change=best.slope_change, slope_change_se=best.slope_change_se,
               LRT_vs_linear=2 * (best.llf - ll0), quad_b_M2=bq[-1], quad_se_M2=seq, quad_p=2 * norm.sf(abs(bq[-1] / seq)), hba1c_at_bp=float(np.nanmedian(dd.hba1c0.values[nb])))
    return res, P_
if "e7s" in STEP:
    D["g10"] = ((D.M_hi == 1) & (D.H_hi == 0)).astype(float); D["g01"] = ((D.M_hi == 0) & (D.H_hi == 1)).astype(float); D["g11"] = ((D.M_hi == 1) & (D.H_hi == 1)).astype(float)
    D["MxH"] = D.M * D.H
    for nm, x in (("M", D.M.values), ("H", D.H.values), ("I", D.I.values)):
        B = rcs(x)
        for j in range(B.shape[1]): D[f"rc{nm}{j}"] = B[:, j]
    RCM, RCH, RCI = [f"rcM{j}" for j in range(4)], [f"rcH{j}" for j in range(4)], [f"rcI{j}" for j in range(4)]
    cov7 = ["age0", "age0sq", "sex", "white", "tdi", "smkf", "ctr0"]
    diab = (D.diabdx0.values == 1); hb48 = (D.hba1c0.values >= 48)
    SETS7 = {"S0_main": base, "S1_excl_selfrep_diab": base & ~diab, "S2_excl_diab_or_HbA1c48": base & ~diab & ~hb48}
    tm("E7s sets", {k: int(v.sum()) for k, v in SETS7.items()})
    GRIDP = list(np.arange(2.5, 97.6, 2.5)); GRID = list(np.nanpercentile(D.M.values[base], GRIDP))
    tasks = [(s, 0, o) for s in SETS7 for o in ("T2D", "multisys", "anysysNM", "CHD")] + [("S2_excl_diab_or_HbA1c48", 2, o) for o in ("T2D", "multisys", "anysysNM", "CHD")]
    gc.collect(); gc.freeze()
    with Pool(8) as pool: out = pool.map(e7s_task, tasks)
    rows = [a for a, _ in out]
    for _, kg in out:
        if kg is not None: G7S[kg[0]] = kg[1]
    tm("E7s RERI done; bootstrap")
    gc.collect(); gc.freeze()
    with Pool(30) as pool:
        bres = {k: pool.map(e7s_boot, [(k, 5000 + s) for s in range(100)]) for k in G7S}
    for rw in rows:
        k = (rw["sample"], rw["lag_yrs"], rw["outcome"])
        if k in bres:
            a = np.array([(x[0], x[1], x[0] - x[1]) for x in bres[k]])
            for j, nm in enumerate(("RERI_crude_obs", "RERI_pred_spline_noint", "RERI_obs_minus_pred")):
                rw[nm + "_lo"], rw[nm + "_hi"] = np.percentile(a[:, j], [2.5, 97.5])
    pd.DataFrame(rows).to_csv(OV + "e7s_reri_sensitivity.csv", index=False, float_format="%.5g"); tm("E7s bootstrap done")
    # deciles of METAB within S2 (cut-points from the main sample)
    S2 = SETS7["S2_excl_diab_or_HbA1c48"]; qq = np.nanpercentile(D.M.values[base], np.arange(10, 100, 10))
    D["dec"] = np.where(base & D.M.notna().values, np.digitize(D.M.values, qq) + 1, np.nan)
    drr = []
    for o in ("T2D", "CHD", "CKD", "multisys"):
        y, py = surv(D[o + "_dt"], D.date0); f = pois(y, py, ["dec", "H", "I"] + cov7, S2)
        for d_ in range(1, 11):
            mm = S2 & (D.dec.values == d_) & ~np.isnan(y); rr = dict(sample="S2_excl_diab_or_HbA1c48", outcome=o, decile=d_, n=int(mm.sum()), events=int(np.nansum(y[mm])),
                                                                 rate_per1000py=1000 * y[mm].sum() / py[mm].sum())
            if d_ > 1 and f:
                r, cl, n, e = f; b, s = coef(r, cl, f"dec_{float(d_)}")
                if np.isnan(b): b, s = coef(r, cl, f"dec_{d_}")
                rr.update(RR=np.exp(b), lo=np.exp(b - 1.96 * s), hi=np.exp(b + 1.96 * s))
            drr.append(rr)
    pd.DataFrame(drr).to_csv(OV + "e7s_decile_rr_S2.csv", index=False, float_format="%.5g"); tm("E7s deciles done")
    gc.collect(); gc.freeze()
    st_ = [("S0_main", o) for o in ("T2D", "CHD", "CKD", "multisys")] + [("S2_excl_diab_or_HbA1c48", o) for o in ("T2D", "CHD", "multisys")]
    with Pool(7) as pool: sg = pool.map(seg_task, st_)
    pd.DataFrame([a for a, _ in sg]).to_csv(OV + "e7s_segmented_ext.csv", index=False, float_format="%.5g")
    pd.concat([b_ for _, b_ in sg]).to_csv(OV + "e7s_segmented_profile.csv", index=False, float_format="%.6g"); tm("E7s done")
open(OV + "DONE_pheno_" + "_".join(STEP), "w").close(); tm("phenotype done", STEP)
