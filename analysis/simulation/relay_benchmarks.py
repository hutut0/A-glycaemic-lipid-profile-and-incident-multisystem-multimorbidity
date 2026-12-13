# -*- coding: utf-8 -*-
"""relay_benchmarks.py -- simulation benchmarks for the RELAY framework (RELAY, Fig. 2 / ED Fig. 7).

Four pre-specified benchmark families, each comparing a conventional analysis with the RELAY design.
  SA  regression-dilution calibration  (single draw  vs  RDR-calibrated usual-level estimate)
  SB  leakage-free genetic scores      (in-sample vs cross-fitted weights  x  with / without a pleiotropic locus)
  SC  scale-aware interaction test     (conventional RERI  vs  linear- / spline-main-effect-implied residual RERI)
Parameters are anchored to UK Biobank values used in the paper (METAB-HEP r = 0.31; arm RDRs 0.585/0.764/0.799;
repeat-draw sample 8,311).  All scenarios are reported (no selection).  Fixed seeds; Python 3.7 / numpy 1.21 compatible.

Numerical implementation (2026-11-28): Poisson IRLS with step-halving + warm-started bootstrap refits (the earlier Newton step diverged
for the restricted-cubic-spline fit under convex main effects, returning NaN); SC progress logging.
Usage:  python relay_benchmarks.py OUTDIR [--quick] [--procs 64]
"""
from __future__ import print_function
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys
import time
import json
import argparse
import numpy as np
from multiprocessing import Pool

LOG_RR_TRUE = float(np.log(1.5))


# ----------------------------------------------------------------------------- generic helpers
def pois_irls(X, y, offset, w=None, maxit=50, tol=1e-8, b0=None):
    """Poisson log-link IRLS with step-halving on the weighted negative log-likelihood.
    Returns (beta, cov).  X must contain an intercept column.  b0: optional warm start."""
    n, k = X.shape
    if w is None:
        w = np.ones(n)
    if b0 is None:
        b = np.zeros(k)
        b[0] = np.log(max((w * y).sum(), 0.5) / (w * np.exp(offset)).sum())
    else:
        b = np.array(b0, float).copy()
    def nll(eta):
        return float(np.sum(w * (np.exp(eta) - y * eta)))
    eta = X.dot(b) + offset
    f = nll(eta)
    for _ in range(maxit):
        mu = np.exp(eta)
        XtW = X.T * (w * mu)
        A = XtW.dot(X)
        g = X.T.dot(w * (y - mu))
        try:
            step = np.linalg.solve(A, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(A, g, rcond=None)[0]
        t = 1.0
        for _h in range(30):
            bt = b + t * step
            et = X.dot(bt) + offset
            if np.max(et) < 60:
                ft = nll(et)
                if np.isfinite(ft) and ft <= f + 1e-12 * abs(f):
                    break
            t *= 0.5
        else:
            bt, et, ft = b, eta, f
        delta = np.max(np.abs(bt - b))
        b, eta, f = bt, et, ft
        if delta < tol:
            break
    mu = np.exp(X.dot(b) + offset)
    A = (X.T * (w * mu)).dot(X)
    try:
        cov = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(A)
    return b, cov
def rcs_basis(x, knots):
    """Restricted cubic spline basis (Harrell), linear term + (k-2) non-linear terms, scaled."""
    k = len(knots)
    t = np.asarray(knots, float)
    scale = (t[-1] - t[0]) ** 2
    cols = [x]
    def pos3(v):
        return np.where(v > 0, v, 0.0) ** 3
    for j in range(k - 2):
        term = (pos3(x - t[j])
                - pos3(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
                + pos3(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2]))
        cols.append(term / scale)
    return np.column_stack(cols)


def summarise(est, truth, lo=None, hi=None, reject=None):
    est = np.asarray(est, float)
    out = {"n_rep": int(np.isfinite(est).sum()),
           "est_median": float(np.nanmedian(est)),
           "est_q025": float(np.nanpercentile(est, 2.5)),
           "est_q975": float(np.nanpercentile(est, 97.5)),
           "est_mean": float(np.nanmean(est)),
           "bias_mean": float(np.nanmean(est) - truth) if truth is not None else np.nan}
    if lo is not None and truth is not None:
        lo = np.asarray(lo, float); hi = np.asarray(hi, float)
        cov = (lo <= truth) & (hi >= truth)
        out["coverage"] = float(np.mean(cov))
        out["coverage_mcse"] = float(np.sqrt(out["coverage"] * (1 - out["coverage"]) / len(cov)))
    if reject is not None:
        r = np.asarray(reject, float)
        out["reject_rate"] = float(np.mean(r))
        out["reject_mcse"] = float(np.sqrt(out["reject_rate"] * (1 - out["reject_rate"]) / len(r)))
    return out


# ----------------------------------------------------------------------------- SA  regression dilution
def sa_one(args):
    rho, n_main, n_rep, seed, beta = args
    rng = np.random.default_rng(seed)
    T = 12.0
    lam0 = 5.0 / 1000.0
    xs = rng.standard_normal(n_main)
    u = np.sqrt(rho) * xs                                   # usual (long-term) level, variance rho
    x1 = u + np.sqrt(1 - rho) * rng.standard_normal(n_main)  # single baseline draw, variance 1
    y = rng.poisson(lam0 * T * np.exp(beta * u))             # beta = true log-RR per unit usual level
    X = np.column_stack([np.ones(n_main), x1])
    off = np.full(n_main, np.log(T))
    b, cov = pois_irls(X, y, off)
    bn, sen = b[1], np.sqrt(cov[1, 1])
    # repeat-draw sub-sample: second draw on a random subset
    idx = rng.choice(n_main, n_rep, replace=False)
    x2 = np.sqrt(rho) * xs[idx] + np.sqrt(1 - rho) * rng.standard_normal(n_rep)
    xa = x1[idx] - x1[idx].mean()
    r_hat = (xa * (x2 - x2.mean())).sum() / (xa ** 2).sum()
    resid = x2 - x2.mean() - r_hat * xa
    se_r = np.sqrt((resid ** 2).sum() / (n_rep - 2) / (xa ** 2).sum())
    bc = bn / r_hat
    sec = np.sqrt(sen ** 2 / r_hat ** 2 + bn ** 2 * se_r ** 2 / r_hat ** 4)
    return {"rho": rho, "n_rep": n_rep, "beta": beta,
            "naive": bn, "naive_lo": bn - 1.96 * sen, "naive_hi": bn + 1.96 * sen,
            "cal": bc, "cal_lo": bc - 1.96 * sec, "cal_hi": bc + 1.96 * sec, "rdr_hat": r_hat}


# ----------------------------------------------------------------------------- SB  cross-fitted scores
def sb_one(args):
    n, m, seed, beta, design_pleio_alpha = args
    rng = np.random.default_rng(seed)
    maf = rng.uniform(0.05, 0.5, m)
    G = (rng.random((n, m)) < maf).astype(np.float32) + (rng.random((n, m)) < maf).astype(np.float32)
    G -= G.mean(axis=0)
    h2 = 0.10
    gam = rng.standard_normal(m)
    gx = G.dot(gam.astype(np.float32)).astype(float)
    gx *= np.sqrt(h2) / gx.std()
    # pleiotropic locus (APOE-like): explains ~1% of exposure variance and has a direct effect on outcome
    p_maf = 0.15
    gp = (rng.random(n) < p_maf).astype(float) + (rng.random(n) < p_maf).astype(float)
    gp -= gp.mean()
    gp_eff = np.sqrt(0.01) / gp.std()
    u = rng.standard_normal(n)
    x = gx + gp_eff * gp + 0.5 * u + rng.standard_normal(n) * np.sqrt(max(1 - h2 - 0.01 - 0.25, 0.05))
    y = beta * x + 0.5 * u + design_pleio_alpha * gp / gp.std() + rng.standard_normal(n)
    Gp = np.column_stack([G, gp.astype(np.float32)])
    half = rng.permutation(n)
    a_idx, b_idx = half[: n // 2], half[n // 2:]

    def gwas_w(idx):
        Gi = Gp[idx]
        xi = x[idx] - x[idx].mean()
        return (Gi.T.dot(xi.astype(np.float32)) / (Gi ** 2).sum(axis=0)).astype(np.float32)

    def tsls(score):
        s = score - score.mean()
        xc = x - x.mean(); yc = y - y.mean()
        sx = (s * xc).sum()
        bhat = (s * yc).sum() / sx
        e = yc - bhat * xc
        se = np.sqrt((e ** 2).sum() / (n - 2) * (s ** 2).sum()) / abs(sx)
        f1 = (sx ** 2 / (s ** 2).sum()) / (((xc - sx / (s ** 2).sum() * s) ** 2).sum() / (n - 2))
        return bhat, se, f1

    out = []
    w_all = gwas_w(np.arange(n))
    w_a = gwas_w(a_idx)
    w_b = gwas_w(b_idx)
    for pleio_in in (True, False):
        cols = slice(None) if pleio_in else slice(0, m)
        # in-sample: weights estimated in the same individuals used for 2SLS
        s_in = Gp[:, cols].dot(w_all[cols]).astype(float)
        # cross-fitted: each half scored with weights from the other half
        s_cf = np.empty(n)
        s_cf[a_idx] = Gp[a_idx][:, cols].dot(w_b[cols])
        s_cf[b_idx] = Gp[b_idx][:, cols].dot(w_a[cols])
        for lab, sc in (("in_sample", s_in), ("cross_fitted", s_cf)):
            bh, se, f1 = tsls(sc)
            out.append({"n": n, "m": m, "beta": beta, "pleio_alpha": design_pleio_alpha,
                        "weights": lab, "pleio_locus": "included" if pleio_in else "excluded",
                        "est": bh, "lo": bh - 1.96 * se, "hi": bh + 1.96 * se,
                        "reject": float(abs(bh - 0.0) / se > 1.96), "F": f1})
    return out


# ----------------------------------------------------------------------------- SC  scale-aware interaction
def reri_cells(d, ptime, cell):
    """Observed group-rate RERI with delta-method CI.  cell: 0=neither,1=X1 only,2=X2 only,3=both."""
    D = np.array([d[cell == c].sum() for c in range(4)], float)
    P = np.array([ptime[cell == c].sum() for c in range(4)], float)
    r = D / P
    g = np.log(r[1:] / r[0])
    V = np.full((3, 3), 1.0 / D[0]) + np.diag(1.0 / D[1:])
    reri = np.exp(g[2]) - np.exp(g[0]) - np.exp(g[1]) + 1
    grad = np.array([-np.exp(g[0]), -np.exp(g[1]), np.exp(g[2])])
    se = np.sqrt(grad.dot(V).dot(grad))
    return reri, se


def implied_reri(X, y, off, cell, w=None, b0=None, return_b=False):
    b, _ = pois_irls(X, y, off, w=w, b0=b0)
    mu = np.exp(X.dot(b))                         # predicted rate per unit time
    if w is None:
        w = np.ones(len(y))
    m = np.array([(w * mu)[cell == c].sum() / w[cell == c].sum() for c in range(4)])
    rr = m / m[0]
    if return_b:
        return rr[3] - rr[1] - rr[2] + 1, b
    return rr[3] - rr[1] - rr[2] + 1


def sc_one(args):
    sc, seed, n, B = args
    rng = np.random.default_rng(seed)
    r = sc["r"]; b1 = sc["b1"]; b2 = sc["b2"]; b12 = sc["b12"]; quad = sc["quad"]; lam0 = sc["lam0"]
    T = 12.0
    z1 = rng.standard_normal(n)
    z2 = r * z1 + np.sqrt(1 - r ** 2) * rng.standard_normal(n)
    f1 = z1 + quad * (z1 ** 2 - 1)
    eta = np.log(lam0) + b1 * f1 + b2 * z2 + b12 * z1 * z2
    y = rng.poisson(T * np.exp(eta))
    pt = np.full(n, T)
    off = np.log(pt)
    q1 = np.quantile(z1, 0.75); q2 = np.quantile(z2, 0.75)
    cell = (z1 >= q1).astype(int) + 2 * (z2 >= q2).astype(int)
    obs, obs_se = reri_cells(y, pt, cell)
    Xl = np.column_stack([np.ones(n), z1, z2])
    k1 = np.quantile(z1, [0.05, 0.275, 0.5, 0.725, 0.95]); k2 = np.quantile(z2, [0.05, 0.275, 0.5, 0.725, 0.95])
    Xs = np.column_stack([np.ones(n), rcs_basis(z1, k1), rcs_basis(z2, k2)])
    imp_l, bl = implied_reri(Xl, y, off, cell, return_b=True)
    imp_s, bs = implied_reri(Xs, y, off, cell, return_b=True)
    res_l = []; res_s = []
    for _ in range(B):
        bi = rng.integers(0, n, n)
        yb = y[bi]; cb = cell[bi]
        ob, _ = reri_cells(yb, pt[bi], cb)
        il = implied_reri(Xl[bi], yb, off[bi], cb, b0=bl)
        is_ = implied_reri(Xs[bi], yb, off[bi], cb, b0=bs)
        res_l.append(ob - il); res_s.append(ob - is_)
    res_l = np.array(res_l); res_s = np.array(res_s)
    out = dict(sc)
    out.update({"seed": seed, "events": int(y.sum()), "reri_obs": obs,
                "conv_lo": obs - 1.96 * obs_se, "conv_hi": obs + 1.96 * obs_se,
                "reri_imp_linear": imp_l, "reri_imp_spline": imp_s,
                "resid_linear": obs - imp_l, "resid_spline": obs - imp_s,
                "lin_lo": np.percentile(res_l, 2.5), "lin_hi": np.percentile(res_l, 97.5),
                "spl_lo": np.percentile(res_s, 2.5), "spl_hi": np.percentile(res_s, 97.5)})
    return out


# ----------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--only", default="SA,SB,SC")
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    quick = a.quick
    only = a.only.split(",")
    t0 = time.time()
    pool = Pool(a.procs)
    import csv

    def write_rows(path, rows):
        keys = []
        for r_ in rows:
            for k in r_.keys():
                if k not in keys:
                    keys.append(k)
        with open(path, "w") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            for r_ in rows:
                wr.writerow(r_)

    meta = {"quick": quick, "seed_base": 20261128, "numpy": np.__version__, "python": sys.version.split()[0]}

    # ---------------- SA
    if "SA" in only:
        reps = 40 if quick else 1000
        rhos = [0.40, 0.50, 0.585, 0.60, 0.70, 0.764, 0.799, 0.80, 0.90, 1.00]
        tasks = []
        k = 0
        for n_rep in (8311, 2000):
            for beta in (LOG_RR_TRUE, float(np.log(1.2))):
                if n_rep == 2000 and beta != LOG_RR_TRUE:
                    continue
                for rho in rhos:
                    for i in range(reps):
                        k += 1
                        tasks.append((rho, 50000 if quick else 200000, n_rep, 20261128 + 100000 + k, beta))
        rows = pool.map(sa_one, tasks, chunksize=4)
        write_rows(os.path.join(a.outdir, "SA_reps.csv"), rows)
        summ = []
        for n_rep in (8311, 2000):
            for beta in (LOG_RR_TRUE, float(np.log(1.2))):
                for rho in rhos:
                    sub = [r_ for r_ in rows if r_["rho"] == rho and r_["n_rep"] == n_rep and r_["beta"] == beta]
                    if not sub:
                        continue
                    for meth in ("naive", "cal"):
                        est = np.array([r_[meth] for r_ in sub])
                        lo = np.array([r_[meth + "_lo"] for r_ in sub]); hi = np.array([r_[meth + "_hi"] for r_ in sub])
                        s = summarise(est / beta, 1.0, lo / beta, hi / beta)
                        s.update({"rho": rho, "n_repeat": n_rep, "true_logRR": beta, "method": meth})
                        summ.append(s)
        write_rows(os.path.join(a.outdir, "SA_summary.csv"), summ)
        print("SA done", round(time.time() - t0, 1), flush=True)

    # ---------------- SB
    if "SB" in only:
        reps = 20 if quick else 300
        grid = [(20000, 100), (20000, 500), (20000, 2000), (50000, 500), (50000, 2000)]
        if quick:
            grid = [(10000, 100), (10000, 500)]
        tasks = []
        k = 0
        for (n, m) in grid:
            for i in range(reps):
                k += 1
                tasks.append((n, m, 20261128 + 200000 + k, 0.0, 0.10))
        res = pool.map(sb_one, tasks, chunksize=1)
        rows = [r_ for lst in res for r_ in lst]
        write_rows(os.path.join(a.outdir, "SB_reps.csv"), rows)
        summ = []
        for (n, m) in grid:
            for wts in ("in_sample", "cross_fitted"):
                for pl in ("included", "excluded"):
                    sub = [r_ for r_ in rows if r_["n"] == n and r_["m"] == m and r_["weights"] == wts and r_["pleio_locus"] == pl]
                    s = summarise([r_["est"] for r_ in sub], 0.0, [r_["lo"] for r_ in sub], [r_["hi"] for r_ in sub],
                                  [r_["reject"] for r_ in sub])
                    s.update({"n": n, "m": m, "weights": wts, "pleio_locus": pl,
                              "F_median": float(np.median([r_["F"] for r_ in sub]))})
                    summ.append(s)
        write_rows(os.path.join(a.outdir, "SB_summary.csv"), summ)
        print("SB done", round(time.time() - t0, 1), flush=True)

    # ---------------- SC
    if "SC" in only:
        reps = 16 if quick else 300
        B = 20 if quick else 100
        n = 30000 if quick else 100000
        scen = []
        for b1 in (0.0, 0.25, 0.50, 0.75, 1.00):
            scen.append({"family": "null_linear", "r": 0.31, "b1": b1, "b2": 0.40, "b12": 0.0, "quad": 0.0, "lam0": 0.004})
        for b1 in (0.0, 0.25, 0.50, 0.75, 1.00):
            scen.append({"family": "null_convex", "r": 0.31, "b1": b1, "b2": 0.40, "b12": 0.0, "quad": 0.25, "lam0": 0.004})
        for b12 in (0.05, 0.10, 0.15, 0.20, 0.25):
            scen.append({"family": "power", "r": 0.31, "b1": 0.75, "b2": 0.40, "b12": b12, "quad": 0.0, "lam0": 0.004})
        for r in (0.0, 0.60):
            scen.append({"family": "ed_corr", "r": r, "b1": 0.75, "b2": 0.40, "b12": 0.0, "quad": 0.0, "lam0": 0.004})
        for lam0 in (0.002, 0.010):
            scen.append({"family": "ed_rate", "r": 0.31, "b1": 0.75, "b2": 0.40, "b12": 0.0, "quad": 0.0, "lam0": lam0})
        if quick:
            scen = [scen[0], scen[3], scen[8], scen[13]]
        tasks = []
        k = 0
        for j, s in enumerate(scen):
            s = dict(s); s["scenario"] = j
            for i in range(reps):
                k += 1
                tasks.append((s, 20261128 + 300000 + k, n, B))
        rows = []
        for i_, r_ in enumerate(pool.imap(sc_one, tasks, chunksize=1)):
            rows.append(r_)
            if (i_ + 1) % 300 == 0:
                print("SC progress %d/%d  %.1fs" % (i_ + 1, len(tasks), time.time() - t0), flush=True)
        write_rows(os.path.join(a.outdir, "SC_reps.csv"), rows)
        summ = []
        for j in sorted(set(r_["scenario"] for r_ in rows)):
            sub = [r_ for r_ in rows if r_["scenario"] == j]
            base = {k_: sub[0][k_] for k_ in ("scenario", "family", "r", "b1", "b2", "b12", "quad", "lam0")}
            base["events_median"] = float(np.median([r_["events"] for r_ in sub]))
            for meth, est_k, lo_k, hi_k in (("conventional_RERI", "reri_obs", "conv_lo", "conv_hi"),
                                            ("linear_implied_residual", "resid_linear", "lin_lo", "lin_hi"),
                                            ("spline_implied_residual", "resid_spline", "spl_lo", "spl_hi")):
                lo = np.array([r_[lo_k] for r_ in sub]); hi = np.array([r_[hi_k] for r_ in sub])
                rej = (lo > 0) | (hi < 0)
                pos = lo > 0
                s = summarise([r_[est_k] for r_ in sub], None, None, None, rej)
                s["reject_positive_rate"] = float(np.mean(pos))
                s.update(base); s["method"] = meth
                summ.append(s)
        write_rows(os.path.join(a.outdir, "SC_summary.csv"), summ)
        print("SC done", round(time.time() - t0, 1), flush=True)

    meta["elapsed_s"] = round(time.time() - t0, 1)
    with open(os.path.join(a.outdir, "run_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    pool.close()
    print("ALL DONE", meta, flush=True)


if __name__ == "__main__":
    main()
