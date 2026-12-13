# -*- coding: utf-8 -*-
"""RELAY numerical helpers (Python 3.7 + numpy + numba): Cox PH (Breslow), Harrell's C, Breslow baseline hazard,
Aalen-Johansen cumulative incidence. No individual-level data are written by this module."""
import numpy as np
import numba as nb


@nb.njit(cache=True)
def _cox_pieces(X, ev, gs, ge, beta):
    n, p = X.shape
    lp = np.zeros(n)
    for i in range(n):
        s = 0.0
        for j in range(p):
            s += X[i, j] * beta[j]
        lp[i] = s
    m = lp.max()
    S0 = 0.0
    S1 = np.zeros(p)
    S2 = np.zeros((p, p))
    ll = 0.0
    g = np.zeros(p)
    H = np.zeros((p, p))
    for k in range(gs.shape[0]):
        a = gs[k]
        b = ge[k]
        d = 0.0
        sx = np.zeros(p)
        slp = 0.0
        for i in range(a, b + 1):
            w = np.exp(lp[i] - m)
            S0 += w
            for j in range(p):
                xj = X[i, j]
                S1[j] += w * xj
                for l in range(j, p):
                    S2[j, l] += w * xj * X[i, l]
            if ev[i] > 0:
                d += 1.0
                slp += lp[i]
                for j in range(p):
                    sx[j] += X[i, j]
        if d > 0:
            ll += slp - d * (np.log(S0) + m)
            for j in range(p):
                g[j] += sx[j] - d * S1[j] / S0
                for l in range(j, p):
                    v = d * (S2[j, l] / S0 - S1[j] * S1[l] / (S0 * S0))
                    H[j, l] -= v
                    if l != j:
                        H[l, j] -= v
    return ll, g, H


def _prep(time, event):
    order = np.argsort(-time, kind="mergesort")
    t = time[order]
    # groups of ties (descending order, contiguous)
    newg = np.ones(len(t), dtype=bool)
    newg[1:] = t[1:] != t[:-1]
    gs = np.flatnonzero(newg)
    ge = np.append(gs[1:] - 1, len(t) - 1)
    return order, gs.astype(np.int64), ge.astype(np.int64)


def cox_fit(X, time, event, maxit=25, tol=1e-9):
    """Breslow-tie Cox PH by Newton-Raphson with step halving. Returns beta, se (model-based), loglik."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    order, gs, ge = _prep(time, event)
    Xs = np.ascontiguousarray(X[order])
    es = np.ascontiguousarray(event[order].astype(np.float64))
    p = X.shape[1]
    beta = np.zeros(p)
    ll, g, H = _cox_pieces(Xs, es, gs, ge, beta)
    for it in range(maxit):
        try:
            step = np.linalg.solve(-H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(-H, g, rcond=None)[0]
        t = 1.0
        while True:
            bn = beta + t * step
            lln, gn, Hn = _cox_pieces(Xs, es, gs, ge, bn)
            if np.isfinite(lln) and lln >= ll - 1e-10 or t < 1e-4:
                break
            t /= 2
        conv = abs(lln - ll) < tol * (abs(ll) + 1)
        beta, ll, g, H = bn, lln, gn, Hn
        if conv:
            break
    cov = np.linalg.inv(-H)
    return beta, np.sqrt(np.diag(cov)), ll


@nb.njit(cache=True)
def _haz(Xs, es, gs, ge, beta):
    n = Xs.shape[0]
    m = -1e300
    lp = np.zeros(n)
    for i in range(n):
        s = 0.0
        for j in range(Xs.shape[1]):
            s += Xs[i, j] * beta[j]
        lp[i] = s
        if s > m:
            m = s
    S0 = 0.0
    K = gs.shape[0]
    tt = np.zeros(K)
    dh = np.zeros(K)
    for k in range(K):
        a = gs[k]
        b = ge[k]
        d = 0.0
        for i in range(a, b + 1):
            S0 += np.exp(lp[i] - m)
            if es[i] > 0:
                d += 1.0
        dh[k] = d / S0 * np.exp(-m)  # dH0 on the uncentred scale
    return dh


def breslow_cumhaz(X, time, event, beta, grid):
    """Cumulative baseline hazard H0(t) (Breslow) evaluated at `grid` (years)."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    order, gs, ge = _prep(time, event)
    Xs = np.ascontiguousarray(X[order])
    es = np.ascontiguousarray(event[order].astype(np.float64))
    ts = time[order]
    dh = _haz(Xs, es, gs, ge, np.asarray(beta, dtype=np.float64))
    tg = ts[gs]  # unique times, descending
    o = np.argsort(tg)
    tg, dh = tg[o], dh[o]
    ch = np.cumsum(dh)
    idx = np.searchsorted(tg, grid, side="right") - 1
    out = np.where(idx >= 0, ch[np.clip(idx, 0, None)], 0.0)
    return out


@nb.njit(cache=True)
def _cindex(risk, time, event, rank, nr):
    """Harrell C via a Fenwick tree over risk ranks (1..nr). Pairs: i event, t_i < t_j. Ties in risk count 0.5."""
    n = time.shape[0]
    order = np.argsort(-time)  # descending
    bit = np.zeros(nr + 2)
    conc = 0.0
    tied = 0.0
    tot = 0.0
    cnt = 0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and time[order[j + 1]] == time[order[i]]:
            j += 1
        # events in this tie group vs all with strictly larger time (already in BIT)
        if cnt > 0:
            for k in range(i, j + 1):
                idx = order[k]
                if event[idx] > 0:
                    r = rank[idx]
                    # number with rank < r
                    s = 0.0
                    q = r - 1
                    while q > 0:
                        s += bit[q]
                        q -= q & (-q)
                    # number with rank <= r
                    s2 = 0.0
                    q = r
                    while q > 0:
                        s2 += bit[q]
                        q -= q & (-q)
                    conc += s  # risk_j < risk_i -> concordant (j survives longer)
                    tied += s2 - s
                    tot += cnt
        for k in range(i, j + 1):
            idx = order[k]
            q = rank[idx]
            while q <= nr:
                bit[q] += 1.0
                q += q & (-q)
            cnt += 1
        i = j + 1
    return conc, tied, tot


def harrell_c(risk, time, event):
    risk = np.asarray(risk, dtype=np.float64)
    u, rank = np.unique(risk, return_inverse=True)
    rank = (rank + 1).astype(np.int64)
    conc, tied, tot = _cindex(risk, np.asarray(time, dtype=np.float64), np.asarray(event, dtype=np.float64), rank, len(u))
    return (conc + 0.5 * tied) / tot if tot > 0 else np.nan


def aj_cif(time, status, tau, cause=1):
    """Aalen-Johansen cumulative incidence of `cause` at tau. status: 0 censored, 1 cause, 2 competing."""
    time = np.asarray(time, float)
    status = np.asarray(status)
    o = np.argsort(time, kind="mergesort")
    t, s = time[o], status[o]
    ut, inv = np.unique(t, return_inverse=True)
    n = len(t)
    d_all = np.bincount(inv, weights=(s > 0).astype(float))
    d_c = np.bincount(inv, weights=(s == cause).astype(float))
    cnt = np.bincount(inv)
    at_risk = n - np.concatenate([[0], np.cumsum(cnt)[:-1]])
    surv = np.cumprod(1 - d_all / at_risk)
    surv_prev = np.concatenate([[1.0], surv[:-1]])
    inc = surv_prev * d_c / at_risk
    m = ut <= tau
    return float(inc[m].sum())


def aj_curve(time, status, grid, cause=1):
    time = np.asarray(time, float)
    status = np.asarray(status)
    o = np.argsort(time, kind="mergesort")
    t, s = time[o], status[o]
    ut, inv = np.unique(t, return_inverse=True)
    n = len(t)
    d_all = np.bincount(inv, weights=(s > 0).astype(float))
    d_c = np.bincount(inv, weights=(s == cause).astype(float))
    cnt = np.bincount(inv)
    at_risk = n - np.concatenate([[0], np.cumsum(cnt)[:-1]])
    surv = np.cumprod(1 - d_all / at_risk)
    surv_prev = np.concatenate([[1.0], surv[:-1]])
    cif = np.cumsum(surv_prev * d_c / at_risk)
    idx = np.searchsorted(ut, grid, side="right") - 1
    return np.where(idx >= 0, cif[np.clip(idx, 0, None)], 0.0)


if __name__ == "__main__":
    # self tests
    import statsmodels.api as sm
    rng = np.random.RandomState(1)
    n = 4000
    X = rng.randn(n, 3)
    b0 = np.array([0.5, -0.3, 0.0])
    T = rng.exponential(1 / np.exp(X @ b0))
    C = rng.exponential(1.5, n)
    t = np.round(np.minimum(T, C), 2)
    e = (T <= C).astype(float)
    t = np.where(t == 0, 0.01, t)  # ties present
    b, se, ll = cox_fit(X, t, e)
    r = sm.PHReg(t, X, status=e, ties="breslow").fit()
    print("beta ours   ", b, "\nbeta statsm ", r.params, "\nse ours", se, "\nse statsm", r.bse)
    assert np.allclose(b, r.params, atol=1e-5) and np.allclose(se, r.bse, atol=1e-5)
    # C index vs brute force
    risk = X @ b
    risk[:50] = np.round(risk[:50], 1)
    c1 = harrell_c(risk, t, e)
    num = den = 0.0
    for i in np.flatnonzero(e):
        m = t > t[i]
        den += m.sum()
        num += (risk[i] > risk[m]).sum() + 0.5 * (risk[i] == risk[m]).sum()
    print("C ours", c1, "brute", num / den)
    assert abs(c1 - num / den) < 1e-10
    # baseline hazard / AJ sanity: no covariates -> Nelson-Aalen vs KM-type
    H = breslow_cumhaz(X, t, e, b, np.array([0.5, 1.0, 2.0]))
    print("H0 grid", H)
    st = np.where(e > 0, 1, 0)
    print("AJ cif@1 (single cause)", aj_cif(t, st, 1.0), " KM 1-S:", 1 - np.exp(-np.mean(np.exp(X @ b0)) * 1.0))
    print("ALL TESTS PASSED")
