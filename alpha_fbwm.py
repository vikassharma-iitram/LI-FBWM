"""
alpha_fbwm.py  -  alpha-FBWM based on SOCP (without a partition).

    The alpha-FBWM model is that of Ratandhara and Kumar (2024), who solved it on a finite partition
    of [0, 1]. Here it is solved for every alpha in [0, 1] by second-order cone programs (SOCP).

    V. V. Sharma and M. Kumar, "An alpha-Cut Based Fuzzy Extension of the Linear Best-Worst Method
    with Unique Fuzzy Weights" (section on alpha-FBWM based on SOCP).

Main function
    solve_alpha_fbwm(AB, AW, best, worst)  ->  dictionary with
        "epsilon*"        : the optimal value of alpha-FBWM over all alpha in [0, 1],
        "interval"        : interval-weights [GLB, LUB] of the GMIR value of every weight over the
                            optimal set (the optimal fuzzy weights of alpha-FBWM are not unique),
        "crisp"           : the averages (GLB + LUB) / 2, the final weights of alpha-FBWM,
        "condition holds" : True if epsilon* < a_bw^m (the condition of the paper under which the optimal value is attained).

How it works (see the paper)
    For a FIXED epsilon, every ratio constraint |p(alpha)/q(alpha) - a(alpha)| <= epsilon for all alpha in
    [0, 1] is equivalent to two linear constraints and one second-order cone constraint. Hence, whether
    some weights satisfy all constraints is a second-order cone feasibility problem. epsilon* is found by
    bisection on epsilon, and GLB and LUB are obtained from 2n second-order cone programs.

Comparison values are TFNs (l, m, u) with 0 < l <= m <= u. Criteria are numbered from 0 inside the code.

MIT License. Copyright (c) 2026 Vikas V. Sharma and Mohit Kumar.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize

SCALE = {1: (1, 1, 1), 2: (1, 2, 3), 3: (2, 3, 4), 4: (3, 4, 5), 5: (4, 5, 6),
         6: (5, 6, 7), 7: (6, 7, 8), 8: (7, 8, 9), 9: (9, 9, 9)}
GMIR = (1 / 6, 4 / 6, 1 / 6)


def ratio_rows(Ab, Aw, b, w, scale=SCALE):
    """p, q rows (length 3n) and comparison values a at alpha = 0, 1/2, 1 for every ratio constraint."""
    n = len(Ab); N = 3 * n
    pr = []
    for i in range(n):
        if i not in (b, w):
            pr += [(b, i, scale[Ab[i]]), (i, w, scale[Aw[i]])]
    pr.append((b, w, scale[Ab[w]]))
    P, Q, A = {}, {}, {}
    for al in (0.0, 0.5, 1.0):
        Pl, Ql, Al = [], [], []
        for p, q, (cl, cm, cu) in pr:
            Lp = np.zeros(N); Lp[3 * p] = 1 - al; Lp[3 * p + 1] = al
            Up = np.zeros(N); Up[3 * p + 2] = 1 - al; Up[3 * p + 1] = al
            Lq = np.zeros(N); Lq[3 * q] = 1 - al; Lq[3 * q + 1] = al
            Uq = np.zeros(N); Uq[3 * q + 2] = 1 - al; Uq[3 * q + 1] = al
            Pl += [Lp, Up]; Ql += [Uq, Lq]; Al += [cl + al * (cm - cl), cu - al * (cu - cm)]
        P[al], Q[al], A[al] = np.array(Pl), np.array(Ql), np.array(Al)
    return P, Q, A, n, N


def _h(P, Q, A, al, eps_sign, eps):
    """Rows of h(alpha) = p - (a + eps_sign * eps) q, for every ratio constraint."""
    return P[al] - (A[al] + eps_sign * eps)[:, None] * Q[al]


def violation(data, wv, eps):
    """Exact largest violation of all ratio constraints (over all alpha) and of the other constraints."""
    P, Q, A, n, N = data
    v = [np.max(_h(P, Q, A, 0.0, 1, eps) @ wv), np.max(_h(P, Q, A, 1.0, 1, eps) @ wv)]
    a0, ah, a1 = (_h(P, Q, A, al, -1, eps) @ wv for al in (0.0, 0.5, 1.0))
    c2 = 2 * (a0 - 2 * ah + a1); c1 = a1 - a0 - c2
    lo = np.minimum(a0, a1)
    t = np.where(c2 > 0, -c1 / np.where(c2 > 0, 2 * c2, 1), -1.0)
    inside = (t > 0) & (t < 1)
    lo = np.where(inside, np.minimum(lo, a0 + c1 * t + c2 * t * t), lo)
    v.append(-np.min(lo))
    g = np.tile(GMIR, n)
    v += [abs(g @ wv - 1), -np.min(wv)]
    for k in range(n):
        v += [wv[3 * k] - wv[3 * k + 1], wv[3 * k + 1] - wv[3 * k + 2]]
    return max(0.0, max(v))


def _conic(data, eps, tau=False):
    import clarabel
    P, Q, A, n, N = data
    R = len(A[0.0]); M = N + R + (1 if tau else 0)
    Z = lambda r: np.zeros((r, M))
    g = np.tile(GMIR, n)
    Aze = Z(1); Aze[0, :N] = g
    nn = []
    for al in (0.0, 1.0):
        r = Z(R); r[:, :N] = _h(P, Q, A, al, 1, eps); nn.append(r)           # -h1(alpha) >= 0
    h0, hh, h1 = (_h(P, Q, A, al, -1, eps) for al in (0.0, 0.5, 1.0))
    Bw = 2 * hh - 0.5 * (h0 + h1)
    r = Z(R); r[:, :N] = -Bw; r[:, N:N + R] = -np.eye(R); nn.append(r)            # B + y >= 0
    r = Z(2 * n)
    for k in range(n):
        r[2 * k, 3 * k] = 1; r[2 * k, 3 * k + 1] = -1
        r[2 * k + 1, 3 * k + 1] = 1; r[2 * k + 1, 3 * k + 2] = -1
    nn.append(r)
    r = Z(N); r[:, :N] = -np.eye(N); nn.append(r)                          # w >= 0
    if tau:                                                                  # w_r^l - tau >= 0
        r = Z(n)
        for k in range(n):
            r[k, 3 * k] = -1; r[k, -1] = 1
        nn.append(r)
    Ann = np.vstack(nn)
    soc = []
    for j in range(R):
        r = Z(3)
        r[0, :N] = -(h0[j] + h1[j]); r[1, N + j] = -2; r[2, :N] = -(h0[j] - h1[j])
        soc.append(r)
    Am = sparse.csc_matrix(np.vstack([Aze, Ann] + soc))
    bm = np.r_[1.0, np.zeros(len(Ann)), np.zeros(3 * R)]
    cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(len(Ann))] + [clarabel.SecondOrderConeT(3)] * R
    return Am, bm, cones, M


def _solve(Pm, q, Am, bm, cones):
    import clarabel
    s = clarabel.DefaultSettings(); s.verbose = False
    s.tol_gap_abs = s.tol_gap_rel = 1e-10; s.tol_feas = 1e-10; s.max_iter = 500
    sol = clarabel.DefaultSolver(Pm, q, Am, bm, cones, s).solve()
    return np.array(sol.x), str(sol.status)


def _solve_checked(data, eps, Am, bm, cones, M, c):
    """Solve min c^T x over F(eps); return x only if Clarabel reports (Almost)Solved AND the weights satisfy
    all constraints exactly (violation <= 1e-8, checked for all alpha); otherwise None."""
    x, st = _solve(sparse.csc_matrix((M, M)), c, Am, bm, cones)
    if not st.endswith("Solved"):
        return None
    if violation(data, np.maximum(x[:data[4]], 0.0), eps) > 1e-8:
        return None
    return x


def eps_of(data, wv, grid=4097):
    """Exact largest ratio deviation max_alpha |P(alpha)/Q(alpha) - a(alpha)| of the weights wv (all ratios).
    P, Q, a are affine in alpha; the maximum is found on a fine grid and refined by golden-section search."""
    from scipy.optimize import minimize_scalar
    P, Q, A, n, N = data
    p0, p1 = P[0.0] @ wv, P[1.0] @ wv
    q0, q1 = Q[0.0] @ wv, Q[1.0] @ wv
    a0, a1 = A[0.0], A[1.0]
    f = lambda al, j: abs((p0[j] + al * (p1[j] - p0[j])) / (q0[j] + al * (q1[j] - q0[j])) - (a0[j] + al * (a1[j] - a0[j])))
    al = np.linspace(0.0, 1.0, grid)[:, None]
    vals = np.abs((p0 + al * (p1 - p0)) / (q0 + al * (q1 - q0)) - (a0 + al * (a1 - a0)))
    best = float(vals.max())
    h = 1.0 / (grid - 1)
    for j in range(len(p0)):
        k = int(np.argmax(vals[:, j]))
        lo, hi = max(0.0, (k - 1) * h), min(1.0, (k + 1) * h)
        r = minimize_scalar(lambda t: -f(t, j), bounds=(lo, hi), method="bounded", options={"xatol": 1e-14})
        best = max(best, -float(r.fun), f(lo, j), f(hi, j))
    return best


def feasible(data, eps):
    """(True, weights) if F(eps) is non-empty according to Clarabel (checked exactly), else (False, None)."""
    Am, bm, cones, M = _conic(data, eps)
    x, st = _solve(sparse.csc_matrix((M, M)), np.zeros(M), Am, bm, cones)
    if "Infeasible" in st:
        return False, None
    wv = np.maximum(x[:data[4]], 0)
    return (violation(data, wv, eps) < 1e-8), wv


def eps_star_exact(data, hi=10.0, tol=1e-10):
    """eps* of the exact alpha-FBWM: bisection on SOCP feasibility; the returned value is
    eps_of(w) for the weights w found at the upper end, i.e. a value attained by actual weights
    (an upper bound of eps*, accurate to about the solver tolerance)."""
    lo, w_hi = 0.0, None
    ok, wv = feasible(data, lo)
    if ok:
        return eps_of(data, wv), wv
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        ok, wv = feasible(data, mid)
        if ok:
            hi, w_hi = mid, wv
        else:
            lo = mid
    if w_hi is None:
        w_hi = feasible(data, hi)[1]
    e = eps_of(data, w_hi)
    # refinement: SLSQP on the smooth form (min eps) from w_hi; keep the better of the two (both exact values)
    try:
        e2, w2 = _polish_eps(data, w_hi, e)
        if np.all(w2[0::3] > 0) and e2 < e:
            e, w_hi = e2, w2
    except Exception:
        pass
    return e, w_hi


def _polish_eps(data, w_start, eps_start, maxiter=200):
    """min eps over the exact constraints (smooth form) by SLSQP from (w_start, eps_start); returns (eps_of(w), w)."""
    P, Q, A, n, N = data
    R = len(A[0.0]); g = np.tile(GMIR, n)
    def hs(z, al, sgn):
        return P[al] @ z[:N] - (A[al] + sgn * z[N]) * (Q[al] @ z[:N])
    def bern(z):
        a0, ah, a1 = hs(z, 0.0, -1), hs(z, 0.5, -1), hs(z, 1.0, -1)
        return a0, 2 * ah - 0.5 * (a0 + a1), a1
    cons = [{"type": "ineq", "fun": lambda z: np.r_[-hs(z, 0.0, 1), -hs(z, 1.0, 1)]},
            {"type": "ineq", "fun": lambda z: np.r_[bern(z)[0], bern(z)[2]]},
            {"type": "ineq", "fun": lambda z: bern(z)[0] * bern(z)[2] - z[N + 1:] ** 2},
            {"type": "ineq", "fun": lambda z: bern(z)[1] + z[N + 1:]},
            {"type": "ineq", "fun": lambda z: np.r_[[z[3 * k + 1] - z[3 * k] for k in range(n)], [z[3 * k + 2] - z[3 * k + 1] for k in range(n)]]},
            {"type": "eq", "fun": lambda z: g @ z[:N] - 1}]
    z0 = np.r_[w_start, eps_start, np.zeros(R)]
    b0 = bern(z0); z0[N + 1:] = np.sqrt(np.maximum(b0[0] * b0[2], 0.0))
    r = minimize(lambda z: z[N], z0, jac=lambda z: np.r_[np.zeros(N), 1.0, np.zeros(R)], constraints=cons,
                 bounds=[(0, None)] * N + [(0, None)] + [(None, None)] * R, method="SLSQP",
                 options={"ftol": 1e-16, "maxiter": maxiter})
    w = np.maximum(r.x[:N], 0.0)
    return eps_of(data, w), w


def alpha_fbwm_exact(Ab, Aw, b, w, scale=SCALE, margin=1e-9, return_w=False, hi=10.0):
    """Exact alpha-FBWM: (eps*, GLB, LUB, midpoints) without a partition of [0, 1].
    With return_w=True also the weights w_hi attaining eps* (all lower components > 0 certify,
    by the result of the paper, that the optimal value is attained by positive weights)."""
    data = ratio_rows(Ab, Aw, b, w, scale)
    e, w_hi = eps_star_exact(data, hi=hi)
    P, Q, A, n, N = data
    glb, lub = np.full(n, np.nan), np.full(n, np.nan)
    # if a solve fails (thin optimal set), it is repeated with a larger margin (1e-8, 1e-7, 1e-6)
    for mg in (margin, 1e-8, 1e-7, 1e-6):
        if np.all(np.isfinite(glb)) and np.all(np.isfinite(lub)):
            break
        Am, bm, cones, M = _conic(data, e + mg)
        for p in range(n):
            c = np.zeros(M); c[3 * p:3 * p + 3] = GMIR
            if not np.isfinite(glb[p]):
                x1 = _solve_checked(data, e + mg, Am, bm, cones, M, c)
                if x1 is not None: glb[p] = c @ x1
            if not np.isfinite(lub[p]):
                x2 = _solve_checked(data, e + mg, Am, bm, cones, M, -c)
                if x2 is not None: lub[p] = c @ x2
    if return_w:
        return e, glb, lub, 0.5 * (glb + lub), w_hi
    return e, glb, lub, 0.5 * (glb + lub)


# ============================================================ complete method
def solve_alpha_fbwm(AB, AW, best, worst):
    """
    alpha-FBWM based on SOCP (without a partition) for one fuzzy pairwise comparison system.

    AB    : Best-to-Others vector, a list of n TFNs (l, m, u); AB[best] = (1, 1, 1)
    AW    : Others-to-Worst vector, a list of n TFNs (l, m, u); AW[worst] = (1, 1, 1)
    best  : index of the best criterion (0, 1, ..., n-1)
    worst : index of the worst criterion
    """
    AB = [tuple(float(x) for x in t) for t in AB]
    AW = [tuple(float(x) for x in t) for t in AW]
    scale = {t: t for t in AB + AW}
    hi = 10.0                                # upper end of the bisection; enlarged if needed
    data = ratio_rows(AB, AW, best, worst, scale)
    while not feasible(data, hi)[0] and hi < 1e4:
        hi *= 2.0
    eps, glb, lub, mid = alpha_fbwm_exact(AB, AW, best, worst, scale, hi=hi)
    a_bw_m = AB[worst][1]
    return {"epsilon*": float(eps),
            "interval": np.c_[glb, lub],
            "crisp": np.asarray(mid, float),
            "condition holds": bool(eps < a_bw_m)}
