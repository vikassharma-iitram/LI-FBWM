"""
lifbwm.py  -  LI-FBWM (Linearized Interval-based Fuzzy Best-Worst Method), solved exactly.

    V. V. Sharma and M. Kumar, "An alpha-Cut Based Fuzzy Extension of the Linear Best-Worst Method
    with Unique Fuzzy Weights".

Main function
    solve_lifbwm(AB, AW, best, worst)  ->  dictionary with
        "weights"     : the fuzzy weights (l, m, u) of the criteria (canonical optimal weight set),
        "crisp"       : their GMIR values R(w) = (l + 4m + u) / 6, which sum to 1,
        "eta*"        : the optimal value of the model,
        "violation"   : largest violation of the constraints by the returned weights,
                        evaluated exactly for all alpha in [0, 1] (a quality check, should be < 1e-8).

How it works (see the paper)
    The model has one constraint |g(alpha)| <= eta for every alpha in [0, 1]. Each g is a convex
    quadratic function of alpha, so (reduction to finitely many constraints, proved in the paper)
        g(alpha) <=  eta for all alpha  <=>  g(0) <= eta and g(1) <= eta                 (linear),
        g(alpha) >= -eta for all alpha  <=>  ||(2y, A - C)||_2 <= A + C and B + y >= 0   (second-order cone),
    with A = g(0) + eta, C = g(1) + eta, B = g(0) + eta + c1/2. Hence the model is a second-order
    cone program (SOCP), whose constraints hold for all alpha in [0, 1].
    Stage I : min eta                               -> eta*
    Stage II: min sum of (l^2 + 4 m^2 + u^2) / 6    -> the canonical optimal weight set (unique)
              over all weights with eta <= eta* + 1e-12.
    Both SOCPs are solved by Clarabel; each solution is refined by SLSQP (SciPy) and checked exactly.

    Only the final (Stage II) weights are reported. The program does not test whether the optimal
    weight set of Stage I is unique: the canonical weights of Stage II are unique in every case.

Comparison values are TFNs (l, m, u) with 0 < l <= m <= u. Criteria are numbered from 0 inside the code.

MIT License. Copyright (c) 2026 Vikas V. Sharma and Mohit Kumar.
"""
import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize

# Linguistic scale of the paper: value -> TFN (l, m, u)
SCALE = {1: (1, 1, 1), 2: (1, 2, 3), 3: (2, 3, 4), 4: (3, 4, 5), 5: (4, 5, 6),
         6: (5, 6, 7), 7: (6, 7, 8), 8: (7, 8, 9), 9: (9, 9, 9)}

GMIR_WEIGHTS = (1 / 6, 4 / 6, 1 / 6)   # R(l, m, u) = (l + 4m + u) / 6
EPS0 = 1e-12                           # margin of Stage II: eta <= eta* + EPS0
POLISH_MAXITER = 200                   # iterations of the SLSQP refinement
HIGHS_OPT = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


def gmir(t):
    """Graded mean integration representation R(l, m, u) = (l + 4m + u) / 6."""
    return (t[0] + 4.0 * t[1] + t[2]) / 6.0


# ============================================================ model data (one row per function g)
def pairs(Ab, Aw, b, w, scale=SCALE):
    n = len(Ab); P = []
    for i in range(n):
        if i in (b, w):
            continue
        P.append((b, i, scale[Ab[i]])); P.append((i, w, scale[Aw[i]]))
    P.append((b, w, scale[Ab[w]]))
    return P


def exact_model(Ab, Aw, b, w, scale=SCALE):
    """
    Rows G0, Gh, G1 (one row per function g, length 3n) with g(alpha) = G_alpha . w for
    alpha = 0, 1/2, 1, and the coefficients of g(alpha) = c0 + c1 alpha + c2 alpha^2.
    For every pair (p, q) with comparison value (l, m, u) there are two functions:
      g_L(alpha) = w_p^L(alpha) - a^L(alpha) w_q^U(alpha),  g_U(alpha) = w_p^U(alpha) - a^U(alpha) w_q^L(alpha).
    """
    n = len(Ab); E = 3 * n
    rows = {0.0: [], 0.5: [], 1.0: []}
    for p, q, (cl, cm, cu) in pairs(Ab, Aw, b, w, scale):
        for al in rows:
            aL, aU = cl + al * (cm - cl), cu - al * (cu - cm)
            gL = np.zeros(E); gL[3 * p] += 1 - al; gL[3 * p + 1] += al            # w_p^L(alpha)
            gL[3 * q + 2] -= aL * (1 - al); gL[3 * q + 1] -= aL * al              # - aL * w_q^U(alpha)
            gU = np.zeros(E); gU[3 * p + 2] += 1 - al; gU[3 * p + 1] += al        # w_p^U(alpha)
            gU[3 * q] -= aU * (1 - al); gU[3 * q + 1] -= aU * al                  # - aU * w_q^L(alpha)
            rows[al] += [gL, gU]
    G0, Gh, G1 = (np.array(rows[a]) for a in (0.0, 0.5, 1.0))
    c2 = 2 * (G0 - 2 * Gh + G1); c1 = G1 - G0 - c2; c0 = G0
    Aeq = np.zeros(E)
    for q in range(n):
        Aeq[3 * q:3 * q + 3] = GMIR_WEIGHTS
    return {"G0": G0, "Gh": Gh, "G1": G1, "c0": c0, "c1": c1, "c2": c2, "Aeq": Aeq, "n": n, "E": E, "P": len(G0)}


def deviation(model, wv):
    """Exact max over alpha in [0, 1] of |g(alpha)| for every g (closed form), as an array."""
    c0, c1, c2 = model["c0"] @ wv, model["c1"] @ wv, model["c2"] @ wv
    hi = np.maximum(c0, c0 + c1 + c2)                          # g convex: maximum at an end point
    lo = np.minimum(c0, c0 + c1 + c2)
    a = np.where(c2 > 0, -c1 / np.where(c2 > 0, 2 * c2, 1), -1.0)
    inside = (a > 0) & (a < 1)
    lo = np.where(inside, np.minimum(lo, c0 + c1 * a + c2 * a * a), lo)
    return np.maximum(hi, -lo)


def violation(model, wv, eta):
    """Largest violation of the constraints of the LI-FBWM model by (w, eta); exact (no grid of alpha)."""
    n = model["n"]
    v = [np.max(deviation(model, wv)) - eta, abs(model["Aeq"] @ wv - 1), -np.min(wv)]
    for q in range(n):
        v += [wv[3 * q] - wv[3 * q + 1], wv[3 * q + 1] - wv[3 * q + 2]]
    return max(0.0, max(v))


def eta_of(model, wv):
    """Smallest eta for which the weights wv satisfy all deviation constraints (exact)."""
    return float(np.max(deviation(model, wv)))


def _conic(model, eta_cap=None):
    """A, b and cones of the constraints in x = (w, eta, y); returns (A, b, cones, N)."""
    import clarabel
    G0, Gh, G1, Aeq, n, E, P = (model[k] for k in ("G0", "Gh", "G1", "Aeq", "n", "E", "P"))
    N = E + 1 + P
    Z = lambda r: np.zeros((r, N))
    # zero cone: normalization
    Aze = Z(1); Aze[0, :E] = Aeq; bze = np.array([1.0])
    # non-negative cone (s = b - A x >= 0)
    nn = []
    r = Z(P); r[:, :E] = G0; r[:, E] = -1; nn.append(r)                      # eta - g(0) >= 0
    r = Z(P); r[:, :E] = G1; r[:, E] = -1; nn.append(r)                      # eta - g(1) >= 0
    Bw = 2 * Gh - 0.5 * (G0 + G1)
    r = Z(P); r[:, :E] = -Bw; r[:, E] = -1; r[:, E + 1:] = -np.eye(P); nn.append(r)   # B + y >= 0
    r = Z(2 * n)
    for q in range(n):
        r[2 * q, 3 * q] = 1; r[2 * q, 3 * q + 1] = -1                        # w^m - w^l >= 0
        r[2 * q + 1, 3 * q + 1] = 1; r[2 * q + 1, 3 * q + 2] = -1            # w^u - w^m >= 0
    nn.append(r)
    r = Z(E + 1); r[:, :E + 1] = -np.eye(E + 1); nn.append(r)               # w >= 0, eta >= 0
    Ann = np.vstack(nn); bnn = np.zeros(len(Ann))
    if eta_cap is not None:
        r = Z(1); r[0, E] = 1; Ann = np.vstack([Ann, r]); bnn = np.r_[bnn, eta_cap]
    # second-order cones: (A + C, 2y, A - C) with A = g(0) + eta, C = g(1) + eta
    soc = []
    for j in range(P):
        r = Z(3)
        r[0, :E] = -(G0[j] + G1[j]); r[0, E] = -2
        r[1, E + 1 + j] = -2
        r[2, :E] = -(G0[j] - G1[j])
        soc.append(r)
    A = np.vstack([Aze, Ann] + soc)
    b = np.r_[bze, bnn, np.zeros(3 * P)]
    cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(len(Ann))] + [clarabel.SecondOrderConeT(3)] * P
    return sparse.csc_matrix(A), b, cones, N


def _clarabel(Pm, q, A, b, cones):
    import clarabel
    s = clarabel.DefaultSettings()
    s.verbose = False
    s.tol_gap_abs = s.tol_gap_rel = 1e-10
    s.tol_feas = 1e-10
    s.max_iter = 500
    sol = clarabel.DefaultSolver(Pm, q, A, b, cones, s).solve()
    status = str(sol.status)
    return np.array(sol.x), status.endswith("Solved") and "Almost" not in status, status


def _polish(model, x, objective, eta_cap=None, objective_grad=None):
    """Refines x = (w, eta, y) by SLSQP on the smooth form of the constraints (y^2 <= A C, B + y >= 0).
    All constraint Jacobians are given analytically (much faster than finite differences)."""
    G0, Gh, G1, Aeq, n, E, P = (model[k] for k in ("G0", "Gh", "G1", "Aeq", "n", "E", "P"))
    Bw = 2 * Gh - 0.5 * (G0 + G1)
    M = E + 1 + P
    one = np.ones((P, 1)); Zy = np.zeros((P, P)); Iy = np.eye(P)
    O = np.zeros((2 * n, E))
    for q in range(n):
        O[2 * q, 3 * q] = -1; O[2 * q, 3 * q + 1] = 1
        O[2 * q + 1, 3 * q + 1] = -1; O[2 * q + 1, 3 * q + 2] = 1
    J1 = np.block([[-G0, one, Zy], [-G1, one, Zy]])                 # eta - g(0), eta - g(1)
    J2 = np.block([[G0, one, Zy], [G1, one, Zy]])                   # A, C >= 0
    J4 = np.block([[Bw, one, Iy]])                                  # B + y >= 0
    J5 = np.hstack([O, np.zeros((2 * n, 1 + P))])                    # ordering of the TFN components
    Jeq = np.hstack([np.atleast_2d(Aeq), np.zeros((np.atleast_2d(Aeq).shape[0], 1 + P))])
    def AC(z):
        return G0 @ z[:E] + z[E], G1 @ z[:E] + z[E]
    def f3(z):
        A, C = AC(z); return A * C - z[E + 1:] ** 2
    def j3(z):
        A, C = AC(z)
        return np.hstack([C[:, None] * G0 + A[:, None] * G1, (A + C)[:, None], -2 * np.diag(z[E + 1:])])
    cons = [{"type": "ineq", "fun": lambda z: J1 @ z, "jac": lambda z: J1},
            {"type": "ineq", "fun": lambda z: J2 @ z, "jac": lambda z: J2},
            {"type": "ineq", "fun": f3, "jac": j3},
            {"type": "ineq", "fun": lambda z: J4 @ z, "jac": lambda z: J4},
            {"type": "ineq", "fun": lambda z: J5 @ z, "jac": lambda z: J5},
            {"type": "eq", "fun": lambda z: Jeq @ z - 1, "jac": lambda z: Jeq}]
    if eta_cap is not None:
        jc = np.zeros((1, M)); jc[0, E] = -1
        cons.append({"type": "ineq", "fun": lambda z: np.r_[eta_cap - z[E]], "jac": lambda z: jc})
    r = minimize(objective, x, jac=objective_grad, constraints=cons, bounds=[(0, None)] * (E + 1) + [(None, None)] * P,
                 method="SLSQP", options={"ftol": 1e-16, "maxiter": POLISH_MAXITER})
    return np.asarray(r.x, float)


def _y_for(model, wv, eta):
    """A feasible y for given (w, eta): y = sqrt(max(A C, 0))."""
    A, C = model["G0"] @ wv + eta, model["G1"] @ wv + eta
    return np.sqrt(np.maximum(A * C, 0.0))


def exact_eta(model, polish=True, w_start=None):
    """Exact optimal value eta* of the LI-FBWM model and an optimal weight vector (3n).
    Candidates: the Clarabel solution, its SLSQP refinement and (if given) the refinement of w_start
    (e.g. the solution of the auxiliary nine-level LP, an initial guess only). The candidate with the smallest exact eta_of(w) is
    returned; eta_of(w) is the exact largest deviation of w, so the result is always attained."""
    A, b, cones, N = _conic(model)
    E = model["E"]
    q = np.zeros(N); q[E] = 1.0
    x, ok, status = _clarabel(sparse.csc_matrix((N, N)), q, A, b, cones)
    cands = [np.maximum(x[:E], 0.0)]
    if polish:
        ge = np.zeros(N); ge[E] = 1.0
        starts = [x]
        if w_start is not None:
            ws = np.maximum(np.asarray(w_start, float), 0.0); es = eta_of(model, ws)
            starts.append(np.r_[ws, es, _y_for(model, ws, es)])
        for st in starts:
            y = _polish(model, st, lambda z: z[E], objective_grad=lambda z: ge)
            cands.append(np.maximum(y[:E], 0.0))
        if w_start is not None:
            cands.append(np.maximum(np.asarray(w_start, float), 0.0))
    etas = [eta_of(model, c) for c in cands]
    k = int(np.argmin(etas))
    return etas[k], cands[k], status


def canonical_exact(model, eta, eps0=EPS0, polish=True, w_feasible=None):
    """Canonical optimal weight set: minimum GMIR-weighted norm over the exact optimal set."""
    E, n = model["E"], model["n"]
    cw = np.tile(GMIR_WEIGHTS, n)
    m = eps0
    while True:
        A, b, cones, N = _conic(model, eta_cap=eta + m)
        Pm = sparse.diags(np.r_[2 * cw, np.zeros(N - E)]).tocsc()
        x, ok, status = _clarabel(Pm, np.zeros(N), A, b, cones)
        if ok or m >= 1e-9:
            break
        m *= 10
    used = m
    if polish:                                          # always on the model with the original margin eps0
        obj = lambda z: float(cw @ z[:E] ** 2)
        y = _polish(model, x, obj, eta_cap=eta + eps0, objective_grad=lambda z: np.r_[2 * cw * z[:E], np.zeros(len(z) - E)])
        cands = [x, y]
        if w_feasible is not None:                      # a weight vector known to attain eta (fallback start)
            wf = np.maximum(np.asarray(w_feasible, float), 0.0)
            zf = np.r_[wf, eta, _y_for(model, wf, eta)]
            cands += [zf, _polish(model, zf, obj, eta_cap=eta + eps0, objective_grad=lambda z: np.r_[2 * cw * z[:E], np.zeros(len(z) - E)])]
        viol = [violation(model, np.maximum(c[:E], 0), eta + eps0) for c in cands]
        ok_c = [i for i, v in enumerate(viol) if v <= 1e-10]
        if ok_c:                                        # feasible candidates: the smallest objective value
            x = cands[min(ok_c, key=lambda i: obj(np.maximum(cands[i], 0)))]
        else:                                           # otherwise: the smallest violation
            x = cands[int(np.argmin(viol))]
    wv = np.maximum(x[:E], 0.0)
    W = wv.reshape(-1, 3)
    return W, {"status": status, "eps0 used by Clarabel": used,
               "violation (eta* + eps0)": violation(model, wv, eta + eps0)}


# ============================================================ auxiliary initial guess (LP, HiGHS)
# An auxiliary linear program imposes the constraints only at the nine levels alpha = 0, 1/8, ..., 1.
# It is NOT part of LI-FBWM: its solution is only an extra starting point for the refinement of Stage I.
# The model solved is always the SOCP (constraints for all alpha in [0, 1]), and every candidate is
# accepted only by its exact deviation over all alpha in [0, 1].
def alpha_levels(k):
    """The k equally spaced levels 0, 1/(k-1), ..., 1 used by the auxiliary LP."""
    return np.linspace(0.0, 1.0, k)


# ===================================================================== auxiliary LP (initial guess only)


def build_auxiliary_lp(Ab, Aw, b, w, k, scale=SCALE):
    """
    Constraints of the auxiliary LP (constraints imposed only at k levels of alpha) for the FPCS (Ab, Aw).

    Ab, Aw : Best-to-Others and Others-to-Worst vectors (keys of `scale`, e.g. 1..9)
    b, w   : 0-based indices of the best and the worst criterion
    k      : number of equally spaced levels of alpha
    Variables x = (w_1^l, w_1^m, w_1^u, ..., w_n^l, w_n^m, w_n^u, eta).
    Returns (A_ub, b_ub, A_eq, b_eq, N, E) with E the index of eta.
    """
    n = len(Ab)
    N, E = 3 * n + 1, 3 * n
    rows, rhs = [], []

    def lower(q, a):      # coefficients of w_q^l(alpha) = w^l + alpha (w^m - w^l)
        v = np.zeros(N); v[3 * q] += 1 - a; v[3 * q + 1] += a; return v

    def upper(q, a):      # coefficients of w_q^u(alpha) = w^u - alpha (w^u - w^m)
        v = np.zeros(N); v[3 * q + 2] += 1 - a; v[3 * q + 1] += a; return v

    def abs_le_eta(v):    # |v.x| <= eta  <=>  v.x - eta <= 0  and  -v.x - eta <= 0
        e = np.zeros(N); e[E] = -1.0
        rows.append(v + e); rhs.append(0.0)
        rows.append(-v + e); rhs.append(0.0)

    pairs = []
    for i in range(n):
        if i in (b, w):
            continue
        pairs.append((b, i, scale[Ab[i]]))        # w_b / w_i  ~ a_bi
        pairs.append((i, w, scale[Aw[i]]))        # w_i / w_w  ~ a_iw
    pairs.append((b, w, scale[Ab[w]]))            # w_b / w_w  ~ a_bw

    for a in alpha_levels(k):
        for p, q, (cl, cm, cu) in pairs:
            aL = cl + a * (cm - cl)               # lower end point of the alpha-cut
            aU = cu - a * (cu - cm)               # upper end point of the alpha-cut
            abs_le_eta(lower(p, a) - aL * upper(q, a))
            abs_le_eta(upper(p, a) - aU * lower(q, a))

    for q in range(n):                            # w^l <= w^m <= w^u
        v = np.zeros(N); v[3 * q] = 1; v[3 * q + 1] = -1; rows.append(v); rhs.append(0.0)
        v = np.zeros(N); v[3 * q + 1] = 1; v[3 * q + 2] = -1; rows.append(v); rhs.append(0.0)

    A_eq = np.zeros((1, N))                       # sum of GMIR values = 1
    for q in range(n):
        A_eq[0, 3 * q:3 * q + 3] = (1 / 6, 4 / 6, 1 / 6)
    return np.array(rows), np.array(rhs), A_eq, np.array([1.0]), N, E


def _lp(c, A, B, Aeq, beq, N):
    return linprog(c, A_ub=A, b_ub=B, A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * N,
                   method="highs", options=HIGHS_OPT)


def solve_auxiliary_lp(model):
    """Solve the auxiliary LP; return (its optimal value, optimal x of the LP solver)."""
    A, B, Aeq, beq, N, E = model
    c = np.zeros(N); c[E] = 1.0
    r = _lp(c, A, B, Aeq, beq, N)
    if r.status != 0:
        raise RuntimeError("LP failed: " + r.message)
    return float(r.fun), r.x


# ============================================================ complete method
def solve_lifbwm(AB, AW, best, worst):
    """
    LI-FBWM for one fuzzy pairwise comparison system.

    AB    : Best-to-Others vector, a list of n TFNs (l, m, u); AB[best] = (1, 1, 1)
    AW    : Others-to-Worst vector, a list of n TFNs (l, m, u); AW[worst] = (1, 1, 1)
    best  : index of the best criterion (0, 1, ..., n-1)
    worst : index of the worst criterion
    """
    AB = [tuple(float(x) for x in t) for t in AB]
    AW = [tuple(float(x) for x in t) for t in AW]
    scale = {t: t for t in AB + AW}          # every TFN is its own key
    model = exact_model(AB, AW, best, worst, scale)
    try:                                     # Stage I, extra starting point
        mP = build_auxiliary_lp(AB, AW, best, worst, 9, scale)
        _, xP = solve_auxiliary_lp(mP)
        w_lp = np.asarray(xP[:model["E"]], float)
    except Exception:
        w_lp = None
    eta, w_any, status1 = exact_eta(model, w_start=w_lp)             # Stage I
    W, info = canonical_exact(model, eta, w_feasible=w_any)          # Stage II
    return {"weights": W,
            "crisp": np.array([gmir(t) for t in W]),
            "eta*": float(eta),
            "violation": float(info["violation (eta* + eps0)"]),
            "solver status": (status1, info["status"])}
