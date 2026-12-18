"""A fixed prior and correlated errors (shared-model classes): exact check.

Part 1: two linked agents, no signals, fair bit, cap e = 3/10, kappa = 2, H_i(v) = v_j/2.
        Theorem 1 gives b = 6/13 and the frontier 12/19. At the fixed fair law the largest
        tilted total variation over Q(1) in [1/5, 4/5] and weight ratios t in [1/2, 2] is
        1/3 (at Q(1) = 4/5, t = 1/2), and the exact displacement is 1/2.
Part 2: the covariance family Q_Z(theta,s1,s2) = (1/8)[1 + 2 d theta (Z1 s1 + Z2 s2)],
        Z with joint law (1 + rho Z1 Z2)/4, and the fixed game
        g_i = (1-gamma)(1 + s_i theta)/2 + gamma x_j: the movements, the law of the maximum
        absolute displacement D (d with probability (1+rho)/2, d(1-gamma)/(1+gamma)
        otherwise), the quantile rule and the change of the population mean.

Run from the repository root: python3 -I -B code/shared_models/fixed_prior_correlated_errors.py
"""
from fractions import Fraction as F
from itertools import product
import sympy as sp

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


# ---------------- Part 1 ----------------
print("== Part 1 ==")
e, kappa = F(3, 10), 2
b = kappa * e / (1 - e + kappa * e)
check("b = 6/13", b == F(6, 13))
r = b / (1 - (1 - b) / 2)
check("frontier of Theorem 1: r = b + (1-b) r/2 gives 12/19", r == F(12, 19))


def tilted_tv(q1, t):
    p1 = t / (1 + t)
    qq = t * q1 / (t * q1 + (1 - q1))
    return abs(qq - p1)


T = sp.symbols('t', positive=True)
expr = sp.simplify(4 * T / (1 + 4 * T) - T / (1 + T))
check("tilted TV at Q(1) = 4/5 equals 3t/((1+t)(1+4t))", sp.simplify(expr - 3 * T / ((1 + T) * (1 + 4 * T))) == 0)
check("(1+t)(1+4t) - 9t = (2t-1)^2", sp.expand((1 + T) * (1 + 4 * T) - 9 * T - (2 * T - 1) ** 2) == 0)
qs = [F(1, 5) + F(k, 60) * F(3, 5) for k in range(61)]
ts = [F(1, 2) + F(k, 60) * F(3, 2) for k in range(61)]
best = max((tilted_tv(q, t), q, t) for q in qs for t in ts)
check("max tilted TV on a 61 x 61 grid of Q(1) in [1/5,4/5], t in [1/2,2] is 1/3",
      best[0] == F(1, 3))
print("   attained at Q(1), t =", [str(x) for x in best[1:]], "(also Q(1) = 1/5, t = 2 by symmetry)")
check("tilted TV(4/5, 1/2) = 1/3 and TV(1/5, 2) = 1/3", tilted_tv(F(4, 5), F(1, 2)) == F(1, 3) and tilted_tv(F(1, 5), F(2)) == F(1, 3))
# continuous maximisation: for fixed t the TV increases in |Q(1) - 1/2|, and at Q(1)=4/5 the max over t is 1/3
q = sp.symbols('q', positive=True)
dq = sp.simplify(sp.diff(T * q / (T * q + 1 - q), q))
check("for fixed t, d/dq of the tilted subjective mass is t/(tq+1-q)^2 > 0", sp.simplify(dq - T / (T * q + 1 - q) ** 2) == 0)
D = F(1, 3) / (1 - (1 - F(1, 3)) / 2)
check("exact displacement (1/3)/(1 - (2/3)/2) = 1/2", D == F(1, 2))
check("12/19 > 1/2 (fixing P lowers the free bound here)", F(12, 19) > F(1, 2))

# ---------------- Part 2 ----------------
print("== Part 2 ==")
SIG = (1, -1)
STATES = list(product(SIG, SIG, SIG))  # (theta, s1, s2)


def QZ(d, Z1, Z2):
    return {(th, s1, s2): F(1, 8) * (1 + 2 * d * th * (Z1 * s1 + Z2 * s2)) for th, s1, s2 in STATES}


P = {w: F(1, 8) for w in STATES}


def cond_row(J, i, s):
    pts = [w for w in STATES if w[i] == s]
    tot = sum(J[w] for w in pts)
    return {w: J[w] / tot for w in pts}


def solve(A, bb):
    n = len(bb)
    X = [list(A[i]) + [bb[i]] for i in range(n)]
    for c in range(n):
        piv = next(rw for rw in range(c, n) if X[rw][c] != 0)
        X[c], X[piv] = X[piv], X[c]
        for rw in range(n):
            if rw != c and X[rw][c] != 0:
                f = X[rw][c] / X[c][c]
                X[rw] = [a - f * y for a, y in zip(X[rw], X[c])]
    return [X[i][n] / X[i][i] for i in range(n)]


CELLS = [(1, 1), (1, -1), (2, 1), (2, -1)]


def fixed_game(J, gam):
    """x_k = E_J[(1-gam)(1 + s_i theta)/2 + gam x_{j, s_j} | s_i]."""
    A = [[F(0)] * 4 for _ in range(4)]
    bb = [F(0)] * 4
    for a, (i, s) in enumerate(CELLS):
        rw = cond_row(J, i, s)
        j = 2 if i == 1 else 1
        A[a][a] += 1
        for w, pr in rw.items():
            bb[a] += pr * (1 - gam) * (1 + w[i] * w[0]) / 2
            A[a][CELLS.index((j, w[j]))] -= pr * gam
    return solve(A, bb)


allgood = True
for d in [F(1, 5), F(1, 10), F(3, 13), F(1, 100)]:
    for Z1, Z2 in product(SIG, SIG):
        Q = QZ(d, Z1, Z2)
        allgood &= sum(Q.values()) == 1
        allgood &= all(sum(Q[(th, a, c)] for a in SIG for c in SIG) == F(1, 2) for th in SIG)
        allgood &= all(sum(Q[(th, a, c)] for th in SIG) == F(1, 4) for a in SIG for c in SIG)
        allgood &= min(Q.values()) == (1 - 4 * d) / 8
        for i in (1, 2):
            for s in SIG:
                rq, rp = cond_row(Q, i, s), cond_row(P, i, s)
                allgood &= sum(abs(rq[w] - rp[w]) for w in rq) / 2 == d
                post = sum(v for w, v in rq.items() if w[0] == 1)
                Zi = Z1 if i == 1 else Z2
                allgood &= post - F(1, 2) == (d * Zi if s == 1 else -d * Zi)
    allgood &= all(sum(QZ(d, Z1, Z2)[w] for Z1, Z2 in product(SIG, SIG)) / 4 == P[w] for w in STATES)
check("Q_Z: sums to 1, hidden prior 1/2, signal pairs 1/4, min atom (1-4d)/8, every full row TV = d,"
      " posterior errors +-d Z_i, E_Z Q_Z = P (for rho = 0; the mean over Z is linear in Z)", allgood)
rho = sp.symbols('rho')
pZ = {(Z1, Z2): (1 + rho * Z1 * Z2) / 4 for Z1, Z2 in product(SIG, SIG)}
EZ1 = sp.simplify(sum(p * Z1 for (Z1, Z2), p in pZ.items()))
EZ12 = sp.simplify(sum(p * Z1 * Z2 for (Z1, Z2), p in pZ.items()))
check("E Z_i = 0 for every rho (so E_Z Q_Z = P) and E Z1 Z2 = rho (covariance d^2 [[1,rho],[rho,1]])",
      EZ1 == 0 and sp.simplify(EZ12 - rho) == 0)

good2 = True
for d in [F(1, 5), F(1, 10)]:
    for gam in [F(1, 3), F(1, 2), F(9, 10)]:
        xP = fixed_game(P, gam)
        good2 &= xP == [F(1, 2)] * 4
        bq = d * (1 - gam) / (1 + gam)
        for Z1, Z2 in product(SIG, SIG):
            x = fixed_game(QZ(d, Z1, Z2), gam)
            dlt = [a - F(1, 2) for a in x]
            D1 = d * (Z1 + gam * Z2) / (1 + gam)
            D2 = d * (Z2 + gam * Z1) / (1 + gam)
            good2 &= dlt == [D1, D1, D2, D2]
            Dmax = max(abs(v) for v in dlt)
            good2 &= Dmax == (d if Z1 == Z2 else bq)
            good2 &= abs((D1 + D2) / 2) == (d if Z1 == Z2 else 0)
check("fixed game: objective profile 1/2; both types of agent i move by Delta_i = d(Z_i + gamma Z_j)/(1+gamma);"
      " D = d if Z1 = Z2 and D = d(1-gamma)/(1+gamma) otherwise; population-mean change d or 0", good2)
PD_d = sp.simplify(pZ[(1, 1)] + pZ[(-1, -1)])
check("P(D = d) = (1+rho)/2 and P(D = d(1-gamma)/(1+gamma)) = (1-rho)/2", sp.simplify(PD_d - (1 + rho) / 2) == 0)


def quantile(rh, alpha, d, bq):
    pb = (1 - rh) / 2  # P(D = d(1-gamma)/(1+gamma)), below d
    return bq if pb >= 1 - alpha else d


good3 = True
for rh in [F(-1), F(-1, 2), F(0), F(1, 3), F(1)]:
    for alpha in [F(1, 20), F(1, 4), F(1, 2), F(3, 4), F(19, 20)]:
        claim = F(1, 7) if (1 + rh) / 2 <= alpha else F(1, 2)
        good3 &= quantile(rh, alpha, F(1, 2), F(1, 7)) == claim
check("smallest 1-alpha upper bound is d(1-gamma)/(1+gamma) iff (1+rho)/2 <= alpha, else d", good3)

print("RESULT: PASS" if ok else "RESULT: FAIL")
