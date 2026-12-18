"""Checks for Theorem 5 and Section 10.

1. Upper bound: random finite games (exact rationals) whose targets satisfy
   |g_i(x,w) - g_i(y,w)| <= H_i(d(x,y)) with H_i(d) = gamma_i max_{j != i} d_j,
   weights in [1/kappa_i, 1], objective and subjective laws at each date within
   total variation e_t.  Check d(x_t, y_t) <= r_t for all t, with
   r_0 = 0, r_{t+1} = b_t + (1 - b_t) H(r_t).
2. Attainment: the all-zero objective law with fresh subjective bits of
   probability e_t gives d(x_t, y_t) = r_t exactly at every date.
3. Copying example: D_t(e) = 1 - (1-e)^t; discounted sums
   beta e / (1 - beta + beta e) and beta e / (1 - beta gamma (1-e)).
"""
from fractions import Fraction as Fr
import random

import sympy as sp

random.seed(4)
ok = True


def rnd(den=12):
    return Fr(random.randint(0, den), den)


def law_within(P, e):
    """random law Q with TV(P,Q) <= e (move mass e' <= e between states)."""
    Q = list(P)
    S = len(P)
    budget = e * rnd(4)
    i = random.randrange(S)
    j = random.randrange(S)
    move = min(budget, Q[i])
    Q[i] -= move
    Q[j] += move
    return Q


def best_response(law, w, g):
    num = sum(law[s] * w[s] * g[s] for s in range(len(law)))
    den = sum(law[s] * w[s] for s in range(len(law)))
    return num / den


trials = 0
for trial in range(400):
    n = random.choice([2, 3])
    S = random.choice([2, 3])
    gam = [Fr(random.randint(0, 10), 10) for _ in range(n)]
    kap = [Fr(random.randint(1, 3)) for _ in range(n)]
    T = 8
    # targets g_i(x, s) = alpha + sum_j beta_j x_j (beta_ii = 0), date-dependent
    games = []
    for t in range(T):
        G = []
        for i in range(n):
            Gi = []
            for s in range(S):
                beta = [Fr(0)] * n
                rest = gam[i]
                for j in range(n):
                    if j != i:
                        bj = rest * rnd(4) * random.choice([-1, 1])
                        beta[j] = bj
                        rest -= abs(bj)
                lo = -sum(min(bj, 0) for bj in beta)
                hi = 1 - sum(max(bj, 0) for bj in beta)
                alpha = lo + (hi - lo) * rnd(6)
                w = 1 / kap[i] + (1 - 1 / kap[i]) * rnd(6)
                Gi.append((alpha, beta, w))
            G.append(Gi)
        games.append(G)
    e = [rnd(10) * Fr(1, 2) for _ in range(T)]
    x = [rnd() for _ in range(n)]
    y = list(x)
    r = [Fr(0)] * n
    for t in range(T):
        G = games[t]
        xn, yn = [], []
        for i in range(n):
            P = [Fr(random.randint(0, 5)) for _ in range(S)]
            if sum(P) == 0:
                P[0] = Fr(1)
            tot = sum(P)
            P = [p / tot for p in P]
            Q = law_within(P, e[t])
            gx = [G[i][s][0] + sum(G[i][s][1][j] * x[j] for j in range(n)) for s in range(S)]
            gy = [G[i][s][0] + sum(G[i][s][1][j] * y[j] for j in range(n)) for s in range(S)]
            ws = [G[i][s][2] for s in range(S)]
            if sum(Q[s] * ws[s] for s in range(S)) == 0:
                Q = P
            xn.append(best_response(Q, ws, gx))
            yn.append(best_response(P, ws, gy))
        x, y = xn, yn
        b = [kap[i] * e[t] / (1 - e[t] + kap[i] * e[t]) for i in range(n)]
        r = [b[i] + (1 - b[i]) * gam[i] * max(r[j] for j in range(n) if j != i) for i in range(n)]
        for i in range(n):
            trials += 1
            if abs(x[i] - y[i]) > r[i]:
                ok = False
                print("path bound fails", trial, t, i, abs(x[i] - y[i]), r[i])
print(f"[1] path bound d(x_t,y_t) <= r_t holds in {trials} exact agent-date comparisons")

# ---------- 2. attainment ---------------------------------------------------
for trial in range(100):
    n = 3
    gam = [Fr(random.randint(0, 10), 10) for _ in range(n)]
    kap = [Fr(random.randint(1, 4)) for _ in range(n)]
    H = lambda v: [gam[i] * max(v[j] for j in range(n) if j != i) for i in range(n)]
    T = 10
    e = [rnd(10) * Fr(1, 2) for _ in range(T)]
    x = [Fr(0)] * n  # subjective path
    y = [Fr(0)] * n  # objective path (all-zero law)
    r = [Fr(0)] * n
    for t in range(T):
        Hx = H(x)
        # bit zero: target H_i(x), weight 1/kappa; bit one: target 1, weight 1
        x = [best_response([1 - e[t], e[t]], [1 / kap[i], Fr(1)], [Hx[i], Fr(1)]) for i in range(n)]
        Hy = H(y)
        y = [best_response([Fr(1), Fr(0)], [1 / kap[i], Fr(1)], [Hy[i], Fr(1)]) for i in range(n)]
        b = [kap[i] * e[t] / (1 - e[t] + kap[i] * e[t]) for i in range(n)]
        Hr = H(r)
        r = [b[i] + (1 - b[i]) * Hr[i] for i in range(n)]
        if [x[i] - y[i] for i in range(n)] != r:
            ok = False
            print("attainment fails", trial, t)
print("[2] construction attains r_t exactly at every date (100 random instances, 10 dates)")

# ---------- 3. copying example and discounted sums ----------------------------
e_, b_, g_, t_ = sp.symbols('e beta gamma t', positive=True)
for ee in [Fr(1, 3), Fr(1, 10)]:
    r = Fr(0)
    for t in range(1, 15):
        r = ee + (1 - ee) * r
        if r != 1 - (1 - ee) ** t:
            ok = False
geo = lambda x: 1 / (1 - x)  # sum_{t>=0} x^t for |x| < 1 (all ratios below are in [0,1))
s1 = (1 - b_) * (geo(b_) - geo(b_ * (1 - e_)))
d1 = sp.simplify(s1 - b_ * e_ / (1 - b_ + b_ * e_))
rstar = e_ / (1 - g_ * (1 - e_))
s2 = (1 - b_) * rstar * (geo(b_) - geo(b_ * g_ * (1 - e_)))
d2 = sp.simplify(s2 - b_ * e_ / (1 - b_ * g_ * (1 - e_)))
# the gamma path r_t = r*(1 - (gamma(1-e))^t): check against the recursion exactly
for ee, gg in [(Fr(1, 5), Fr(1, 2)), (Fr(1, 10), Fr(9, 10))]:
    r = Fr(0)
    rs = ee / (1 - gg * (1 - ee))
    for t in range(1, 15):
        r = ee + (1 - ee) * gg * r
        if r != rs * (1 - (gg * (1 - ee)) ** t):
            ok = False
print(f"[3] D_t = 1-(1-e)^t exact; discounted sums: differences simplify to {d1} and {d2}")
if d1 != 0 or d2 != 0:
    ok = False
# numeric cross-check of the discounted sums
for ee, bb, gg in [(0.01, 0.9, 0.99), (0.2, 0.5, 0.3)]:
    num = sum((1 - bb) * bb ** t * (ee / (1 - gg * (1 - ee))) * (1 - (gg * (1 - ee)) ** t) for t in range(4000))
    if abs(num - bb * ee / (1 - bb * gg * (1 - ee))) > 1e-12:
        ok = False

print("RESULT: PASS" if ok else "RESULT: FAIL")
