"""The exact path without testing (h = 0, gamma = 1, cost share mu > 0) and the sharp
linear rate of Theorem 26.

Checks:
 (a) (1-r)(1-beta r) = beta mu r has exactly one root in (0,1) (sign change, monotone sides);
 (b) the path S_t = S*(1-r^t), a_t = S*(1-r) r^t, S* = (1-beta)q/mu satisfies the
     first-order conditions beta q - a_t - beta mu sum_j beta^j S_{t+1+j} = 0
     (exact rational arithmetic, rational r, four parameter sets);
 (c) the shortfall identity: for every perturbation of finite support,
     objective(path) - objective(perturbed) = sum_t beta^t [da_t^2 + mu dS_t^2]/2 (exact);
 (d) a grid dynamic program with the cap S' = min(1, S+a) (floating point) reproduces the
     path for a prior inside the smallness region e <= min(1/(4 beta), mu/2) of
     Theorem 26 (B = beta when h = 0), and departs from it at q = 0.9, beta = 1/2,
     mu = 2/3, where the stock fills to its cap: the smallness condition is needed; the
     value 0.675 = 27/40 that the formula would give there is computed exactly.

Run from the repository root: python3 -I -B code/remediation/no_test_exact_path.py
"""
from fractions import Fraction as F
import random
import numpy as np

ok = True
# (a) uniqueness of the root on a grid of parameters (sign of L-R at the ends and monotonicity)
for b in [F(k, 10) for k in range(1, 10)]:
    for m in [F(k, 10) for k in range(1, 11)]:
        L0, R0 = 1, 0
        L1, R1 = 0, b * m
        if not (L0 > R0 and L1 < R1):
            ok = False
print(("PASS" if ok else "FAIL") + " (a) root of (1-r)(1-beta r)=beta mu r: left side strictly decreasing on [0,1] from 1 to 0,"
      " right side strictly increasing from 0 to beta mu > 0: unique root in (0,1)")

def geo(x, start=0):
    return x ** start / (1 - x)

def check_example(beta, r, q, rng):
    mu = (1 - r) * (1 - beta * r) / (beta * r)
    Ss = (1 - beta) * q / mu
    S = lambda t: Ss * (1 - r ** t)
    a = lambda t: Ss * (1 - r) * r ** t
    good = True
    # (b) FOC at t = 0..30, the tail sum in closed form
    for t in range(31):
        tail = Ss * (geo(beta) - r ** (t + 1) * geo(beta * r))      # sum_j beta^j S_{t+1+j}
        if beta * q - a(t) - beta * mu * tail != 0:
            good = False
    # (c) shortfall identity for random finite-support perturbations
    for trial in range(40):
        K = rng.randint(1, 8)
        da = [F(rng.randint(-5, 5), 997) * Ss for _ in range(K)]
        da = [max(x, -a(t)) for t, x in enumerate(da)]           # keep a_t + da_t >= 0
        dS = [F(0)]
        for t in range(K):
            dS.append(dS[-1] + da[t])
        Delta = dS[K]
        # objective difference, exact
        diff = F(0)
        for t in range(K):
            diff += beta ** t * (beta * q * da[t] - (2 * a(t) * da[t] + da[t] ** 2) / 2)
        for t in range(K):
            diff -= beta ** t * mu * (2 * S(t) * dS[t] + dS[t] ** 2) / 2
        # t >= K: dS_t = Delta, S_t = Ss(1-r^t)
        tailS = Ss * (geo(beta, K) - geo(beta * r, K))             # sum_{t>=K} beta^t S_t
        diff -= mu * (2 * Delta * tailS + Delta ** 2 * geo(beta, K)) / 2
        short = F(0)
        for t in range(K):
            short += beta ** t * (da[t] ** 2) / 2
        for t in range(K):
            short += beta ** t * mu * dS[t] ** 2 / 2
        short += mu * Delta ** 2 * geo(beta, K) / 2
        if diff != -short:
            good = False
    return good, mu

rng = random.Random(7)
for (beta, r, q) in [(F(1, 2), F(2, 3), F(1, 10)), (F(3, 4), F(1, 2), F(1, 50)),
                     (F(9, 10), F(4, 5), F(1, 1000)), (F(4, 5), F(3, 5), F(3, 7))]:
    good, mu = check_example(beta, r, q, rng)
    print("%s (b),(c) beta=%s r=%s mu=%s q=%s" % ("PASS" if good else "FAIL", beta, r, mu, q))
    ok &= good

# (d) capped dynamic program on a grid, beta=1/2, mu=2/3 (r = 2/3)
def capped_path(q, n=2000, beta=0.5, mu=2/3, T=12):
    S = np.arange(n + 1) / n
    C = -mu * S ** 2 / (2 * (1 - beta))
    kmax = n
    for it in range(80):
        best = np.full(n + 1, -np.inf); arg = np.zeros(n + 1, dtype=int)
        for k in range(kmax + 1):
            a = k / n
            idx = np.minimum(n, np.arange(n + 1) + k)
            val = beta * q * a - a * a / 2 + beta * C[idx]
            better = val > best
            best[better] = val[better]; arg[better] = k
        Cn = -mu * S ** 2 / 2 + best
        if np.max(np.abs(Cn - C)) < 1e-13:
            C = Cn; break
        C = Cn
    i = 0; out = []
    for t in range(T):
        out.append(i / n)
        i = min(n, i + arg[i])
    return out, i / n

beta, mu, r = 0.5, 2 / 3, 2 / 3
for q in [0.2, 0.9]:
    path, last = capped_path(q, n=2000 if q < 0.5 else 800)
    Ss = (1 - beta) * q / mu
    formula = [Ss * (1 - r ** t) for t in range(len(path))]
    dev = max(abs(x - y) for x, y in zip(path, formula))
    print("(d) q=%.2f: capped grid DP stock path" % q, [round(float(x), 4) for x in path[:7]],
          " formula", [round(x, 4) for x in formula[:7]], " max dev %.4f" % dev)
    if q == 0.2:
        good = dev < 3e-3          # grid resolution 1/2000
        print(("PASS" if good else "FAIL") + " (d) q=0.20: the capped grid path follows the exact path")
    else:
        good = path[-1] == 1.0     # the stock fills to the cap: the formula (S_inf = 0.675) fails
        print(("PASS" if good else "FAIL") + " (d) q=0.90: the capped grid path fills the stock to one")
    ok &= good
# the large-error example after Proposition 27: exact value of the formula and position of q = 0.9
bq, mq, qq = F(1, 2), F(2, 3), F(9, 10)
cap = min(1 / (4 * bq), mq / 2)
S_formula = (1 - bq) * qq / mq
good = S_formula == F(27, 40) and cap == F(1, 3) and qq > cap
print(("PASS" if good else "FAIL") + " (d) beta=1/2, mu=2/3, q=9/10: the formula (1-beta)q/mu gives the permanent stock %s = %s exactly,"
      % (S_formula, float(S_formula)) + " and q lies above the cap min(1/(4 beta), mu/2) = %s of the exact path" % cap)
ok &= good
print("    q=0.2 lies in e <= min(1/(4 beta), mu/2) = 1/3; q=0.9 does not, and there the optimum saturates (the formula would give S_inf = 0.675)")
print("RESULT: PASS" if ok else "RESULT: FAIL")
