"""Private regret for a fixed pair of priors: equation (14) and its two sharp constants,
in exact rational arithmetic.

One decision maker, a fixed policy menu, conditional payoffs in [0,1] that are the same
under both priors. On random and adversarial finite priors (3000 pairs):
 (a) equation (14): max{P.f : -1 <= f <= 1, Q.f <= 0} = min_{lam >= 0} sum_i |P_i - lam Q_i|
     (primal by the greedy likelihood-ratio rule, dual by scanning the breakpoints);
 (b) attainment: the two-commitment menu (1+f)/2, (1-f)/2 with the subjective tie broken
     towards the second commitment gives regret exactly the value of (14);
 (c) the value is at most min(1, 2 TV(P,Q)), with equality for the binary example
     P = (1/2 + e, 1/2 - e), Q = (1/2, 1/2) (and P = (1,0) for e >= 1/2);
 (d) point mass P and Q(true state) = 1 - e: the value is min(1, e/(1-e)).

Run from the repository root: python3 -I -B code/welfare/private_regret_bound.py
"""
from fractions import Fraction as F
import random


class CheckFailed(Exception):
    """Raised when a check fails."""


def require(cond, msg="check"):
    if not cond:
        raise CheckFailed(str(msg))

def primal(P, Q):
    # maximize P.f, -1<=f<=1, Q.f<=0.  g=(f+1)/2 in [0,1], Q.g <= 1/2, maximize P.(2g-1).
    n = len(P)
    g = [F(0)] * n
    budget = F(1, 2)
    # states with Q_i = 0 are free
    for i in range(n):
        if Q[i] == 0:
            g[i] = F(1)
    order = sorted([i for i in range(n) if Q[i] > 0], key=lambda i: -(P[i] / Q[i]))
    for i in order:
        if budget <= 0:
            break
        take = min(F(1), budget / Q[i])
        g[i] = take
        budget -= take * Q[i]
    f = [2 * x - 1 for x in g]
    require(sum(Q[i] * f[i] for i in range(n)) <= 0, 'check')
    return sum(P[i] * f[i] for i in range(n)), f

def dual(P, Q):
    cands = [F(0)] + [P[i] / Q[i] for i in range(len(P)) if Q[i] > 0]
    return min(sum(abs(P[i] - lam * Q[i]) for i in range(len(P))) for lam in cands)

def regret_of_menu(P, Q, f):
    # two commitments: first pays (1+f_i)/2, second pays (1-f_i)/2 in state i
    u1 = [(1 + x) / 2 for x in f]
    u2 = [(1 - x) / 2 for x in f]
    vQ1 = sum(Q[i] * u1[i] for i in range(len(P)))
    vQ2 = sum(Q[i] * u2[i] for i in range(len(P)))
    chosenQ = u2 if vQ2 >= vQ1 else u1          # subjective tie -> second
    vP = lambda u: sum(P[i] * u[i] for i in range(len(P)))
    best = max(vP(u1), vP(u2))
    return best - vP(chosenQ)

def rand_prior(n, rng, zeros=False):
    w = [F(rng.randint(0 if zeros else 1, 20)) for _ in range(n)]
    if sum(w) == 0:
        w[0] = F(1)
    s = sum(w)
    return [x / s for x in w]

ok = True
rng = random.Random(20261218)
count = 0
for trial in range(3000):
    n = rng.randint(1, 7)
    P = rand_prior(n, rng, zeros=(trial % 3 == 0))
    Q = rand_prior(n, rng, zeros=(trial % 5 == 0))
    vp, f = primal(P, Q)
    vd = dual(P, Q)
    tv = sum(abs(P[i] - Q[i]) for i in range(n)) / 2
    reg = regret_of_menu(P, Q, f)
    if vp != vd or reg != vp or vp > min(1, 2 * tv) or vp < 0:
        ok = False
        print("FAIL", P, Q, vp, vd, reg)
        break
    count += 1
print(("PASS" if ok else "FAIL") + " (a), (b) and the upper bound of (c) on %d random pairs of priors (exact)" % count)

# (c) attainment of 2 TV on the binary example
for k in range(0, 21):
    e = F(k, 20)
    P = [min(F(1), F(1, 2) + e), max(F(0), F(1, 2) - e)]
    Q = [F(1, 2), F(1, 2)]
    tv = sum(abs(P[i] - Q[i]) for i in range(2)) / 2
    v = dual(P, Q)
    if v != min(1, 2 * e) or v != min(1, 2 * tv):
        ok = False
        print("FAIL binary", e, v)
print(("PASS" if ok else "FAIL") + " (c) the binary example attains min(1, 2e) for e = 0, 1/20, ..., 1")

# (d) point mass
for k in range(0, 20):
    e = F(k, 20)
    for m in range(1, 5):
        rest = [F(rng.randint(1, 9)) for _ in range(m)]
        s = sum(rest)
        Q = [1 - e] + [e * x / s for x in rest]
        P = [F(1)] + [F(0)] * m
        v = dual(P, Q)
        target = min(F(1), e / (1 - e))
        if v != target or primal(P, Q)[0] != target:
            ok = False
            print("FAIL point mass", e, v, target)
print(("PASS" if ok else "FAIL") + " (d) the point-mass value min(1, e/(1-e)) for e = 0, 1/20, ..., 19/20")
print("RESULT: PASS" if ok else "RESULT: FAIL")
