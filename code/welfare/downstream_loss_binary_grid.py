"""Theorem 8 (Section 14): exhaustive exact check on binary states.

One agent, one type, unit weight. The state is a bit omega in {0, 1}.
Objective law P(omega = 1) = pi, subjective law Q(omega = 1) = pi2, so the
total-variation error is e = |pi2 - pi|. The agent's target at the
subjective equilibrium is A(omega), at the objective equilibrium B(omega),
with |A(omega) - B(omega)| <= s and all values in [0, 1]. Equation (9):

    Delta = (E_Q A - E_P A)^2 + Var_P A - Var_P B.

Theorem 8 claims |Delta| <= L(e, s) = e^2 + C_s p_e (1 - p_e),
C_s = 1 - (1 - 2 s)_+^2, p_e = min(1/2, 1 - e).

Grid: pi, pi2, A(0), A(1) in {0, 1/14, ..., 1} (15^4 = 50,625 cases); for
each case every s in the same grid (15 values). For each (case, s) the
largest and smallest Delta over all admissible B are computed in closed
form (on two points, Var_P B = pi (1 - pi) (B(1) - B(0))^2, so only the
smallest and largest feasible |B(1) - B(0)| matter). The program also
counts the cases where the bound is attained, and checks that for every
(e, s) on the grid the Section 15 binary construction attains L(e, s).
"""
from fractions import Fraction as F
from itertools import product

N = 14
G = [F(k, N) for k in range(N + 1)]


def pos(x):
    return x if x > 0 else F(0)


def C(s):
    return 1 - pos(1 - 2 * s) ** 2


def L(b, s):
    p = min(F(1, 2), 1 - b)
    return b * b + C(s) * p * (1 - p)


Ltab = {(e, s): L(e, s) for e in G for s in G}

cases = 0
checks = 0
fails = 0
attained = set()
worst_ratio = F(0)
for pi, pi2, a0, a1 in product(G, G, G, G):
    cases += 1
    e = abs(pi2 - pi)
    v = pi * (1 - pi)
    gap = abs(a1 - a0)
    bias2 = ((pi2 - pi) * (a1 - a0)) ** 2
    varA = v * gap * gap
    for s in G:
        checks += 1
        mind = pos(gap - 2 * s)
        lo0, hi0 = max(F(0), a0 - s), min(F(1), a0 + s)
        lo1, hi1 = max(F(0), a1 - s), min(F(1), a1 + s)
        maxd = max(hi1 - lo0, hi0 - lo1)
        dmax = bias2 + varA - v * mind * mind
        dmin = bias2 + varA - v * maxd * maxd
        bound = Ltab[(e, s)]
        if dmax > bound or -dmin > bound or -dmin > C(s) / 4:
            fails += 1
            if fails <= 5:
                print("FAIL at", pi, pi2, a0, a1, s, dmax, dmin, bound)
        if dmax == bound and bound > 0:
            attained.add((e, s))
        if bound > 0:
            worst_ratio = max(worst_ratio, dmax / bound)

print(f"binary cases: {cases}, (case, s) checks: {checks}, violations: {fails}")
print(f"largest Delta / L(e, s) over the grid: {worst_ratio}")
print(f"(e, s) pairs with L > 0 attained on the grid: {len(attained)}"
      f" of {sum(1 for k in Ltab if Ltab[k] > 0)}")

# Section 15 binary construction with kappa = 1 (q = 1): the bit theta has
# P-mean p = p_e and Q-mean p + e; A = theta, B = t + (1 - 2t) theta with
# t = min(s, 1/2).  Then Delta must equal L(e, s) exactly.
cons_fail = 0
for e in G:
    for s in G:
        p = min(F(1, 2), 1 - e)
        t = min(s, F(1, 2))
        # two-point law of theta
        EP_A, EQ_A = p, p + e
        varA = p * (1 - p)
        varB = (1 - 2 * t) ** 2 * p * (1 - p)
        ok_mod = (t <= s)  # |A - B| = t on both bits
        delta = (EQ_A - EP_A) ** 2 + varA - varB
        if not (ok_mod and p + e <= 1 and delta == L(e, s)):
            cons_fail += 1
print(f"construction attains L(e, s) at all {len(G) ** 2} grid pairs: {cons_fail == 0}")

ok = fails == 0 and cons_fail == 0 and cases == 50625
print("RESULT: PASS" if ok else "RESULT: FAIL")
