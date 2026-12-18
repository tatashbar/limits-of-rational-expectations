"""Theorem 21 (exact price bound at a finite date) and the date-t action maximizer.

Checks, in exact rational arithmetic unless stated:
 1. For a constant pre-revelation action a, the expected stock E S_T obtained by
    simulating S' = min(1, gamma S + a) along every revelation date equals formula
    (23), for gamma in {0, 1/3, 1/2, 9/10, 1, 3/2, 2}, T = 1..14 and 30 pairs (a, h).
 2. Saturation: for gamma < 1, once the stock reaches 1 while investing it stays at 1.
 3. The expected action at date t equals a (1-h(a))^t, and the date-t maximizer over
    [0,B] is min{B, [(1-l)/(eta(1+pt))]^(1/p)} (checked against a fine grid in 30-digit
    arithmetic).

Run from the repository root: python3 -I -B code/information/finite_date_bound.py
"""
from fractions import Fraction as F
import mpmath as mp

ok = True


def report(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def c_gamma(m, g):
    return sum((g**j for j in range(m)), F(0))


def s_formula(T, m, a, g):
    inner = min(F(1), a*c_gamma(m, g))
    dec = F(1) if T == m else g**(T - m)
    return min(F(1), dec*inner)


def formula23(T, a, g, h):
    tot = F(0)
    for j in range(1, T):
        tot += h*(1-h)**(j-1)*s_formula(T, j, a, g)
    tot += (1-h)**(T-1)*s_formula(T, T, a, g)
    return tot


def simulate(T, a, g, h):
    """Expected S_T: revelation after investment number j (prob h(1-h)^(j-1)); after it actions are 0."""
    tot = F(0)
    for j in list(range(1, T)) + [None]:
        prob = h*(1-h)**(j-1) if j is not None else (1-h)**(T-1)
        S = F(0)
        for t in range(T):
            act = a if (j is None or t < j) else F(0)
            S = min(F(1), g*S + act)
        tot += prob*S
    return tot


gammas = [F(0), F(1, 3), F(1, 2), F(9, 10), F(1), F(3, 2), F(2)]
cases = []
for a in [F(1, 7), F(3, 10), F(1, 2), F(4, 5), F(19, 20)]:
    for (l, eta, p) in [(F(0), F(0), 1), (F(1, 5), F(0), 1), (F(0), F(1), 1), (F(0), F(1, 2), 2),
                        (F(1, 10), F(3, 5), 1), (F(0), F(1), 2)]:
        h = l + eta*a**p
        cases.append((a, h))
allgood = True
count = 0
for g in gammas:
    for (a, h) in cases:
        for T in range(1, 15):
            count += 1
            if formula23(T, a, g, h) != simulate(T, a, g, h):
                allgood = False
                print("  mismatch", g, a, h, T)
report("formula (23) equals the simulated expectation in %d exact cases" % count, allgood)

# saturation lemma
sat_ok = True
for g in [F(0), F(1, 3), F(1, 2), F(9, 10)]:
    for a in [F(k, 20) for k in range(1, 21)]:
        S = F(0)
        hit = False
        for t in range(60):
            S = min(F(1), g*S + a)
            if S == 1:
                hit = True
            elif hit:
                sat_ok = False
report("for gamma<1 the stock never leaves 1 while investment continues", sat_ok)

# expected action and its maximizer
mp.mp.dps = 30
opt_ok = True
for (l, eta, p) in [(0, 1, 1), (0, 0.5, 2), (0.1, 0.6, 0.5), (0.2, 0.8, 1.5), (0, 1, 0.3)]:
    l, eta, p = mp.mpf(l), mp.mpf(eta), mp.mpf(p)
    for t in [0, 1, 2, 5, 20, 100]:
        for B in [mp.mpf('0.05'), mp.mpf('0.2'), mp.mpf('0.6'), mp.mpf('0.95')]:
            f = lambda x: x*(1 - l - eta*mp.power(x, p))**t
            xstar = min(B, mp.power((1-l)/(eta*(1+p*t)), 1/p))
            grid_best = max(f(B*k/4000) for k in range(4001))
            if f(xstar) < grid_best - mp.mpf(10)**-20:
                opt_ok = False
                print("  optimizer", l, eta, p, t, B)
report("date-t action maximizer min{B,[(1-l)/(eta(1+pt))]^(1/p)}", opt_ok)

# expected action at date t: a(1-h)^t by enumeration of the first revelation
act_ok = True
for (a, h) in cases:
    for t in range(0, 10):
        e = sum((h*(1-h)**(j-1)*(a if t < j else 0) for j in range(1, t+1)), F(0)) + (1-h)**t*a
        if e != a*(1-h)**t:
            act_ok = False
report("expected action at date t equals a(1-h(a))^t", act_ok)

print("RESULT: PASS" if ok else "RESULT: FAIL")
