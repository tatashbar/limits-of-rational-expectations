"""The three examples on the limits of the common-mass argument (shared models with
Cartesian support), exact rational arithmetic.

Example 1: theta and a signal s observed by agents 1 and 2 are independent fair bits;
           agent 3 sees nothing; only P(s=1) may change to 1/2 + d, |d| <= e <= 1/4;
           H_1(v) = v_2, H_2(v) = v_1, H_3 = 0, unit stakes. Claim: the exact frontier is e.
Example 2: two agents, no signals, fair bit, unit stakes, e = 2/5, subjective probability
           in [1/10, 9/10], peer modulus h(s) = 0.9 s + 0.5 dist(s, 0.4 Z).
           Claim: overlap root 1 (contraction 0.84) but either excess at most 0.999.
           Every number used in the proof is recomputed, and h is shown to meet neither
           shape condition of Theorem 18.
Example 3: two uninformed agents with unit stakes, fair bit, peer coefficient 1 - u,
           0 < u <= 1/2, common prior within u^2 of the truth, cap e.
           Claim: V(e) = sup_u min(e, u^2)/u = sqrt(e) for e <= 1/4, and
           V/(1+V) <= F <= V. With unequal stakes (kappa = 2) the value at e = 1/4 is at
           least 8/15, so the value sqrt(e) uses unit stakes.

Run from the repository root: python3 -I -B code/shared_models/cartesian_support_examples.py
"""
from fractions import Fraction as F
from itertools import product
import math


class CheckFailed(Exception):
    """Raised when a check fails."""


def require(cond, msg="check"):
    if not cond:
        raise CheckFailed(str(msg))

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


# ---------------- Example 1 ----------------
print("== Example 1 ==")
for e in [F(1, 4), F(1, 10), F(1, 37)]:
    for d in [e, -e, e / 2]:
        P = {(th, s): F(1, 4) for th in (0, 1) for s in (0, 1)}
        Q = {(th, s): F(1, 2) * ((F(1, 2) + d) if s == 1 else (F(1, 2) - d)) for th in (0, 1) for s in (0, 1)}
        cond = all(Q[(th, s)] / sum(Q[(t2, s)] for t2 in (0, 1)) == F(1, 2) for th in (0, 1) for s in (0, 1))
        tv3 = sum(abs(Q[w] - P[w]) for w in P) / 2
        prior_fixed = all(sum(Q[(th, s)] for s in (0, 1)) == F(1, 2) for th in (0, 1))
        # least root of T in (20): agents 1,2 rows unchanged (delta 0); T_{1s} = v_{2s}, T_{2s} = v_{1s}; T_3 = delta_3
        v = {('1', 0): F(0), ('1', 1): F(0), ('2', 0): F(0), ('2', 1): F(0), '3': F(0)}
        for _ in range(5):
            v = {('1', 0): v[('2', 0)], ('1', 1): v[('2', 1)], ('2', 0): v[('1', 0)], ('2', 1): v[('1', 1)], '3': tv3}
        if not (cond and tv3 == abs(d) and prior_fixed and min(Q.values()) >= F(1, 8) and max(v.values()) == abs(d)):
            check(f"Example 1 at e={e}, d={d}", False)
check("Example 1: rows of agents 1, 2 unchanged; agent 3 TV = |d|; prior fixed; atoms >= 1/8; root max = |d| (frontier e)", ok)

# ---------------- Example 2 ----------------
print("== Example 2 ==")


def h(s):
    s = F(s)
    k = round(s / F(2, 5))
    return F(9, 10) * s + abs(s - F(2, 5) * k) / 2


N = 400
grid = [F(k, N) for k in range(N + 1)]
check("h(0) = 0 and h(1) = 1", h(0) == 0 and h(1) == 1)
check("h increasing on a grid of step 1/400", all(h(grid[k + 1]) > h(grid[k]) for k in range(N)))
check("h is 1.4-Lipschitz with slopes 1.4 and 0.4 on the grid",
      all((h(grid[k + 1]) - h(grid[k])) * N in (F(7, 5), F(2, 5)) for k in range(N)))
check("h subadditive on all grid pairs with a + b <= 1",
      all(h(grid[a] + grid[b]) <= h(grid[a]) + h(grid[b]) for a in range(N + 1) for b in range(N + 1 - a)))
e = F(2, 5)
check("overlap map 0.4 + 0.6 h has contraction factor 0.6 * 1.4 = 0.84", (1 - e) * F(7, 5) == F(21, 25))
check("its fixed point is 1", e + (1 - e) * h(1) == 1)
check("h(0.998) = 0.9972", h(F(998, 1000)) == F(9972, 10000))
check("0.4 + 0.6 h(0.998) < 0.999, so the other gap exceeds 0.998", e + (1 - e) * h(F(998, 1000)) < F(999, 1000))
check("also for any delta <= 0.4 (delta + (1 - delta) h(0.998) <= 0.4 + 0.6 h(0.998))",
      all(dl + (1 - dl) * h(F(998, 1000)) <= e + (1 - e) * h(F(998, 1000)) for dl in [F(k, 100) for k in range(41)]))
check("atoms at least 0.1 give state targets within 0.002/0.1 = 0.02 of the endpoint", F(2, 1000) / F(1, 10) == F(2, 100))
check("h(0.4) = 0.36 and 0.02 + h(0.4) = 0.38 <= 0.4", h(F(2, 5)) == F(36, 100) and F(2, 100) + h(F(2, 5)) == F(38, 100))
check("h fails H(v) <= |v| (h(0.2) = 0.28 > 0.2)", h(F(1, 5)) == F(28, 100))
check("h fails H(a v) >= a H(v) (h(0.4) < (2/3) h(0.6))", h(F(2, 5)) < F(2, 3) * h(F(3, 5)))

# ---------------- Example 3 ----------------
print("== Example 3 ==")
for e in [F(1, 4), F(1, 16), F(1, 100), F(1, 10000)]:
    se = F(math.isqrt(e.numerator), math.isqrt(e.denominator))
    require(se * se == e, 'check')
    us = [F(k, 2000) for k in range(1, 1001)] + [se]
    vals = [min(e, u * u) / u for u in us]
    check(f"e = {e}: sup_u min(e, u^2)/u = sqrt(e) = {se} (grid of u plus u = sqrt(e))", max(vals) == se)
    # V for the two-agent linear network: delta/(1 - (1 - u)) = delta/u; F exact = delta/(u + delta - u delta)
    Fs = [min(e, u * u) / (u + min(e, u * u) - u * min(e, u * u)) for u in us]
    check(f"e = {e}: V/(1+V) <= F <= V at every u", all(v / (1 + v) <= f <= v for v, f in zip(vals, Fs)))
# the value sqrt(e) needs unit stakes: with weight ratio t = 1/2 (allowed when kappa >= 2) the tilted TV
# of the shift Q(1) = 3/4 is 4/15 > 1/4, so at e = 1/4, u = 1/2 the visit sum is at least 8/15 > 1/2 = sqrt(e)
t, q1 = F(1, 2), F(3, 4)
tv_tilt = t * q1 / (t * q1 + 1 - q1) - t / (1 + t)
check("with kappa = 2 (t = 1/2) the tilted TV at Q(1) = 3/4 is 4/15 > 1/4, so V(1/4) >= 8/15 > sqrt(1/4):"
      " the value sqrt(e) uses unit stakes", tv_tilt == F(4, 15) and tv_tilt / F(1, 2) == F(8, 15))
check("atoms >= 1/4 when u <= 1/2 (u^2 <= 1/4)", F(1, 2) - F(1, 2) ** 2 == F(1, 4))
check("strategic gap at v = (a, a): v_i - (1 - u) v_j = u a -> 0 as u -> 0 (a = 1, u = 10^-k)",
      [F(1) - (1 - F(1, 10 ** k)) * F(1) for k in range(1, 6)] == [F(1, 10 ** k) for k in range(1, 6)])

print("RESULT: PASS" if ok else "RESULT: FAIL")
