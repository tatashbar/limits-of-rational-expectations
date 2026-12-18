"""Random and adversarial exact tests of the welfare bounds of Sections 14-17 (Theorems 8, 9 and 11).

(1) Theorem 8: |Delta| <= L(e, s) for unit weights, on finite state spaces
    with 2 to 6 atoms, e = TV(P, Q), s = max |A - B|.
(2) Section 15 weighted bound: with weights w in [1/kappa, 1] (the same under
    both laws), Delta = E_P w[(x - A)^2 - (y - B)^2], x = E_Q[wA]/E_Q w,
    y = E_P[wB]/E_P w, and |Delta| <= max_{q in {q0, 1}} q L(e/q, s),
    q0 = e + (1 - e)/kappa.
(3) Theorem 11 upper bound: two policies on the same agents, kappa = 1;
    whenever the baseline (P) loss of policy A is at most that of policy B,
    regret = perturbed loss of A - perturbed loss of B is at most
    e^2 + U* - (a sqrt(U*) - s)_+^2, with U* = p_e(1 - p_e), a = (1 - 2s)_+.
    The square root is bracketed by exact rationals; the test is
    conservative (it uses the upper end of the bracket).

All arithmetic is exact (fractions); the random numbers come from a fixed
seed so that the run is reproducible.
"""
import random
from fractions import Fraction as F
from math import isqrt

rng = random.Random(20261218)
ok = True


def pos(x):
    return x if x > 0 else F(0)


def C(s):
    return 1 - pos(1 - 2 * s) ** 2


def pb(b):
    return min(F(1, 2), 1 - b)


def L(b, s):
    p = pb(b)
    return b * b + C(s) * p * (1 - p)


def sqrt_bracket(x, digits=40):
    """Rationals lo <= sqrt(x) <= hi for a nonnegative rational x
    (lo = hi when x is the square of a rational)."""
    rn, rd = isqrt(x.numerator), isqrt(x.denominator)
    if rn * rn == x.numerator and rd * rd == x.denominator:
        return F(rn, rd), F(rn, rd)
    scale = 10 ** digits
    n = x.numerator * scale * scale // x.denominator
    r = isqrt(n)
    lo = F(r, scale)
    hi = F(r + 1, scale)
    # n was rounded down, so x*scale^2 >= n >= r^2 and x*scale^2 < n+1 <= (r+1)^2
    assert lo * lo <= x <= hi * hi
    return lo, hi


def rand_frac(den=60):
    return F(rng.randint(0, den), den)


def rand_law(k, den=60):
    w = [rng.randint(0, den) for _ in range(k)]
    if sum(w) == 0:
        w[rng.randrange(k)] = 1
    t = sum(w)
    return [F(x, t) for x in w]


def tv(p, q):
    return sum(abs(a - b) for a, b in zip(p, q)) / 2


def mean(p, f):
    return sum(a * b for a, b in zip(p, f))


def var(p, f):
    m = mean(p, f)
    return sum(a * (b - m) ** 2 for a, b in zip(p, f))


def near(a, s):
    """A random value within s of a, inside [0, 1]."""
    lo, hi = max(F(0), a - s), min(F(1), a + s)
    u = F(rng.randint(0, 40), 40)
    return lo + u * (hi - lo)


def compress(p, A, s):
    """Move each value toward the P-mean by at most s (smallest variance)."""
    m = mean(p, A)
    return [a - max(-s, min(s, a - m)) for a in A]


def law_pair(k, adversarial):
    if adversarial:
        # two exclusive atoms plus shared mass, as in Section 15
        e = rand_frac(20)
        P = rand_law(k)
        Q = list(P)
        # move mass e (or what is available) from atom 0 to atom 1
        mv = min(e, P[0])
        Q[0] -= mv
        Q[1] += mv
        return P, Q
    return rand_law(k), rand_law(k)


# ---------------------------------------------------------------- (1) and (2)
n1 = n2 = 0
fail1 = fail2 = 0
best1 = F(0)
best2 = F(0)
for trial in range(40000):
    k = rng.randint(2, 6)
    adversarial = trial % 2 == 1
    P, Q = law_pair(k, adversarial)
    e = tv(P, Q)
    if trial % 4 < 2:
        A = [F(rng.randint(0, 1)) for _ in range(k)]  # binary targets
    else:
        A = [rand_frac() for _ in range(k)]
    s = rand_frac(20)
    if trial % 3 == 0:
        B = compress(P, A, s)
    else:
        B = [near(a, s) for a in A]
    s_eff = max(abs(a - b) for a, b in zip(A, B))
    # (1) unit weights
    delta = (mean(Q, A) - mean(P, A)) ** 2 + var(P, A) - var(P, B)
    bound = L(e, s_eff)
    n1 += 1
    if abs(delta) > bound:
        fail1 += 1
        print("FAIL (1)", P, Q, A, B, delta, bound)
    if bound > 0:
        best1 = max(best1, delta / bound)
    # (2) weights
    kappa = rng.choice([F(1), F(5, 4), F(3, 2), F(2), F(3), F(10)])
    w = [1 / kappa + rand_frac(10) * (1 - 1 / kappa) for _ in range(k)]
    if adversarial:
        w[0] = F(1)
        w[1] = F(1)
        for j in range(2, k):
            w[j] = 1 / kappa
    EQw = mean(Q, w)
    EPw = mean(P, w)
    x = mean(Q, [a * b for a, b in zip(w, A)]) / EQw
    y = mean(P, [a * b for a, b in zip(w, B)]) / EPw
    d2 = sum(p * wi * ((x - a) ** 2 - (y - b) ** 2) for p, wi, a, b in zip(P, w, A, B))
    q0 = e + (1 - e) / kappa
    bound2 = max(q * L(e / q, s_eff) for q in (q0, F(1)))
    n2 += 1
    if abs(d2) > bound2:
        fail2 += 1
        print("FAIL (2)", P, Q, A, B, w, kappa, d2, bound2)
    if bound2 > 0:
        best2 = max(best2, d2 / bound2)

print(f"(1) Theorem 8 random tests: {n1}, violations: {fail1}, largest ratio Delta/L: {float(best1):.6f}")
print(f"(2) weighted Section 15 bound tests: {n2}, violations: {fail2}, largest ratio: {float(best2):.6f}")
ok = ok and fail1 == 0 and fail2 == 0


# ---------------------------------------------------------------------- (3)
def bound13(e, s):
    """Conservative rational upper value for e^2 + U* - (a sqrt(U*) - s)_+^2
    (uses an upper bracket of the square root, so the value is <= (13))."""
    p = pb(e)
    U = p * (1 - p)
    a = pos(1 - 2 * s)
    lo, hi = sqrt_bracket(U)
    return e * e + U - pos(a * hi - s) ** 2, e * e + U - pos(a * lo - s) ** 2


n3 = n3used = fail3 = 0
best3 = F(0)
for trial in range(30000):
    n = rng.randint(1, 3)
    k = rng.randint(2, 5)
    P = rand_law(k)
    e_cap = rand_frac(20)
    s = rand_frac(20)
    Qs = []
    for i in range(n):
        Q = list(P)
        mv = min(e_cap, Q[0]) * F(rng.randint(0, 4), 4)
        Q[0] -= mv
        j = rng.randrange(1, k)
        Q[j] += mv
        Qs.append(Q)
    e = max(tv(P, Q) for Q in Qs)

    def policy(kind):
        base, pert = [], []
        for i in range(n):
            if kind == 0:   # follower type of Theorem 11 policy A
                th = [F(rng.randint(0, 1)) for _ in range(k)]
                t = min(s, F(1, 2))
                base.append([t + (1 - 2 * t) * x for x in th])
                pert.append(th)
            elif kind == 1:  # fair-sign type of policy B
                m = rand_frac(40) / 2
                sg = [F(rng.choice([-1, 1])) for _ in range(k)]
                base.append([F(1, 2) + g * m for g in sg])
                pert.append([F(1, 2) + g * pos(m - s) for g in sg])
            else:            # arbitrary
                A = [rand_frac() for _ in range(k)]
                pert.append(A)
                base.append([near(a, s) for a in A])
        return base, pert

    def losses(base, pert):
        lp = sum(var(P, b) for b in base) / n
        lq = sum((mean(Qs[i], pert[i]) - mean(P, pert[i])) ** 2 + var(P, pert[i])
                 for i in range(n)) / n
        return lp, lq

    kA = rng.choice([0, 0, 2])
    kB = rng.choice([1, 1, 2])
    lpA, lqA = losses(*policy(kA))
    lpB, lqB = losses(*policy(kB))
    n3 += 1
    if lpA > lpB:
        continue
    n3used += 1
    regret = lqA - lqB
    safe, loose = bound13(e, s)
    if regret > safe:
        if regret > loose:
            fail3 += 1
            print("FAIL (3)", e, s, regret, loose)
        else:
            print("UNDECIDED (3) within square-root bracket", e, s)
            fail3 += 1
    if loose > 0:
        best3 = max(best3, regret / loose)
print(f"(3) Theorem 11 tests: {n3} instances, {n3used} with A a baseline optimum,"
      f" violations: {fail3}, largest regret/(13): {float(best3):.6f}")
ok = ok and fail3 == 0

print("RESULT: PASS" if ok else "RESULT: FAIL")
