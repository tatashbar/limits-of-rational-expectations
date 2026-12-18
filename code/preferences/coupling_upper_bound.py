"""Upper bound of Theorem 14 (general preferences with curvature bounds).

Part A (exact rational arithmetic, 40 random settings): the coupling inequality behind the proof,
    E_{P^w} m(x,z) - E_{Q^w} m(y,z')
        <= (1-b)[J(v) - L(x) + L(y)] + b[U(1) - U(x) + U(y)],
for x >= y, with b computed from the actual total variation distance, and its
consequence B(l + x - y) - B(l) <= (1-b)J(v) + bU(1) whenever the first-order
signs of two optima hold (left side >= 0). Random marginals obey (15):
curvature between L' and U', endpoint signs m(0) >= 0 >= m(1), peer modulus J
(curvature may depend on peers; peer effects need not be monotone; unequal
weights; random laws).

Part B (40-digit floating point): 80 two-agent, one-type economies drawn at random
from the class (replies need not be monotone). All equilibria under P and under Q
are found by a sign scan plus bisection; the forward excess, the reverse excess
and the Hausdorff distance are compared with ||r||_inf, r the least fixed point of
D_e in (16), and every pair of equilibria (one under each law) with the
greatest fixed point of D_e reached from the widths s (unrestricted pairs).

Run from the repository root: python3 -I -B code/preferences/coupling_upper_bound.py
"""
import random
from fractions import Fraction as F
import mpmath as mp

mp.mp.dps = 40
rng = random.Random(20261218)
# Sample sizes, kept small so that the program runs in about two minutes. With 150 and 120
# (about 214,000 inequalities and 120 economies) the program also passes and runs in about
# five minutes.
PART_A_TRIALS = 40
PART_B_ECONOMIES = 80


class CheckFailed(Exception):
    """Raised when a check fails."""


def require(cond, msg="check"):
    if not cond:
        raise CheckFailed(str(msg))


def run_part(name, fn):
    """Run one part of the program and print PASS or FAIL with its name."""
    try:
        fn()
    except CheckFailed as exc:
        print("FAIL " + name + ": " + str(exc))
        return False
    print("PASS " + name)
    return True


def rfrac(lo, hi, den=24):
    lo, hi = F(lo), F(hi)
    k = rng.randint(0, den)
    return lo + (hi - lo) * F(k, den)


def random_primitives(K):
    """L(a)=l1 a + l2 a^2, U(a)=u1 a + u2 a^2, 1 <= L' <= U' <= K, convex."""
    while True:
        l1 = rfrac(1, 2)
        l2 = rfrac(0, 1)
        u1 = l1 + rfrac(0, 1)
        u2 = rfrac(0, 1)
        if l1 + 2 * l2 <= u1 + 2 * u2 <= K and u1 >= l1:
            return (l1, l2), (u1, u2)


def poly(c, a):
    return c[0] * a + c[1] * a * a


def random_states(Lc, Uc, kappa, gamma_max, nstates):
    """Each state: weight w, intercept c, peer slope g, curvature mix th0+th1*z.
    m(a,z) = c + g*z - [th(z) L(a) + (1-th(z)) U(a)], th(z) in [0,1].
    Endpoint signs need c + g z in [0, L(1)] for z in [0,1]."""
    L1 = poly(Lc, F(1))
    U1 = poly(Uc, F(1))
    states = []
    for _ in range(nstates):
        w = rfrac(F(1) / kappa, 1)
        g = rfrac(-gamma_max, gamma_max)
        lo = max(F(0), -g)
        hi = L1 - max(F(0), g)
        if hi < lo:
            g = F(0)
            lo, hi = F(0), L1
        c = rfrac(lo, hi)
        th0 = rfrac(0, 1)
        th1 = rfrac(-th0, 1 - th0)
        states.append((w, c, g, th0, th1))
    # peer modulus: |m(a,z)-m(a,z')| <= (|g| + |th1| (U(1)-L(1))) |z-z'|
    Gam = max(abs(s[2]) + abs(s[4]) * (U1 - L1) for s in states)
    return states, Gam


def marg(st, Lc, Uc, a, z):
    w, c, g, th0, th1 = st
    th = th0 + th1 * z
    return c + g * z - (th * poly(Lc, a) + (1 - th) * poly(Uc, a))


def random_law(n):
    xs = [rng.randint(0, 6) for _ in range(n)]
    if sum(xs) == 0:
        xs[0] = 1
    s = sum(xs)
    return [F(x, s) for x in xs]


def tilted_mean(law, states, f):
    num = sum(p * st[0] * f(st) for p, st in zip(law, states))
    den = sum(p * st[0] for p, st in zip(law, states))
    return num / den


def part_a(trials=PART_A_TRIALS):
    checks = 0
    kkt = 0
    worst = None
    for _ in range(trials):
        K = F(rng.choice([1, 2, 3, 4]))
        Lc, Uc = random_primitives(K) if K > 1 else (((F(1), F(0)), (F(1), F(0))))
        kappa = F(rng.choice([1, 2, 5]))
        ns = rng.randint(1, 5)
        states, Gam = random_states(Lc, Uc, kappa, F(1, 2), ns)
        P, Q = random_law(ns), random_law(ns)
        tv = sum(abs(p - q) for p, q in zip(P, Q)) / 2
        b = kappa * tv / (1 - tv + kappa * tv)
        ell = rfrac(0, F(1, 2))
        u = rfrac(ell, 1)
        L1, U1 = poly(Lc, F(1)), poly(Uc, F(1))
        grid = [ell + (u - ell) * F(i, 6) for i in range(7)]
        zs = [F(i, 4) for i in range(5)]
        for x in grid:
            for y in grid:
                if x < y:
                    continue
                for z in zs:
                    for z2 in zs:
                        v = abs(z - z2)
                        J = Gam * v
                        for (A, Bl) in ((P, Q), (Q, P)):
                            lhs = tilted_mean(A, states, lambda st: marg(st, Lc, Uc, x, z)) \
                                - tilted_mean(Bl, states, lambda st: marg(st, Lc, Uc, y, z2))
                            M = J - poly(Lc, x) + poly(Lc, y)
                            N = U1 - poly(Uc, x) + poly(Uc, y)
                            rhs = (1 - b) * M + b * N
                            require(lhs <= rhs, ("coupling inequality", lhs, rhs))
                            checks += 1
                            slack = rhs - lhs
                            worst = slack if worst is None else min(worst, slack)
                            if lhs >= 0:
                                kkt += 1
                                Bf = lambda a: (1 - b) * poly(Lc, a) + b * poly(Uc, a)
                                require(Bf(ell + x - y) - Bf(ell) <= (1 - b) * J + b * U1, "B increment")
    print(f"Part A: {checks} exact coupling inequalities, {kkt} first-order-sign cases; min slack {float(worst):.3g}")
    return True


# ---------------- Part B: full equilibrium sets (two agents) ----------------

def mpf(x):
    return mp.mpf(x.numerator) / x.denominator


def best_reply(law, states, Lc, Uc, z, ell, u):
    """Maximizer on [ell,u] of the concave expected utility; FOC sign test + bisection."""
    # expected marginal (up to the positive factor E w) = A0 - A1 a - A2 a^2
    A0 = A1 = A2 = mp.mpf(0)
    for p, st in zip(law, states):
        w, c, g, th0, th1 = [mpf(t) for t in st]
        th = th0 + th1 * z
        pw = mpf(p) * w
        A0 += pw * (c + g * z)
        A1 += pw * (th * mpf(Lc[0]) + (1 - th) * mpf(Uc[0]))
        A2 += pw * (th * mpf(Lc[1]) + (1 - th) * mpf(Uc[1]))
    fo = lambda a: A0 - A1 * a - A2 * a * a
    lo, hi = mpf(ell), mpf(u)
    if fo(lo) <= 0:
        return lo
    if fo(hi) >= 0:
        return hi
    if A2 == 0:
        return A0 / A1
    return (-A1 + mp.sqrt(A1 * A1 + 4 * A2 * A0)) / (2 * A2)


def equilibria(econ, law1, law2):
    """All equilibria of the two-agent game: z2 = BR2(BR1(z2)) via scan + bisection."""
    (s1, L1c, U1c, l1, u1), (s2, L2c, U2c, l2, u2) = econ
    def phi(z2):
        z1 = best_reply(law1, s1, L1c, U1c, z2, l1, u1)
        return best_reply(law2, s2, L2c, U2c, z1, l2, u2) - z2, z1
    N = 400
    lo2, hi2 = mpf(l2), mpf(u2)
    eqs = []
    if hi2 == lo2:
        d, z1 = phi(lo2)
        return [(z1, lo2)]
    pts = [lo2 + (hi2 - lo2) * i / N for i in range(N + 1)]
    vals = [phi(p)[0] for p in pts]
    tol = mp.mpf(10) ** -30
    for i in range(N + 1):
        if abs(vals[i]) < tol:
            eqs.append(pts[i])
    for i in range(N):
        if vals[i] * vals[i + 1] < 0:
            a, b = pts[i], pts[i + 1]
            fa = vals[i]
            for _ in range(120):
                m = (a + b) / 2
                fm = phi(m)[0]
                if fm * fa > 0:
                    a, fa = m, fm
                else:
                    b = m
            eqs.append((a + b) / 2)
    return [(phi(z2)[1], z2) for z2 in eqs]


def D_e(prims, e, kappa_v, v_other):
    Lc, Uc, ell, u, Gam = prims
    b = kappa_v * e / (1 - e + kappa_v * e)
    B2 = (1 - b) * mpf(Lc[1]) + b * mpf(Uc[1])
    B1 = (1 - b) * mpf(Lc[0]) + b * mpf(Uc[0])
    Bf = lambda a: B1 * a + B2 * a * a
    U1 = mpf(Uc[0] + Uc[1])
    J = min(mpf(Gam) * v_other, U1)
    y = min(Bf(mpf(u)), Bf(mpf(ell)) + (1 - b) * J + b * U1)
    if B2 == 0:
        a = y / B1
    else:
        a = (-B1 + mp.sqrt(B1 * B1 + 4 * B2 * y)) / (2 * B2)
    return a - mpf(ell)


def part_b(trials=PART_B_ECONOMIES):
    tests = 0
    tightest = mp.mpf(1)
    multi = 0
    for _ in range(trials):
        K = F(rng.choice([2, 3, 4]))
        kappa = F(rng.choice([1, 2, 4]))
        econ_P, econ_Q, prims = [], [], []
        ns = rng.randint(2, 4)
        P_laws, Q_laws = [], []
        es = []
        for i in range(2):
            Lc, Uc = random_primitives(K)
            states, Gam = random_states(Lc, Uc, kappa, F(rng.choice([1, 2, 3])), ns)
            ell = rfrac(0, F(1, 2))
            u = rfrac(ell, 1)
            P, Q = random_law(ns), random_law(ns)
            tv = sum(abs(p - q) for p, q in zip(P, Q)) / 2
            es.append(mpf(tv))
            econ_P.append((states, Lc, Uc, ell, u))
            P_laws.append(P)
            Q_laws.append(Q)
            prims.append((Lc, Uc, ell, u, Gam))
        # each agent's cap e_i is its own TV distance
        def iterate(start):
            r = start
            for _ in range(4000):
                r_new = [D_e(prims[0], es[0], mpf(kappa), r[1]), D_e(prims[1], es[1], mpf(kappa), r[0])]
                if max(abs(r_new[0] - r[0]), abs(r_new[1] - r[1])) < mp.mpf(10) ** -32:
                    return r_new
                r = r_new
            return r
        r = iterate([mp.mpf(0), mp.mpf(0)])
        R = iterate([mpf(prims[0][3] - prims[0][2]), mpf(prims[1][3] - prims[1][2])])
        rn = max(r)
        XP = equilibria(econ_P, P_laws[0], P_laws[1])
        XQ = equilibria(econ_P, Q_laws[0], Q_laws[1])
        require(XP and XQ, "Brouwer: equilibria exist")
        if len(XP) > 1 or len(XQ) > 1:
            multi += 1
        dist = lambda x, y: max(abs(x[0] - y[0]), abs(x[1] - y[1]))
        fwd = max(min(dist(x, y) for y in XP) for x in XQ)
        rev = max(min(dist(x, y) for y in XQ) for x in XP)
        tol = mp.mpf(10) ** -12
        require(fwd <= rn + tol and rev <= rn + tol, ("upper bound of Theorem 14", fwd, rev, rn))
        # unrestricted pairs: any pair (x in X(Q), y in X(P)) has d <= R, the greatest root from s
        for x in XQ:
            for y in XP:
                require(abs(x[0] - y[0]) <= R[0] + tol and abs(x[1] - y[1]) <= R[1] + tol, "greatest root")
        tests += 1
        tightest = min(tightest, rn - max(fwd, rev))
    print(f"Part B: {tests} random two-agent economies ({multi} with several equilibria); "
          f"forward/reverse/Hausdorff <= ||r|| and every pair <= greatest root in all; smallest slack {mp.nstr(tightest, 5)}")
    return True


if __name__ == "__main__":
    ok = run_part("Part A: coupling inequality and its consequence (exact)", part_a)
    ok = run_part("Part B: excesses, Hausdorff distance and unrestricted pairs in random economies", part_b) and ok
    print("RESULT: PASS" if ok else "RESULT: FAIL")
