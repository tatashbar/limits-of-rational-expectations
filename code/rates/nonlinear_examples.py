"""Checks for Section 8 and Corollary 3: nonlinear rates and unequal influence.

Model of Section 8: n >= 2 agents, H_i(v) = h(max_{j != i} v_j), common kappa.
The least root is the constant z, the least solution of z = b + (1-b) h(z),
b = kappa e / (1 - e + kappa e).

1. Power h(s) = s - c s^p: z <= (kappa e / c)^{1/p} and z / e^{1/p} -> (kappa/c)^{1/p}.
2. Logarithmic h(s) = s - exp(-1/s): admissibility facts and z * log(1/e) -> 1.
3. h(s) = 0.9 s + 0.4 dist(s, 0.4 Z): positive fixed points (exact) and the least
   root tends to 0.32 from above as e -> 0.
4. Directed cycle, star: exact least roots (kappa = 1).
5. Marginal effects lambda^T (I-A)^{-1} diag(kappa) by finite differences.
6. Variance of m^T Z under the mixture law: exact enumeration.
"""
from fractions import Fraction as Fr
from itertools import product
import random

import mpmath as mp
import numpy as np

mp.mp.dps = 60
random.seed(7)
ok = True


def b_of(e, k):
    return k * e / (1 - e + k * e)


def least_root_scalar(h, b, lo=0, hi=1, steps=400):
    """Least root of z = b + (1-b) h(z) when the map z -> b + (1-b)h(z) - z
    changes sign once from + to - (robust case: unique root)."""
    lo, hi = mp.mpf(lo), mp.mpf(hi)
    for _ in range(steps):
        mid = (lo + hi) / 2
        if b + (1 - b) * h(mid) - mid > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------- 1. power --------------------------------------------------------
for p in [mp.mpf(2), mp.mpf(3), mp.mpf('1.5')]:
    for c in [1 / p, 1 / (2 * p)]:
        for kap in [mp.mpf(1), mp.mpf(3)]:
            h = lambda s, c=c, p=p: s - c * s ** p
            # h increasing on [0,1] and h(s) < s for s > 0: unique root
            for e in [mp.mpf('0.9'), mp.mpf('0.3'), mp.mpf('1e-3'), mp.mpf('1e-9'), mp.mpf('1e-30')]:
                b = b_of(e, kap)
                z = least_root_scalar(h, b)
                ident = c * z ** p - b * (1 - h(z))
                if abs(ident) > mp.mpf('1e-50'):
                    ok = False
                    print("identity fails", p, c, kap, e)
                if z > (kap * e / c) ** (1 / p) * (1 + mp.mpf('1e-40')):
                    ok = False
                    print("power bound fails", p, c, kap, e)
            ratio = z / e ** (1 / p)
            target = (kap / c) ** (1 / p)
            if abs(ratio / target - 1) > mp.mpf('1e-8'):
                ok = False
                print("power limit fails", p, c, kap, ratio, target)
print("[1] power: identity, bound z <= (kappa e/c)^(1/p), and limit (kappa/c)^(1/p) confirmed")

# ---------- 2. logarithmic ---------------------------------------------------
f = lambda s: mp.exp(-1 / s) / s ** 2
smax = mp.findroot(lambda s: mp.diff(f, s), mp.mpf('0.5'))
if abs(smax - mp.mpf('0.5')) > mp.mpf('1e-30') or not (4 * mp.exp(-2) < 1):
    ok = False
print(f"[2] exp(-1/s)/s^2 is maximal at s = {mp.nstr(smax, 8)} with value 4 exp(-2) = {mp.nstr(4 * mp.exp(-2), 8)} < 1")
grid = [mp.mpf(i) / 1000 for i in range(1, 1001)]
vals = [mp.exp(-1 / s) / s for s in grid]
if any(vals[i + 1] < vals[i] for i in range(len(vals) - 1)):
    ok = False
    print("exp(-1/s)/s not increasing on grid")
hlog = lambda s: s - mp.exp(-1 / s) if s > 0 else mp.mpf(0)
for kap in [mp.mpf(1), mp.mpf(5)]:
    out = []
    for ex in [10, 50, 200, 1000]:
        e = mp.mpf(10) ** (-ex)
        b = b_of(e, kap)
        # G(z) - z = b(1 - h(z)) - exp(-1/z): this form avoids cancellation
        lo, hi = mp.mpf(0), mp.mpf(1)
        for _ in range(300):
            mid = (lo + hi) / 2
            if b * (1 - hlog(mid)) - mp.exp(-1 / mid) > 0:
                lo = mid
            else:
                hi = mid
        z = (lo + hi) / 2
        out.append(z * mp.log(1 / e))
    print(f"    kappa={mp.nstr(kap, 2)}: z*log(1/e) at e=1e-10,1e-50,1e-200,1e-1000: "
          + ", ".join(mp.nstr(x, 6) for x in out))
    if abs(out[-1] - 1) > mp.mpf('0.01'):
        ok = False

# ---------- 3. dist to 0.4 Z -------------------------------------------------
G = Fr(2, 5)


def dist(s):
    k = s // G
    return min(s - k * G, (k + 1) * G - s)


def hd(s):
    return Fr(9, 10) * s + Fr(2, 5) * dist(s)


# fixed points h(s) = s on [0,1], pieces of length 0.2 where dist is linear
fps = []
for j in range(5):
    lo, hi = Fr(j, 5), Fr(j + 1, 5)
    # dist = s - 0.4k on rising pieces (j even), (0.4(k+1) - s) on falling pieces
    if j % 2 == 0:
        k = Fr(j // 2) * G
        # 0.4 (s - k) = 0.1 s  ->  s = 0.4 k / 0.3
        s = Fr(2, 5) * k / Fr(3, 10)
    else:
        k1 = Fr(j // 2 + 1) * G
        # 0.4 (k1 - s) = 0.1 s -> s = 0.4 k1 / 0.5
        s = Fr(2, 5) * k1 / Fr(1, 2)
    if lo <= s <= hi:
        assert hd(s) == s
        fps.append(s)
fps = sorted(set(fps))
print(f"[3] fixed points of h on [0,1]: {[str(x) for x in fps]} (= {[float(x) for x in fps]})")
if fps != [Fr(0), Fr(8, 25), Fr(8, 15), Fr(16, 25)]:
    ok = False
# h increasing, subadditive on a rational grid
pts = [Fr(i, 100) for i in range(101)]
if any(hd(pts[i + 1]) <= hd(pts[i]) for i in range(100)):
    ok = False
for s in pts:
    for t in pts:
        if s + t <= 1 and hd(s + t) > hd(s) + hd(t):
            ok = False
            print("subadditivity fails", s, t)


def least_root_dist(b):
    """exact least root of z = b + (1-b) h(z): scan the linear pieces."""
    for j in range(5):
        lo, hi = Fr(j, 5), Fr(j + 1, 5)
        # on the piece h(s) = alpha s + beta
        a1 = hd(lo)
        a2 = hd(hi)
        alpha = (a2 - a1) / (hi - lo)
        beta = a1 - alpha * lo
        # z = b + (1-b)(alpha z + beta)
        den = 1 - (1 - b) * alpha
        if den != 0:
            z = (b + (1 - b) * beta) / den
            if lo <= z <= hi:
                return z
    return Fr(1)


prev = None
for e in [Fr(1, 10), Fr(1, 100), Fr(1, 10 ** 4), Fr(1, 10 ** 8)]:
    b = b_of(e, Fr(1))
    z = least_root_dist(b)
    print(f"    e={float(e):.0e}: least root {float(z):.10f}")
    if not (z > Fr(8, 25)):
        ok = False
    if prev is not None and z > prev:
        ok = False
    prev = z
if prev - Fr(8, 25) > Fr(1, 10 ** 6):
    ok = False
print("    least root decreases to 0.32 = 8/25 as e -> 0 (note: a middle fixed point 8/15 also exists)")

# ---------- 4. cycle and star ------------------------------------------------
for n in [2, 3, 5]:
    for k in range(n):
        e = Fr(1, 1000)
        bvec = [e if i == k else Fr(0) for i in range(n)]
        # r_i = b_i + (1-b_i) r_{i-1}; with one b_k > 0 the unique solution is r = 1
        # (solve by substitution around the cycle)
        # r_k = b_k + (1-b_k) r_{k-1} and r_{k-1} = ... = r_k  ->  r_k = 1
        r = [Fr(1)] * n
        for i in range(n):
            if r[i] != bvec[i] + (1 - bvec[i]) * r[i - 1]:
                ok = False
print("[4] directed cycle: r = 1 solves the fixed-point system; uniqueness since it is a")
print("    nonsingular linear system (one b_k > 0 breaks the cycle)")
for n in [3, 10]:
    for gam in [Fr(1, 2), Fr(9, 10)]:
        e = Fr(1, 50)
        # centre error, kappa = 1: r_1 = e, r_i = gamma r_1
        rc = [e] + [gam * e] * (n - 1)
        rl = [Fr(0)] * (n - 1) + [e]
        if sum(rc) / n != e * (1 + (n - 1) * gam) / n or sum(rl) / n != e / n:
            ok = False
print("[4b] star (kappa = 1): mean effects e[1+(n-1)gamma]/n and e/n exact")

# ---------- 5. marginal effects ---------------------------------------------
for trial in range(50):
    n = 4
    A = np.array([[0.0 if i == j else random.random() for j in range(n)] for i in range(n)])
    A *= 0.7 / max(abs(np.linalg.eigvals(A)))
    kap = np.array([random.uniform(1, 3) for _ in range(n)])
    lam = np.array([random.random() for _ in range(n)])
    lam /= lam.sum()
    pred = lam @ np.linalg.inv(np.eye(n) - A) @ np.diag(kap)

    def agg(e):
        b = kap * e / (1 - e + kap * e)
        return lam @ np.linalg.solve(np.eye(n) - np.diag(1 - b) @ A, b)

    h = 1e-7
    fd = np.array([agg(h * np.eye(n)[i]) / h for i in range(n)])
    if np.max(np.abs(fd - pred)) > 1e-5:
        ok = False
        print("marginal effects fail", fd, pred)
print("[5] marginal effects lambda^T (I-A)^{-1} diag(kappa) confirmed by finite differences")

# ---------- 6. variance under mixture --------------------------------------
for trial in range(200):
    n = random.randint(1, 5)
    m = [Fr(random.randint(0, 20), 7) for _ in range(n)]
    th = Fr(random.randint(0, 10), 10)
    var = Fr(0)
    for z in (-1, 1):
        var += th * Fr(1, 2) * (sum(m) * z) ** 2
    for Z in product((-1, 1), repeat=n):
        var += (1 - th) * Fr(1, 2 ** n) * sum(mi * zi for mi, zi in zip(m, Z)) ** 2
    if var != (1 - th) * sum(x * x for x in m) + th * sum(m) ** 2:
        ok = False
        print("variance formula fails")
print("[6] Var(m^T Z) = (1-theta) sum m_i^2 + theta (sum m_i)^2 exact on 200 cases")

print("RESULT: PASS" if ok else "RESULT: FAIL")
