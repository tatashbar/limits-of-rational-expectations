"""Theorem 18 and Theorem 19 (frontiers of shared-model classes): random tests.

Random finite models: hidden state theta in {0,1}, n = 2 or 3 agents, 1 or 2 signals each,
full (Cartesian) support, free conditional rows Q_k, state-dependent weights in [1/kappa, 1].
p_k, q_k are the weight-tilted normalized rows; delta_k = TV(p_k, q_k);
T_k(v) = delta_k + sum_w min(p_kw, q_kw) H_i((v_{j, t_j(w)})_j)   (equation (20)).

Part A (exact rational arithmetic): the reply bound |B_P(x)_k - B_Q(y)_k| <= T_k(|x - y|)
        for random targets with modulus H (the upper estimate of Theorem 18).
Part B (floating point, tolerance 1e-9): the construction for the lower estimate (targets
        with I/2): y is a P equilibrium and the least Q equilibrium lies between y + r/2 and
        y + r (lower estimate R/2 <= F, and the upper estimate), for a general subadditive H.
Part C (floating point, tolerance 1e-9): the construction (21) with lambda < 1 under each
        shape condition: y is the least P equilibrium and y + r is the least Q equilibrium
        (so the distance is ||r_lambda||); for the nonexpansive shape both equilibria are
        unique; r_lambda increases to r as lambda tends to one. For information only: the
        same construction for a modulus that meets neither shape condition.
Part D (exact rational arithmetic): Theorem 19 for linear H = A v: V/(1+V) <= ||r|| <= V
        per model, and ||r|| = 1 when a changed row lies in a closed stochastic class.

Run from the repository root: python3 -I -B code/shared_models/shared_class_frontier.py
"""
import random
from fractions import Fraction as Fr
from itertools import product

random.seed(20261218)
ok = True
TOL = 1e-9


def check(name, cond):
    global ok
    if not cond:
        print("FAIL " + name)
    ok = ok and bool(cond)
    return cond


def rnd_pos(m, exact=True, lo=1, hi=9):
    xs = [random.randint(lo, hi) for _ in range(m)]
    s = sum(xs)
    return [Fr(x, s) if exact else x / s for x in xs]


class Model:
    def __init__(self, exact):
        self.exact = exact
        self.n = random.choice([2, 3])
        self.sig = [random.choice([1, 2]) for _ in range(self.n)]
        self.states = list(product(range(2), *[range(m) for m in self.sig]))  # (theta, t_1..t_n)
        Pj = rnd_pos(len(self.states), exact)
        self.P = dict(zip(self.states, Pj))
        self.types = [(i, t) for i in range(self.n) for t in range(self.sig[i])]
        self.tix = {k: a for a, k in enumerate(self.types)}
        one = Fr(1) if exact else 1.0
        kappa = 2
        self.w = {}
        for i in range(self.n):
            for s in self.states:
                u = random.randint(0, 6)
                self.w[(i, s)] = (Fr(1, kappa) + (1 - Fr(1, kappa)) * Fr(u, 6)) if exact else (1 / kappa + (1 - 1 / kappa) * u / 6)
        self.cells = {}
        for (i, t) in self.types:
            self.cells[(i, t)] = [s for s in self.states if s[1 + i] == t]
        mix = random.choice([Fr(1, 10), Fr(1, 3), Fr(1, 2), Fr(1)]) if exact else random.choice([0.1, 1 / 3, 0.5, 1.0])
        self.Qrow = {}
        for k, pts in self.cells.items():
            tot = sum(self.P[s] for s in pts)
            Pk = [self.P[s] / tot for s in pts]
            Rk = rnd_pos(len(pts), exact)
            self.Qrow[k] = {s: (one - mix) * a + mix * b for s, a, b in zip(pts, Pk, Rk)}
        self.p, self.q, self.delta = {}, {}, {}
        for k, pts in self.cells.items():
            i = k[0]
            tot = sum(self.P[s] for s in pts)
            a = {s: self.w[(i, s)] * self.P[s] / tot for s in pts}
            b = {s: self.w[(i, s)] * self.Qrow[k][s] for s in pts}
            sa, sb = sum(a.values()), sum(b.values())
            self.p[k] = {s: a[s] / sa for s in pts}
            self.q[k] = {s: b[s] / sb for s in pts}
            self.delta[k] = sum(abs(self.p[k][s] - self.q[k][s]) for s in pts) / 2

    def peer_vec(self, v, s):
        """agent-level vector of the realized peer types' entries of type vector v."""
        return [v[self.tix[(j, s[1 + j])]] for j in range(self.n)]

    def T(self, v, H):
        out = []
        for k in self.types:
            i = k[0]
            val = self.delta[k]
            for s in self.cells[k]:
                val += min(self.p[k][s], self.q[k][s]) * H(i, self.peer_vec(v, s))
            out.append(val)
        return out

    def least_root(self, H, iters=200000):
        v = [0.0] * len(self.types)
        for _ in range(iters):
            nv = self.T(v, H)
            if max(abs(a - b) for a, b in zip(nv, v)) < 1e-15:
                return nv
            v = nv
        return v

    def reply(self, law, g, z):
        rows = self.p if law == 'P' else self.q
        return [sum(rows[k][s] * g(k, s, z) for s in self.cells[k]) for k in self.types]

    def least_eq(self, law, g, start=None, iters=200000):
        z = start if start is not None else [0.0] * len(self.types)
        for _ in range(iters):
            nz = self.reply(law, g, z)
            if max(abs(a - b) for a, b in zip(nz, z)) < 1e-15:
                return nz
            z = nz
        return z


def clip(x, lo=0, hi=1):
    return max(lo, min(hi, x))


# ---------------- Part A: reply bound, exact ----------------
countA = 0
for trial in range(150):
    m = Model(exact=True)
    n = m.n
    A = [[Fr(0) if i == j else Fr(random.randint(0, 4), 8) for j in range(n)] for i in range(n)]
    for i in range(n):
        s = sum(A[i])
        if s > 1:
            A[i] = [a / s for a in A[i]]
    c = random.choice([Fr(1), Fr(3, 2), Fr(5, 4)])

    def H(i, u):
        return min(Fr(1), c * sum(A[i][j] * u[j] for j in range(n) if j != i))

    coef = {(k, s): ([Fr(random.randint(-4, 4), 4) for _ in range(n)], Fr(random.randint(0, 8), 8))
            for k in m.types for s in m.cells[k]}

    def g(k, s, z):
        sig, a = coef[(k, s)]
        i = k[0]
        u = m.peer_vec(z, s)
        return clip(a + c * sum(A[i][j] * sig[j] * u[j] for j in range(n) if j != i))

    for _ in range(5):
        x = [Fr(random.randint(0, 12), 12) for _ in m.types]
        y = [Fr(random.randint(0, 12), 12) for _ in m.types]
        bp, bq = m.reply('P', g, x), m.reply('Q', g, y)
        Tv = m.T([abs(a - b) for a, b in zip(x, y)], H)
        check("Part A reply bound", all(abs(a - b) <= t for a, b, t in zip(bp, bq, Tv)))
        countA += 1
print(("PASS " if ok else "FAIL ") + f"Part A: reply bound of (20) checked exactly on {countA} random pairs of profiles in 150 random models")


# ---------------- moduli used in Parts B and C ----------------
def phi_bad(s):
    """the modulus of the second Cartesian-support example, 0.9 s + 0.5 dist(s, 0.4 Z), capped at 1: meets neither shape."""
    s = min(s, 1.0)
    k = round(s / 0.4)
    return min(1.0, 0.9 * s + 0.5 * abs(s - 0.4 * k))


def make_H(kind, n, A):
    if kind == 'max':          # nonexpansive: H_i(v) = max_{j != i} v_j * a  (a <= 1)
        return lambda i, u: 0.95 * max(u[j] for j in range(n) if j != i)
    if kind == 'lin':          # nonexpansive: min(1, A v), row sums <= 1
        return lambda i, u: min(1.0, sum(A[i][j] * u[j] for j in range(n) if j != i))
    if kind == 'steep':        # shape 2: concave, slope 1.6 > 1
        return lambda i, u: min(1.0, 1.6 * sum(A[i][j] * u[j] for j in range(n) if j != i))
    if kind == 'bad':          # neither shape
        return lambda i, u: phi_bad(sum(A[i][j] * u[j] for j in range(n) if j != i))


def rand_A(n):
    A = [[0.0 if i == j else random.random() for j in range(n)] for i in range(n)]
    for i in range(n):
        s = sum(A[i])
        A[i] = [a / s * random.choice([0.7, 0.9, 1.0]) for a in A[i]]
    return A


# ---------------- Part B: lower estimate R/2 ----------------
countB = 0
for trial in range(120):
    m = Model(exact=False)
    A = rand_A(m.n)
    kind = random.choice(['max', 'lin', 'steep', 'bad'])
    H = make_H(kind, m.n, A)
    r = m.least_root(H)
    I = {(k, s): 1.0 if m.q[k][s] > m.p[k][s] else 0.0 for k in m.types for s in m.cells[k]}
    y = [0.5 * sum(m.p[k][s] * I[(k, s)] for s in m.cells[k]) for k in m.types]

    def g(k, s, z):
        d = [max(a - b, 0.0) for a, b in zip(z, y)]
        return 0.5 * I[(k, s)] + min(0.5, H(k[0], m.peer_vec(d, s)))

    check("Part B: y is a P equilibrium", max(abs(a - b) for a, b in zip(m.reply('P', g, y), y)) < TOL)
    zq = m.least_eq('Q', g)
    check("Part B: least Q equilibrium >= y + r/2", all(a >= b + c / 2 - TOL for a, b, c in zip(zq, y, r)))
    check("Part B: least Q equilibrium <= y + r (upper estimate)", all(a <= b + c + TOL for a, b, c in zip(zq, y, r)))
    countB += 1
print(("PASS " if ok else "FAIL ") + f"Part B: lower-estimate construction checked on {countB} random models (moduli max, lin, steep, bad)")

# ---------------- Part C: attainment with lambda < 1 ----------------
countC = {'max': 0, 'lin': 0, 'steep': 0}
bad_short = 0
bad_total = 0
for trial in range(200):
    m = Model(exact=False)
    A = rand_A(m.n)
    kind = random.choice(['max', 'lin', 'steep', 'bad'])
    H0 = make_H(kind, m.n, A)
    lam = random.choice([0.5, 0.9, 0.99])

    def H(i, u):
        return lam * H0(i, u)

    r = m.least_root(H)
    I = {(k, s): 1.0 if m.q[k][s] > m.p[k][s] else 0.0 for k in m.types for s in m.cells[k]}
    hr = {(k, s): H(k[0], m.peer_vec(r, s)) for k in m.types for s in m.cells[k]}
    Bc = {key: (1 - hr[key]) * I[key] for key in I}
    y = [sum(m.p[k][s] * Bc[(k, s)] for s in m.cells[k]) for k in m.types]

    def g(k, s, z):
        d = [max(a - b, 0.0) for a, b in zip(z, y)]
        return Bc[(k, s)] + min(hr[(k, s)], H(k[0], m.peer_vec(d, s)))

    yr = [a + b for a, b in zip(y, r)]
    zp = m.least_eq('P', g)
    zq = m.least_eq('Q', g)
    if kind == 'bad':
        bad_total += 1
        if any(a < b - 1e-7 for a, b in zip(zq, yr)):
            bad_short += 1
        continue
    check("Part C: y + r <= 1", all(v <= 1 + TOL for v in yr))
    check("Part C: y is the least P equilibrium", max(abs(a - b) for a, b in zip(zp, y)) < TOL)
    check("Part C: y + r is a Q equilibrium", max(abs(a - b) for a, b in zip(m.reply('Q', g, yr), yr)) < TOL)
    check("Part C: least Q equilibrium equals y + r", max(abs(a - b) for a, b in zip(zq, yr)) < 1e-8)
    if kind in ('max', 'lin'):
        top_p = m.least_eq('P', g, start=[1.0] * len(m.types))
        top_q = m.least_eq('Q', g, start=[1.0] * len(m.types))
        check("Part C: nonexpansive shape gives unique equilibria",
              max(abs(a - b) for a, b in zip(top_p, zp)) < 1e-8 and max(abs(a - b) for a, b in zip(top_q, zq)) < 1e-8)
    countC[kind] += 1
print(("PASS " if ok else "FAIL ") + f"Part C: construction (21) checked on {countC} random models (lambda in 0.5, 0.9, 0.99)")
print(f"   information: modulus meeting neither shape, least Q equilibrium below y + r in {bad_short} of {bad_total} models")

# lambda -> 1: r_lambda increases to r
m = Model(exact=False)
A = rand_A(m.n)
H0 = make_H('steep', m.n, A)
r1 = m.least_root(H0)
prev = None
mono = True
for lam in [0.5, 0.9, 0.99, 0.999, 0.9999]:
    rl = m.least_root(lambda i, u: lam * H0(i, u))
    if prev is not None:
        mono = mono and all(a >= b - TOL for a, b in zip(rl, prev))
    prev = rl
check("Part C: r_lambda increases in lambda", mono)
check("Part C: r_lambda -> r as lambda -> 1", max(abs(a - b) for a, b in zip(prev, r1)) < 1e-3)
print(("PASS " if ok else "FAIL ") + f"Part C: r_lambda for lambda = 0.9999 differs from r by {max(abs(a - b) for a, b in zip(prev, r1)):.2e}")


# ---------------- Part D: linear moduli, exact ----------------
def solve(Mt, b):
    n = len(b)
    X = [list(Mt[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = next(rw for rw in range(c, n) if X[rw][c] != 0)
        X[c], X[piv] = X[piv], X[c]
        for rw in range(n):
            if rw != c and X[rw][c] != 0:
                f = X[rw][c] / X[c][c]
                X[rw] = [a - f * bb for a, bb in zip(X[rw], X[c])]
    return [X[i][n] / X[i][i] for i in range(n)]


countD = 0
countD1 = 0
for trial in range(150):
    m = Model(exact=True)
    n = m.n
    stochastic = (trial % 3 == 0)
    A = [[Fr(0) if i == j else Fr(random.randint(1, 5)) for j in range(n)] for i in range(n)]
    for i in range(n):
        s = sum(A[i])
        scale = Fr(1) if stochastic else Fr(random.randint(5, 9), 10)
        A[i] = [a / s * scale for a in A[i]]
    nt = len(m.types)
    M = [[Fr(0)] * nt for _ in range(nt)]
    M0 = [[Fr(0)] * nt for _ in range(nt)]
    for a, k in enumerate(m.types):
        i = k[0]
        for s in m.cells[k]:
            for j in range(n):
                if j == i:
                    continue
                b = m.tix[(j, s[1 + j])]
                M[a][b] += A[i][j] * min(m.p[k][s], m.q[k][s])
                M0[a][b] += A[i][j] * m.p[k][s]
    dl = [m.delta[k] for k in m.types]
    if min(dl) == 0:
        continue
    r = solve([[(1 if a == b else 0) - M[a][b] for b in range(nt)] for a in range(nt)], dl)
    check("Part D: r = delta + M r", all(r[a] == dl[a] + sum(M[a][b] * r[b] for b in range(nt)) for a in range(nt)))
    check("Part D: row sums of M0 - M at most delta",
          all(sum(M0[a][b] - M[a][b] for b in range(nt)) <= dl[a] for a in range(nt)))
    nr = max(r)
    if stochastic:
        check("Part D: closed stochastic class with changed rows gives ||r|| = 1", nr == 1)
        countD1 += 1
    else:
        S = solve([[(1 if a == b else 0) - M0[a][b] for b in range(nt)] for a in range(nt)], dl)
        V = max(S)
        check("Part D: V/(1+V) <= ||r|| <= min(1, V)", V / (1 + V) <= nr <= min(1, V))
        countD += 1
print(("PASS " if ok else "FAIL ") + f"Part D: bounds of Theorem 19 checked exactly on {countD} substochastic models; ||r|| = 1 on {countD1} stochastic models")

print("RESULT: PASS" if ok else "RESULT: FAIL")
