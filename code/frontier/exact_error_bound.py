"""Tests of Theorem 1 (exact error bound) and inequality (3).

Part A  inequality (3), d(B_P(x), B_Q(y)) <= G_b(d(x,y)), exact rational arithmetic,
        random multi-type games with several states, weights in [1/kappa, 1], targets
        satisfying (1) with H_i(d) = min(1, (A d)_i), random and adversarial subjective laws.
Part B  the Step 3 construction, exact: objective reply equals G_b, subjective reply equals H,
        TV cost equals e_i, r is the least fixed point of G_b, so the forward and reverse
        excess equal ||r|| (max norm and a weighted mean).
Part C  matching with multiple equilibria (floating point, two agents, one type each):
        both excesses, Hausdorff distance <= ||r||; least-to-least and greatest-to-greatest
        <= r coordinatewise on increasing games; unrestricted pairs <= R (greatest root).
Run from the repository root: python3 -I -B code/frontier/exact_error_bound.py
"""
import itertools
import random
from fractions import Fraction as Fr

random.seed(20261218)
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def clip01(v):
    return min(Fr(1), max(Fr(0), v))


def bcap(e, k):
    return k * e / (1 - e + k * e)


def rand_fr(lo, hi, den=12):
    return lo + (hi - lo) * Fr(random.randint(0, den), den)


# ---------------------------------------------------------------- Part A
def random_game(n):
    T = [random.randint(1, 2) for _ in range(n)]          # types per agent
    K = random.randint(1, 3)                               # extra noise values
    states = [tp + (k,) for tp in itertools.product(*[range(t) for t in T]) for k in range(K)]
    A = [[Fr(0) if i == j else rand_fr(0, 1, 6) for j in range(n)] for i in range(n)]
    kappa = [Fr(random.choice([1, 1, 2, 3, 5])) for _ in range(n)]
    w = {(i, s): rand_fr(1 / kappa[i], 1) for i in range(n) for s in states}
    # target of i in state s: clip(c + sum_j alpha_j * phi_j(x_{j, t_j(s)})), |alpha_j| <= A_ij, phi 1-Lipschitz
    tgt = {}
    for i in range(n):
        for s in states:
            c = rand_fr(-1, 2)
            terms = []
            for j in range(n):
                if j == i:
                    continue
                al = A[i][j] * rand_fr(-1, 1)
                kink = rand_fr(0, 1)
                kind = random.choice(["id", "abs"])
                terms.append((j, al, kind, kink))
            tgt[(i, s)] = (c, terms)
    P = {s: Fr(random.randint(1, 9)) for s in states}
    tot = sum(P.values())
    P = {s: p / tot for s, p in P.items()}
    return dict(n=n, T=T, states=states, A=A, kappa=kappa, w=w, tgt=tgt, P=P)


def g(G, i, s, x):
    c, terms = G["tgt"][(i, s)]
    v = c
    for (j, al, kind, kink) in terms:
        u = x[j][s[j]]
        v += al * (u if kind == "id" else abs(u - kink))
    return clip01(v)


def H(G, i, d):
    return min(Fr(1), sum(G["A"][i][j] * d[j] for j in range(G["n"])))


def cond(G, law, i, t):
    sub = {s: p for s, p in law.items() if s[i] == t}
    tot = sum(sub.values())
    return {s: p / tot for s, p in sub.items()}


def reply(G, condlaw, i, x):
    num = sum(p * G["w"][(i, s)] * g(G, i, s, x) for s, p in condlaw.items())
    den = sum(p * G["w"][(i, s)] for s, p in condlaw.items())
    return num / den


def tv(p, q):
    keys = set(p) | set(q)
    return sum(abs(p.get(k, 0) - q.get(k, 0)) for k in keys) / 2


def perturb(G, Pc, e, i, x, mode):
    """A subjective conditional within TV e of Pc on the same states."""
    sts = list(Pc)
    if mode == "random":
        R = {s: Fr(random.randint(0, 9)) for s in sts}
        if sum(R.values()) == 0:
            R[sts[0]] = Fr(1)
        tot = sum(R.values())
        R = {s: v / tot for s, v in R.items()}
        lam = e
        return {s: (1 - lam) * Pc[s] + lam * R[s] for s in sts}
    # adversarial: move mass e from states with low (or high) weighted target to the extreme state
    key = lambda s: G["w"][(i, s)] * (g(G, i, s, x) - 1) if mode == "up" else -G["w"][(i, s)] * g(G, i, s, x)
    order = sorted(sts, key=key)
    Q = dict(Pc)
    budget = e
    top = order[-1]
    for s in order[:-1]:
        mv = min(budget, Q[s])
        Q[s] -= mv
        Q[top] += mv
        budget -= mv
        if budget == 0:
            break
    return Q


def rand_profile(G):
    return [[rand_fr(0, 1, 10) for _ in range(G["T"][i])] for i in range(G["n"])]


def dvec(G, x, y):
    return [max(abs(x[i][t] - y[i][t]) for t in range(G["T"][i])) for i in range(G["n"])]


trials = 0
viol = 0
max_ratio = Fr(0)
for rep in range(400):
    n = random.choice([2, 2, 3])
    G = random_game(n)
    e = [random.choice([Fr(0), Fr(1, 20), Fr(1, 5), Fr(1, 2), Fr(1)]) for _ in range(n)]
    for _ in range(3):
        x, y = rand_profile(G), rand_profile(G)
        if random.random() < 0.3:
            y = [list(r) for r in x]
        d = dvec(G, x, y)
        for mode in ["random", "up", "down"]:
            lhs = []
            for i in range(n):
                worst = Fr(0)
                for t in range(G["T"][i]):
                    Pc = cond(G, G["P"], i, t)
                    Qc = perturb(G, Pc, e[i], i, y, mode)
                    assert tv(Pc, Qc) <= e[i]
                    worst = max(worst, abs(reply(G, Pc, i, x) - reply(G, Qc, i, y)))
                lhs.append(worst)
            for i in range(n):
                b = bcap(e[i], G["kappa"][i])
                rhs = b + (1 - b) * H(G, i, d)
                trials += 1
                if lhs[i] > rhs:
                    viol += 1
                if rhs > 0:
                    max_ratio = max(max_ratio, lhs[i] / rhs)
print(f"Part A: {trials} exact comparisons, violations {viol}, largest ratio lhs/rhs {float(max_ratio):.4f}")
check("Part A: inequality (3) holds in every exact random and adversarial test", viol == 0)

# tightness of Step 1: one state with weight 1/kappa and target 0 vs one with weight 1 and target 1
for kappa in [Fr(1), Fr(2), Fr(7)]:
    for e in [Fr(1, 10), Fr(1, 2), Fr(1)]:
        # P: all mass on state a (w=1/kappa, target 0); Q: mass e moved to state b (w=1, target 1)
        num = e * 1
        den = (1 - e) / kappa + e
        check(f"Step 1 tight at kappa={kappa}, e={e}: reply difference equals b",
              num / den == bcap(e, kappa))

# ---------------------------------------------------------------- Part B
def least_root_linear(A, b):
    """Least fixed point of b + (1-b) min(1, A z), exact when the unclipped solution has A r <= 1."""
    n = len(b)
    # solve (I - diag(1-b) A) r = b exactly by Gauss-Jordan elimination over the rationals
    M = [[(Fr(1) if i == j else Fr(0)) - (1 - b[i]) * A[i][j] for j in range(n)] + [b[i]] for i in range(n)]
    for c in range(n):
        p = next(k for k in range(c, n) if M[k][c] != 0)
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        M[c] = [v / piv for v in M[c]]
        for k in range(n):
            if k != c and M[k][c] != 0:
                f = M[k][c]
                M[k] = [a - f * bb for a, bb in zip(M[k], M[c])]
    return [M[i][n] for i in range(n)]


def construction_check(A, kappa, e):
    n = len(A)
    b = [bcap(e[i], kappa[i]) for i in range(n)]
    r = least_root_linear(A, b)
    Ar = [sum(A[i][j] * r[j] for j in range(n)) for i in range(n)]
    if not (all(0 <= v <= 1 for v in r) and all(v <= 1 for v in Ar)):
        return None
    Hf = lambda i, x: min(Fr(1), sum(A[i][j] * x[j] for j in range(n)))
    G = lambda x: [b[i] + (1 - b[i]) * Hf(i, x) for i in range(n)]
    good = G(r) == r
    # iteration from zero stays below r and approaches it (least fixed point)
    z = [Fr(0)] * n
    for _ in range(25):
        nz = G(z)
        good = good and all(z[i] <= nz[i] <= r[i] for i in range(n))   # increasing, below r (exact)
        z = nz
    zf = [0.0] * n
    bf = [float(v) for v in b]
    Af = [[float(v) for v in row] for row in A]
    for _ in range(3000):
        zf = [bf[i] + (1 - bf[i]) * min(1.0, sum(Af[i][j] * zf[j] for j in range(n))) for i in range(n)]
    good = good and max(abs(float(r[i]) - zf[i]) for i in range(n)) < 1e-9   # limit is r
    # explicit game: bit_i in {0,1}; on 0: (target H_i(x), weight 1/kappa_i); on 1: (1, 1)
    for _ in range(5):
        x = [rand_fr(0, 1, 10) for _ in range(n)]
        for i in range(n):
            pP = {0: 1 - e[i], 1: e[i]}         # objective marginal of own bit
            pQ = {0: Fr(1), 1: Fr(0)}           # subjective: own bit probability set to zero
            tg = {0: Hf(i, x), 1: Fr(1)}
            wt = {0: 1 / kappa[i], 1: Fr(1)}
            BP = sum(pP[k] * wt[k] * tg[k] for k in (0, 1)) / sum(pP[k] * wt[k] for k in (0, 1))
            BQ = sum(pQ[k] * wt[k] * tg[k] for k in (0, 1)) / sum(pQ[k] * wt[k] for k in (0, 1))
            good = good and BP == G(x)[i] and BQ == Hf(i, x)
            good = good and (abs(pP[0] - pQ[0]) + abs(pP[1] - pQ[1])) / 2 == e[i]
            # condition (1) for the bit-0 target, against a second profile
            y = [rand_fr(0, 1, 10) for _ in range(n)]
            dd = [abs(x[j] - y[j]) for j in range(n)]
            good = good and abs(Hf(i, x) - Hf(i, y)) <= Hf(i, dd)
    # forward excess: 0 in X(Q); every P-equilibrium >= r; r in X(P) => distance exactly ||r||
    lam = [Fr(1, n)] * n
    return good, max(r), sum(l * v for l, v in zip(lam, r))


cnt = 0
allgood = True
for rep in range(200):
    n = random.choice([2, 3, 4])
    A = [[Fr(0) if i == j else rand_fr(0, Fr(1, n - 1) * Fr(9, 10), 8) for j in range(n)] for i in range(n)]
    kappa = [Fr(random.choice([1, 2, 4])) for _ in range(n)]
    e = [random.choice([Fr(0), Fr(1, 100), Fr(1, 10), Fr(1, 4)]) for _ in range(n)]
    res = construction_check(A, kappa, e)
    if res is None:
        continue
    cnt += 1
    allgood = allgood and res[0]
check(f"Part B: Step 3 construction exact in {cnt} random linear classes (reply = G_b, Q-reply = H, TV = e_i, r least root)",
      allgood and cnt > 100)

# ---------------------------------------------------------------- Part C (floating point)
def sawtooth(params):
    """Random 1-Lipschitz piecewise linear map [0,1] -> R, optionally nondecreasing."""
    knots, slopes = params
    def f(u):
        v, prev = 0.0, 0.0
        for k, sl in zip(knots + [1.0], slopes):
            seg = min(u, k) - prev
            if seg <= 0:
                break
            v += sl * seg
            prev = k
        return v
    return f


def make_game2(increasing):
    S = random.randint(2, 5)
    # modulus H_i(d) = min(1, gam_i d_j); gam_i > 1 allows several equilibria
    gam = [random.choice([0.5, 0.95, 1.0, 1.5, 2.0, 3.0]) for _ in range(2)]
    kappa = [random.choice([1.0, 2.0, 4.0]) for _ in range(2)]
    w = [[random.uniform(1 / kappa[i], 1) for _ in range(S)] for i in range(2)]
    tg = []
    for i in range(2):
        # one steep base shape per agent shared by all states, so that replies stay steep
        m = random.randint(1, 4)
        knots = sorted(random.random() for _ in range(m - 1))
        slopes = [random.choice([0.9, 1.0]) * (1 if increasing else random.choice([-1, 1])) for _ in range(m)]
        c0 = random.uniform(-0.5, 0.5)
        row = []
        for s in range(S):
            sc = random.uniform(0.85, 1.0)
            kn = knots
            sl = [sc * v for v in slopes]
            f = sawtooth((kn, sl))
            c = c0 + random.uniform(-0.15, 0.15)
            row.append((c, f))
        tg.append(row)
    return S, gam, kappa, w, tg


def targ(game, i, s, u):
    S, gam, kappa, w, tg = game
    c, f = tg[i][s]
    return min(1.0, max(0.0, c + gam[i] * f(u)))


def br(game, law, i, u):
    S, gam, kappa, w, tg = game
    num = sum(law[s] * w[i][s] * targ(game, i, s, u) for s in range(S))
    den = sum(law[s] * w[i][s] for s in range(S))
    return num / den


def equilibria(game, laws):
    """All (x1,x2) with x1 = B1(x2), x2 = B2(x1): roots of B1(B2(x1)) - x1 on [0,1]."""
    N = 4000
    phi = lambda a: br(game, laws[0], 0, br(game, laws[1], 1, a)) - a
    xs = [k / N for k in range(N + 1)]
    vals = [phi(a) for a in xs]
    roots = []
    for k in range(N):
        a, b = xs[k], xs[k + 1]
        fa, fb = vals[k], vals[k + 1]
        if fa == 0:
            roots.append(a)
        elif fa * fb < 0:
            for _ in range(60):
                m = (a + b) / 2
                fm = phi(m)
                if fa * fm <= 0:
                    b, fb = m, fm
                else:
                    a, fa = m, fm
            roots.append((a + b) / 2)
    if vals[-1] == 0:
        roots.append(1.0)
    return [(a, br(game, laws[1], 1, a)) for a in roots]


def tv_shift(P, e):
    """Random law within TV e of P."""
    S = len(P)
    R = [random.random() ** 3 for _ in range(S)]
    t = sum(R)
    R = [v / t for v in R]
    return [(1 - e) * p + e * r for p, r in zip(P, R)]


def roots_G(b, gam, start):
    z = list(start)
    for _ in range(200000):
        nz = [b[0] + (1 - b[0]) * min(1.0, gam[0] * z[1]), b[1] + (1 - b[1]) * min(1.0, gam[1] * z[0])]
        if max(abs(nz[0] - z[0]), abs(nz[1] - z[1])) < 1e-15:
            return nz
        z = nz
    return z


dmax = lambda p, q: max(abs(p[0] - q[0]), abs(p[1] - q[1]))
tol = 2e-6
bad = 0
cases = 0
multi = 0
sel_bad = 0
pair_bad = 0
worst_ratio = 0.0
for rep in range(600):
    inc = rep % 2 == 0
    game = make_game2(inc)
    S, gam, kappa, w, tg = game
    P = [random.random() for _ in range(S)]
    t = sum(P)
    P = [p / t for p in P]
    e = [random.choice([0.01, 0.05, 0.2]) for _ in range(2)]
    Q = [tv_shift(P, e[0]), tv_shift(P, e[1])]
    XP = equilibria(game, [P, P])
    XQ = equilibria(game, Q)
    if not XP or not XQ:
        continue
    cases += 1
    if len(XP) > 1 or len(XQ) > 1:
        multi += 1
    b = [bcap(e[i], kappa[i]) for i in range(2)]
    r = roots_G(b, gam, [0.0, 0.0])
    R = roots_G(b, gam, [1.0, 1.0])
    fwd = max(min(dmax(x, y) for y in XP) for x in XQ)
    rev = max(min(dmax(x, y) for y in XQ) for x in XP)
    worst_ratio = max(worst_ratio, max(fwd, rev) / max(r))
    # coordinatewise matching: every equilibrium has a match with |.|_i <= r_i
    for A_, B_ in [(XQ, XP), (XP, XQ)]:
        for x in A_:
            if not any(abs(x[0] - y[0]) <= r[0] + tol and abs(x[1] - y[1]) <= r[1] + tol for y in B_):
                bad += 1
    for x in XQ:
        for y in XP:
            if abs(x[0] - y[0]) > R[0] + tol or abs(x[1] - y[1]) > R[1] + tol:
                pair_bad += 1
    if inc:
        lo = lambda X: min(X)
        hi = lambda X: max(X)
        for sel in (lo, hi):
            a, c = sel(XP), sel(XQ)
            if abs(a[0] - c[0]) > r[0] + tol or abs(a[1] - c[1]) > r[1] + tol:
                sel_bad += 1
print(f"Part C: {cases} games ({multi} with several equilibria under some law); "
      f"largest excess/||r|| = {worst_ratio:.4f}")
check("Part C: every equilibrium of either law has a match within r coordinatewise", bad == 0 and cases > 500)
check("Part C: least-to-least and greatest-to-greatest within r on increasing games", sel_bad == 0)
check("Part C: unrestricted pairs within R (greatest root)", pair_bad == 0)
check("Part C: games with several equilibria were included", multi >= 40)

print("RESULT: PASS" if ok else "RESULT: FAIL")
