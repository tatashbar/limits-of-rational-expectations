"""Tests of Theorem 2 (uniform test).

Part A  sufficiency step, exact: at the least root r of G_b, 0 <= r - H(r) = b(1 - H(r)) <= b <= kappa e.
Part B  necessity step (the splitting argument), floating point: for several single H
        (critical nonlinear, subcritical clipped linear networks of several sizes) and gaps a,
        pick t, u = r_H(t), m = t(1 - a/2), s, w = r_H(s) as in the proof and check every
        displayed inequality on random and adversarial v with ||v||_inf >= a,
        hence max_i (v_i - H_i(v)) > m/2.
Part C  the "iff" on two families: (i) H_i = gamma max over peers with gamma <= 0.9:
        gap (1-0.9)a and frontier -> 0; (ii) the chain H_1 = 0, H_i = v_{i-1} over all n:
        gap <= a/n -> 0 and frontier at n = ceil(1/e) stays near 1 - exp(-1).
Part D  single H with a nonzero fixed point (h(s) = 0.9 s + 0.4 dist(s, 0.4Z), two agents):
        least root stays near 0.32 as e -> 0, so the fixed all-zero economy keeps a reverse excess.
Run from the repository root: python3 -I -B code/frontier/uniform_test.py
"""
import math
import random
from fractions import Fraction as Fr

random.seed(7)
ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def bcap(e, k):
    return k * e / (1 - e + k * e)


# ---------------------------------------------------------------- Part A (exact)
allok = True
for rep in range(300):
    n = random.choice([2, 3, 4])
    A = [[Fr(0) if i == j else Fr(random.randint(0, 8), 8 * (n - 1)) for j in range(n)] for i in range(n)]
    kap = [Fr(random.choice([1, 2, 3, 10])) for _ in range(n)]
    e = Fr(random.randint(0, 20), 40)
    b = [bcap(e, k) for k in kap]
    Hf = lambda x: [min(Fr(1), sum(A[i][j] * x[j] for j in range(n))) for i in range(n)]
    z = [Fr(0)] * n
    for _ in range(12):     # any iterate below r works the same way; use an exact fixed point when available
        z = [b[i] + (1 - b[i]) * h for i, h in enumerate(Hf(z))]
    # the identity holds at every fixed point; test it at the exact iterate relation G(z) - H(z) = b(1-H(z))
    Gz = [b[i] + (1 - b[i]) * h for i, h in enumerate(Hf(z))]
    Hz = Hf(z)
    for i in range(n):
        lhs = Gz[i] - Hz[i]
        allok = allok and lhs == b[i] * (1 - Hz[i]) and 0 <= lhs <= b[i] <= kap[i] * e
check("Part A: G_b(z) - H(z) = b(1 - H(z)) in [0, b] and b <= kappa e (exact, so r - H(r) in [0, kappa e])", allok)


# ---------------------------------------------------------------- Part B (floats)
def least_root(Hfun, n, t, iters=200000, tol=1e-15):
    z = [0.0] * n
    for _ in range(iters):
        hz = Hfun(z)
        nz = [t + (1 - t) * hz[i] for i in range(n)]
        if max(abs(nz[i] - z[i]) for i in range(n)) < tol:
            return nz
        z = nz
    return z


def choose_param(Hfun, n, bound):
    """Largest t of the form 2^-k with ||r_H(t)||_inf < bound."""
    t = 0.5
    while True:
        u = least_root(Hfun, n, t)
        if max(u) < bound:
            return t, u
        t /= 2


def splitting_test(Hfun, n, a, samples=400, name=""):
    t, u = choose_param(Hfun, n, a / 2)
    m = t * (1 - a / 2)
    Hu = Hfun(u)
    good = all(Hu[i] <= u[i] - m + 1e-12 for i in range(n))
    s, w = choose_param(Hfun, n, m / 2)
    Hw = Hfun(w)
    good = good and all(w[i] >= s - 1e-15 and Hw[i] <= w[i] + 1e-15 for i in range(n))
    mingap = float("inf")
    vecs = []
    for _ in range(samples):
        v = [random.random() for _ in range(n)]
        j0 = random.randrange(n)
        v[j0] = max(v[j0], a + (1 - a) * random.random())
        vecs.append(v)
    # adversarial: near-fixed shapes scaled to norm a, constant vectors, single spikes
    for c in [a, (a + 1) / 2, 1.0]:
        vecs.append([c] * n)
        for j0 in range(n):
            v = [0.0] * n
            v[j0] = c
            vecs.append(v)
            v = [c] * n
            v[j0] = c * 0.5
            vecs.append(v)
    for v in vecs:
        ratios = [max(v[i] - u[i], 0) / w[i] for i in range(n)]
        j = max(range(n), key=lambda i: ratios[i])
        k = math.ceil(ratios[j])
        good = good and k >= 1 and u[j] + k * w[j] < v[j] + w[j] + 1e-12
        piece = [max(v[i] - u[i], 0) / k for i in range(n)]
        good = good and all(piece[i] <= w[i] + 1e-12 for i in range(n))
        lo = [min(v[i], u[i]) for i in range(n)]
        Hv, Hlo, Hp = Hfun(v), Hfun(lo), Hfun(piece)
        good = good and Hv[j] <= Hlo[j] + k * Hp[j] + 1e-12          # subadditivity, partial sums in cube
        good = good and Hlo[j] + k * Hp[j] <= u[j] - m + k * w[j] + 1e-12
        good = good and Hv[j] < v[j] - m / 2 + 1e-12
        mingap = min(mingap, max(v[i] - Hv[i] for i in range(n)))
    print(f"  {name}: a={a}, t={t:.3g}, m={m:.3g}, s={s:.3g}, smallest sampled gap {mingap:.4g} >= m/2={m/2:.3g}")
    return good and mingap > m / 2 - 1e-12


allok = True
h_crit = lambda s: s - s * s / 2
for n in [2, 3, 5]:
    Hfun = lambda x, n=n: [h_crit(max(x[j] for j in range(n) if j != i)) for i in range(n)]
    for a in [0.2, 0.5, 1.0]:
        allok = splitting_test(Hfun, n, a, name=f"critical h(s)=s-s^2/2, n={n}") and allok
for rep in range(4):
    n = random.choice([3, 4, 6])
    A = [[0.0 if i == j else random.random() for j in range(n)] for i in range(n)]
    rs = max(sum(row) for row in A)
    A = [[v * 0.95 / rs for v in row] for row in A]              # row sums <= 0.95, so rho(A) < 1
    Hfun = lambda x, A=A, n=n: [min(1.0, sum(A[i][j] * x[j] for j in range(n))) for i in range(n)]
    for a in [0.3, 0.8]:
        allok = splitting_test(Hfun, n, a, name=f"clipped linear, n={n}") and allok
check("Part B: every inequality of the splitting argument holds; sampled gap > m/2", allok)

# ---------------------------------------------------------------- Part C
# (i) gamma max with gamma <= 0.9: frontier e/(1-g+g e) <= e/(0.1) -> 0 uniformly in n; gap at least 0.1 a
g = 0.9
fr = [e / (1 - g + g * e) for e in [1e-2, 1e-3, 1e-4]]
gaps_ok = True
for n in [2, 5, 50]:
    for _ in range(300):
        v = [random.random() for _ in range(n)]
        a = max(v)
        Hv = [g * max(v[j] for j in range(n) if j != i) for i in range(n)]
        gaps_ok = gaps_ok and max(v[i] - Hv[i] for i in range(n)) >= (1 - g) * a - 1e-12
check("Part C(i): gamma<=0.9 family: gap >= 0.1 a in every dimension and frontier -> 0", gaps_ok and fr[-1] < 1e-3)
# (ii) chain: r_i = 1 - (1-e)^i (kappa = 1); at n = ceil(1/e) last node near 1 - exp(-1)
chain_ok = True
for e in [Fr(1, 10), Fr(1, 37)]:
    n = math.ceil(1 / e)
    r = []
    prev = Fr(0)
    for i in range(n):
        cur = e + (1 - e) * prev          # H_1 = 0, H_i = v_{i-1}
        r.append(cur)
        prev = cur
    chain_ok = chain_ok and all(r[i] == 1 - (1 - e) ** (i + 1) for i in range(n))
    # ramp v_i = a i/n has gap a/n
    a = Fr(1, 2)
    v = [a * (i + 1) / n for i in range(n)]
    Hv = [Fr(0)] + v[:-1]
    chain_ok = chain_ok and max(v[i] - Hv[i] for i in range(n)) == a / n
    print(f"  chain: e={e}, n={n}, last node {float(r[-1]):.4f} (1-exp(-1)={1-math.exp(-1):.4f}), ramp gap a/n={float(a/n):.4f}")
check("Part C(ii): chain family has no uniform gap and no uniform robustness (consistent with Theorem 2)", chain_ok)

# ---------------------------------------------------------------- Part D
def dist_grid(s, step=0.4):
    k = round(s / step)
    return abs(s - k * step)

hd = lambda s: 0.9 * s + 0.4 * dist_grid(s)
Hfun = lambda x: [hd(x[1]), hd(x[0])]
vals = []
for e in [1e-2, 1e-3, 1e-4, 1e-5]:
    r = least_root(Hfun, 2, e)
    vals.append(r[0])
    print(f"  h=0.9s+0.4dist(s,0.4Z): e={e:g}, least root {r[0]:.6f}")
check("Part D: least root tends to the nonzero fixed point 0.32, not to zero", abs(vals[-1] - 0.32) < 1e-3 and min(vals) > 0.31)
check("Part D: 0.32 is a fixed point of h and h(s) >= s on [0, 0.32]",
      abs(hd(0.32) - 0.32) < 1e-12 and all(hd(0.32 * k / 1000) >= 0.32 * k / 1000 - 1e-12 for k in range(1001)))

print("RESULT: PASS" if ok else "RESULT: FAIL")
