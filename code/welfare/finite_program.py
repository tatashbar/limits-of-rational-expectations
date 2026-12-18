"""Proposition 10 (Section 16): checks of the finite program.

(1) Converse (exact): random feasible points of the program with n = 3
    agents, H_i(v) = min(1, sum_j A_ij v_j) (A >= 0, zero diagonal), are
    turned into games exactly as in the proof:
        g_i(z) = min{1, a + H_i(|z - x|), b + H_i(|z - y|)}.
    The program checks g_i(x) = a and g_i(y) = b on every atom, the modulus
    condition (1) |g_i(z) - g_i(z')| <= H_i(|z - z'|) on random profile
    pairs, that g_i ignores z_i, that x is an equilibrium under the
    subjective laws and y under the objective law (equations (11)), and
    that the welfare change of the game equals objective (12).
(2) Support sizes (floating point, linear programming): a law with many
    atoms is replaced by a basic feasible solution of the moment
    equations. The shared law has 3 moments (2 equations of (11) and the
    objective term), the P-residual 2, the Q-residual 1, so basic
    solutions have at most 4, 3 and 2 atoms.
"""
import random
from fractions import Fraction as F

import numpy as np
from scipy.optimize import linprog

rng = random.Random(1212)
ok = True
n = 3


def H(A, i, v):
    return min(F(1), sum(A[i][j] * v[j] for j in range(n)))


def absdiff(u, v):
    return [abs(a - b) for a, b in zip(u, v)]


def rf(den=20):
    return F(rng.randint(0, den), den)


def make_agent(i, x, y, h, kappa, e):
    """Random atoms (mass, a, b, w) for mu (4), nu (3), xi (2) meeting (11).

    a = x_i + (noise with Q-weighted mean zero); b = a + (shift) + (small
    noise), the shift chosen so that the P-weighted mean of b is y_i.
    Rejected unless all values lie in [0, 1] and |a - b| <= h."""
    eps = F(1, 20)
    for _ in range(200):
        def atom():
            return [rf(), (2 * rf() - 1) * eps, (2 * rf() - 1) * h / 8,
                    1 / kappa + rf() * (1 - 1 / kappa)]
        mu = [atom() for _ in range(4)]
        nu = [atom() for _ in range(3)]
        xi = [atom() for _ in range(2)]
        for grp in (mu, nu, xi):
            tot = sum(at[0] for at in grp)
            if tot == 0:
                grp[0][0] = F(1)
                tot = F(1)
            for at in grp:
                at[0] /= tot
        P = [((1 - e) * m, al, de, w) for m, al, de, w in mu] + [(e * m, al, de, w) for m, al, de, w in nu]
        Q = [((1 - e) * m, al, de, w) for m, al, de, w in mu] + [(e * m, al, de, w) for m, al, de, w in xi]
        ca = x[i] - sum(m * w * al for m, al, de, w in Q) / sum(m * w for m, al, de, w in Q)
        # a = al + ca has Q-weighted mean x_i; b = a + de + cb has P-weighted mean y_i
        cb = y[i] - sum(m * w * (al + ca + de) for m, al, de, w in P) / sum(m * w for m, al, de, w in P)
        conv = lambda grp: [(m, al + ca, al + ca + de + cb, w) for m, al, de, w in grp]
        newmu, newnu, newxi = conv(mu), conv(nu), conv(xi)
        allat = newmu + newnu + newxi
        if all(0 <= a <= 1 and 0 <= b <= 1 and abs(a - b) <= h for m, a, b, w in allat):
            return newmu, newnu, newxi
    return None


n1 = f1 = 0
for trial in range(200):
    kappa = rng.choice([F(1), F(2), F(4)])
    e = rng.choice([F(1, 10), F(1, 4), F(1, 2), F(9, 10)])
    A = [[F(0) if i == j else F(rng.randint(6, 10), 10) for j in range(n)] for i in range(n)]
    D = rng.choice([F(1, 20), F(1, 10), F(1, 5)])
    x = [F(3, 10) + rf(10) * F(2, 5) for _ in range(n)]
    y = [x[j] + rng.choice([-1, 1]) * D * (F(91, 100) + rf(10) * F(9, 100)) for j in range(n)]
    hs = [H(A, i, absdiff(x, y)) for i in range(n)]
    agents = [make_agent(i, x, y, hs[i], kappa, e) for i in range(n)]
    if any(ag is None for ag in agents):
        continue
    n1 += 1
    lam = [F(1, 3)] * 3
    good = True
    prog = F(0)
    game = F(0)
    for i, (mu, nu, xi) in enumerate(agents):
        P = [((1 - e) * m, a, b, w) for m, a, b, w in mu] + [(e * m, a, b, w) for m, a, b, w in nu]
        Q = [((1 - e) * m, a, b, w) for m, a, b, w in mu] + [(e * m, a, b, w) for m, a, b, w in xi]
        # (11)
        good &= sum(m * w * (a - x[i]) for m, a, b, w in Q) == 0
        good &= sum(m * w * (b - y[i]) for m, a, b, w in P) == 0
        # TV(P_i, Q_i) <= e (the residuals may differ arbitrarily)
        prog += lam[i] * sum(m * w * ((x[i] - a) ** 2 - (y[i] - b) ** 2) for m, a, b, w in P)

        def g(z, a, b, i=i):
            return min(F(1), a + H(A, i, absdiff(z, x)), b + H(A, i, absdiff(z, y)))
        for m, a, b, w in P + Q:
            good &= g(x, a, b) == a and g(y, a, b) == b
        # equilibrium: best responses at x under Q, at y under P
        good &= sum(m * w * g(x, a, b) for m, a, b, w in Q) / sum(m * w for m, a, b, w in Q) == x[i]
        good &= sum(m * w * g(y, a, b) for m, a, b, w in P) / sum(m * w for m, a, b, w in P) == y[i]
        game += lam[i] * sum(m * w * ((x[i] - g(x, a, b)) ** 2 - (y[i] - g(y, a, b)) ** 2)
                             for m, a, b, w in P)
        # modulus (1) and independence of own action
        for _ in range(30):
            z1 = [rf() for _ in range(n)]
            z2 = [rf() for _ in range(n)]
            z3 = list(z1)
            z3[i] = rf()
            for m, a, b, w in P + Q:
                g1, g2 = g(z1, a, b), g(z2, a, b)
                good &= 0 <= g1 <= 1 and abs(g1 - g2) <= H(A, i, absdiff(z1, z2))
                good &= g(z3, a, b) == g1
    good &= prog == game
    if not good:
        f1 += 1
print(f"(1) converse constructions checked: {n1}, failures: {f1}")
ok = ok and n1 >= 50 and f1 == 0

# (2) support reduction by basic solutions of the moment equations
nprng = np.random.default_rng(5)
f2 = 0
n2 = 0
for trial in range(300):
    K = 25
    a, b = nprng.random(K), nprng.random(K)
    w = 0.25 + 0.75 * nprng.random(K)
    xi_, yi_ = nprng.random(), nprng.random()
    mass = nprng.dirichlet(np.ones(K))
    rows = {
        "shared": [w * (a - xi_), w * (b - yi_), w * ((xi_ - a) ** 2 - (yi_ - b) ** 2)],
        "P-residual": [w * (b - yi_), w * ((xi_ - a) ** 2 - (yi_ - b) ** 2)],
        "Q-residual": [w * (a - xi_)],
    }
    limits = {"shared": 4, "P-residual": 3, "Q-residual": 2}
    for name, R in rows.items():
        Aeq = np.vstack(R + [np.ones(K)])
        beq = Aeq @ mass
        res = linprog(c=nprng.random(K), A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * K,
                      method="highs-ds")
        n2 += 1
        if res.status != 0:
            f2 += 1
            continue
        support = int(np.sum(res.x > 1e-10))
        resid = float(np.max(np.abs(Aeq @ res.x - beq)))
        if support > limits[name] or resid > 1e-9:
            f2 += 1
print(f"(2) support reductions: {n2}, failures: {f2}")
ok = ok and f2 == 0

print("RESULT: PASS" if ok else "RESULT: FAIL")
