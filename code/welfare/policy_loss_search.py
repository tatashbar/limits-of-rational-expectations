"""Theorem 11: adversarial numerical search for a violation of (13).

Floating point (scipy differential evolution); a supplement to the exact
random tests in code/welfare/welfare_random_tests.py. For fixed (e, s), one or two agents and
a three-point state space, the search maximizes
    regret - (13),  regret = perturbed loss(A) - perturbed loss(B),
over the objective law, the subjective laws (TV at most e), the targets of
two policies (perturbed and baseline targets within s of each other, all in
[0, 1]), with a penalty when policy A is not a baseline optimum
(baseline loss(A) > baseline loss(B)). A violation would be a value above
the tolerance 1e-7.
"""
import numpy as np
from scipy.optimize import differential_evolution

K = 3


def pos(x):
    return max(x, 0.0)


def bound13(e, s):
    p = min(0.5, 1 - e)
    U = p * (1 - p)
    a = pos(1 - 2 * s)
    return e * e + U - pos(a * np.sqrt(U) - s) ** 2


def simplex(v):
    v = np.abs(v) + 1e-12
    return v / v.sum()


def qlaw(P, v, e):
    """A law within TV e of P: P + e * (target law - P) mixes toward a law."""
    T = simplex(v)
    return (1 - e) * P + e * T  # TV(P, Q) = e * TV(P, T) <= e


def unpack(z, n, e, s):
    i = 0
    P = simplex(z[i:i + K]); i += K
    out = []
    for _ in range(n):
        Q = qlaw(P, z[i:i + K], e); i += K
        pols = []
        for _ in range(2):
            pert = z[i:i + K]; i += K
            off = (2 * z[i:i + K] - 1) * s; i += K
            base = np.clip(pert + off, 0, 1)
            pols.append((pert, base))
        out.append((Q, pols))
    return P, out


def objective(z, n, e, s):
    P, agents = unpack(z, n, e, s)
    lp = [0.0, 0.0]
    lq = [0.0, 0.0]
    for Q, pols in agents:
        for j, (pert, base) in enumerate(pols):
            mb = P @ base
            lp[j] += P @ (base - mb) ** 2 / n
            mP, mQ = P @ pert, Q @ pert
            lq[j] += ((mQ - mP) ** 2 + P @ (pert - mP) ** 2) / n
    regret = lq[0] - lq[1]
    penalty = 50 * pos(lp[0] - lp[1])
    return -(regret - bound13(e, s) - penalty)


worst = -1.0
rows = []
for n in (1, 2):
    dim = K + n * (K + 2 * 2 * K)
    for e in (0.05, 0.5, 0.7):
        for s in (0.0, 0.15, 0.4):
            res = differential_evolution(objective, [(0, 1)] * dim, args=(n, e, s), seed=3,
                                         maxiter=120, popsize=12, tol=1e-12, polish=True)
            gap = -res.fun
            worst = max(worst, gap)
            rows.append((n, e, s, gap))
            print(f"n={n} e={e:.2f} s={s:.2f}: max (regret - (13)) = {gap:+.3e}", flush=True)
print(f"largest value of regret - (13) found: {worst:+.3e}")
print("RESULT: PASS" if worst <= 1e-7 else "RESULT: FAIL")
