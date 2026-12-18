"""Theorem 26 (a positive cost share bounds the price displacement): numerical test with
grid dynamic programs (floating point; a test of the statement, not a proof).

With a positive cost share mu, every optimal policy on actual paths (objective quality
zero) satisfies sup_t S_t <= B e/(beta mu), B = beta[1 + L beta^2/(2(1-beta))], for all
caps e <= min(1/(4B), beta mu/(2B)) (the two smallness conditions of the proof:
2Be <= 1/2 and Be/(beta mu) <= 1/2). Six cases (beta, mu, h), each at the largest such
cap and at half of it, on a stock and action grid of step 1/2000.
Also an illustration of the necessity direction (small shares): the long-run mean stock
at a fixed prior grows towards the value at zero share as mu tends to zero.
Actions are searched on [0, 2Bq] (the proof shows that every optimal action lies there,
so the restricted Bellman operator has the same fixed point).

Run from the repository root: python3 -I -B code/remediation/cost_share_bound.py
"""
import numpy as np
# ---- grid routines (also used in the other programs of this folder) ----

def informed_good(n, beta, mu, tol=1e-14, maxit=400):
    """C(S,1) on the grid S = i/n (actions on the grid, 0 <= a <= beta suffices). Lower bound
    of the true value; error at most beta/(n(1-beta))."""
    S = np.arange(n + 1) / n
    C = -mu * S ** 2 / (2 * (1 - beta))
    kmax = int(np.floor(beta * n)) + 1
    idx0 = np.arange(n + 1)
    for it in range(maxit):
        best = np.full(n + 1, -np.inf)
        for k in range(min(kmax, n) + 1):
            a = k / n
            val = beta * a - a * a / 2 + beta * C[np.minimum(n, idx0 + k)]
            np.maximum(best, val, out=best)
        Cn = -mu * S ** 2 / 2 + best
        if np.max(np.abs(Cn - C)) < tol:
            return S, Cn
        C = Cn
    return S, C

def subjective(n, beta, mu, q, h, C1, amax, tol=1e-14, maxit=600):
    """C(S,q) on the grid S=i/n, actions k/n with k/n <= amax. Returns value and greedy policy."""
    S = np.arange(n + 1) / n
    C0 = -mu * S ** 2 / (2 * (1 - beta))
    C = C0.copy()
    kmax = int(np.ceil(amax * n))
    idx0 = np.arange(n + 1)
    for it in range(maxit):
        best = np.full(n + 1, -np.inf); arg = np.zeros(n + 1, dtype=int)
        for k in range(kmax + 1):
            a = k / n
            j = np.minimum(n, idx0 + k)
            ha = h(a)
            val = -a * a / 2 + beta * q * a + beta * (ha * (q * C1[j] + (1 - q) * C0[j]) + (1 - ha) * C[j])
            better = val > best + 1e-15
            best[better] = val[better]; arg[better] = k
        Cn = -mu * S ** 2 / 2 + best
        if np.max(np.abs(Cn - C)) < tol:
            return S, Cn, arg
        C = Cn
    return S, C, arg

def null_path_moments(n, arg, h, T=100000):
    """Under the objective law (quality zero): follow nulls; a revealing test freezes the stock.
    Returns (sup stock on nulls, E S_inf, E S_inf^2, P(reveal))."""
    i = 0; surv = 1.0; m1 = 0.0; m2 = 0.0; prev = -1; supS = 0.0
    for t in range(T):
        k = arg[i]
        if k == 0:
            break
        a = k / n
        i = min(n, i + k)
        s = i / n
        supS = max(supS, s)
        p = h(a)
        m1 += surv * p * s; m2 += surv * p * s * s
        surv *= (1 - p)
        if i == n:
            break
    s = i / n
    m1 += surv * s; m2 += surv * s * s
    return supS, m1, m2, 1 - surv
# ---- end of grid routines ----

ok = True
# Grid step 1/2000, so that the program runs in about one minute (with step 1/4000 it also
# passes and takes about three and a half minutes).
n = 2000
cases = [
    (0.5, 0.5, "a", lambda a: a, 1.0),
    (0.5, 1.0, "a", lambda a: a, 1.0),
    (0.8, 0.3, "a", lambda a: a, 1.0),
    (0.5, 0.5, "0.5 a^2", lambda a: 0.5 * a * a, 0.5),
    (0.8, 0.6, "a^1.5", lambda a: a ** 1.5, 1.0),
    (0.5, 0.5, "0 (no test)", lambda a: 0.0, 0.0),
]
for beta, mu, name, h, L in cases:
    S, C1 = informed_good(n, beta, mu)
    B = beta * (1 + L * beta ** 2 / (2 * (1 - beta)))
    emax = min(1 / (4 * B), beta * mu / (2 * B))
    for frac in [1.0, 0.5]:
        q = emax * frac
        S, C, arg = subjective(n, beta, mu, q, h, C1, amax=min(1.0, 2 * B * q))
        supS, m1, m2, prev = null_path_moments(n, arg, h)
        bound = B * q / (beta * mu)
        passed = supS <= bound + 1.0 / n
        ok &= passed
        print("%s beta=%.2f mu=%.2f h=%-12s q=e=%.4f: sup S on nulls %.4f <= B e/(beta mu) = %.4f"
              % ("PASS" if passed else "FAIL", beta, mu, name, q, supS, bound))

# necessity illustration: h(a)=a, beta=1/2, fixed prior q=0.05, shares shrinking
beta = 0.5; h = lambda a: a; q = 0.05
vals = []
for mu in [0.5, 0.1, 0.02, 0.005, 0.0]:
    S, C1 = informed_good(n, beta, mu)
    S, C, arg = subjective(n, beta, mu, q, h, C1, amax=0.2)
    supS, m1, m2, prev = null_path_moments(n, arg, h)
    vals.append(m1)
    print("necessity illustration: mu=%.3f  E S_inf = %.4f" % (mu, m1))
mono = all(vals[i] <= vals[i + 1] + 1e-9 for i in range(len(vals) - 1))
print(("PASS" if mono else "FAIL") + " the long-run mean stock rises as the share mu falls to zero")
ok &= mono
print("RESULT: PASS" if ok else "RESULT: FAIL")
