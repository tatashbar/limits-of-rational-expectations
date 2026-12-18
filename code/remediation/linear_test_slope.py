"""Theorem 28 (slope of the price displacement under a test with a finite initial slope):
numerical test with grid dynamic programs (floating point; a test, not a proof).

For h continuous, h(0) = 0 and lambda = lim h(a)/a finite,
  E_P S_inf = q (1-beta)/mu [1 + lambda D(0)] + o(q),
  P(some test reveals quality) = lambda q (1-beta)/mu [1 + lambda D(0)] + o(q).
Case beta = 1/2, mu = 2/3, h(a) = a, a(1+a)/2, a/(1+5a), q = 10^-2, 10^-3, 10^-4.
The recursion for W(S) = C(S,q) - C(S,0) is equation (27) plus the continuation
beta(1-h(a))W(S+a) (no clipping at the small stocks involved). W = 0 at and above the
threshold H of the proof, so the grid on [0, 4q] (or [0, 1.2q] for the fine grid) with
W = 0 beyond is exact up to grid error. D(S) = C(S,1) - C(S,0) comes from a grid program
for the informed good state (n = 4096, error at most beta/(n(1-beta))).
Pass criterion: at q = 10^-4 on the fine grid (step q/2000) the slope differs from the
predicted one by less than 10^-3.

Run from the repository root: python3 -I -B code/remediation/linear_test_slope.py
"""
import numpy as np

def informed_good(n, beta, mu, tol=1e-14, maxit=400):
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

def W_problem(q, beta, mu, h, Dfun, M=400, K=4.0, maxit=500):
    m = beta * mu / (1 - beta)
    N = int(K * M)
    dx = q / M
    S = np.arange(N + 1) * dx
    W = np.zeros(N + 1)
    idx0 = np.arange(N + 1)
    kmax = N
    for it in range(maxit):
        best = np.zeros(N + 1); arg = np.zeros(N + 1, dtype=int)     # a = 0 gives beta W(S)(1-h(0))
        best = beta * W.copy()
        for k in range(1, kmax + 1):
            a = k * dx
            j = idx0 + k
            inside = j <= N
            Wn = np.where(inside, W[np.minimum(j, N)], 0.0)
            ha = h(a)
            val = a * (beta * q - m * S) + beta * q * ha * Dfun(S + a) - (1 + m) * a * a / 2 + beta * (1 - ha) * Wn
            better = val > best + 1e-18
            best[better] = val[better]; arg[better] = k
        if np.max(np.abs(best - W)) < 1e-17:
            W = best; break
        W = best
    return S, W, arg, dx

def path_stats(arg, dx, h, N):
    i = 0; surv = 1.0; m1 = 0.0; haz = 0.0
    while True:
        k = arg[i] if i <= N else 0
        if k == 0:
            break
        a = k * dx
        i = i + k
        p = h(a); haz += p
        m1 += surv * p * i * dx
        surv *= (1 - p)
    m1 += surv * i * dx
    return m1, 1 - surv, i * dx

ok = True
beta, mu = 0.5, 2.0 / 3.0
Sg, C1 = informed_good(4096, beta, mu)
D = C1 - (-mu * Sg ** 2 / (2 * (1 - beta)))
Dfun = lambda x: np.interp(x, Sg, D)
D0 = D[0]
print("D(0) from the informed grid program (n=4096): %.6f (certified bracket: [0.099507, 0.100484])" % D0)
for name, h, lam in [("a", lambda a: a, 1.0), ("a(1+a)/2", lambda a: 0.5 * a * (1 + a), 0.5),
                     ("a/(1+5a)", lambda a: a / (1 + 5 * a), 1.0)]:
    coef = (1 - beta) / mu * (1 + lam * D0)
    print("h(a) = %s, lambda = %.2f: predicted slope (1-beta)/mu (1+lambda D(0)) = %.5f" % (name, lam, coef))
    errs = []
    for q in [1e-2, 1e-3, 1e-4]:
        S, W, arg, dx = W_problem(q, beta, mu, h, Dfun)
        m1, prev, s = path_stats(arg, dx, h, len(S) - 1)
        errs.append(abs(m1 / q - coef))
        print("   q=%.0e: E S_inf/q = %.5f, null limit s/q = %.5f, P(reveal)/q = %.5f (predicted %.5f)"
              % (q, m1 / q, s / q, prev / q, lam * coef))
    # finer action/stock grid at q=1e-4 (step q/2000; the stopping point lies on the grid, so the
    # remaining gap at step q/400 is of the order of the grid step 0.0025 q)
    q = 1e-4
    S, W, arg, dx = W_problem(q, beta, mu, h, Dfun, M=2000, K=1.2)
    m1, prev, s = path_stats(arg, dx, h, len(S) - 1)
    errs.append(abs(m1 / q - coef))
    print("   q=1e-04, grid q/2000: E S_inf/q = %.5f, s/q = %.5f, P(reveal)/q = %.5f" % (m1 / q, s / q, prev / q))
    passed = errs[-1] < 1e-3 and errs[-1] <= errs[0] + 1e-9
    ok &= passed
    print("%s h(a) = %s: error at q=1e-4 (fine grid) %.2e" % ("PASS" if passed else "FAIL", name, errs[-1]))
print("RESULT: PASS" if ok else "RESULT: FAIL")
