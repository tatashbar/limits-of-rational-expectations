"""Theorem 30 (Rayleigh limit under a test that is steep at zero): numerical test
(floating point; a test, not a proof).

For h(a) = eta a^p, 0 < p < 1, gamma = 1, mu > 0 and objective quality zero,
  P(S_inf >= x sqrt(q)) -> exp(-x^2/(2v)),  E S_inf/sqrt(q) -> sqrt(pi v/2),
  E S_inf^2/q -> 2v,  v = p(1-beta)D(0)/mu.
Cases beta = 1/2, mu = 2/3, (p, eta) = (1/2, 1) and (1/3, 1), q = 10^-3, 10^-4, 10^-5 (the case
(1/2, 1/2) is left out to keep the run time under two minutes; it passes as well).
The subjective problem is solved through W(S) = C(S,q) - C(S,0) (equation (27) plus the
continuation beta(1-h(a))W(S+a)) on a grid in x = S/sqrt(q), with actions on a fine
logarithmic grid and W interpolated (extended beyond the grid by W(X) X/x). The null path
is then followed from S = 0 with the action re-optimized at every step. Also checks the
second-moment bound E S_T^2 <= 2q(2 + Dmax)/mu (any continuous h) and the hazard relation
(29), sqrt(q) h(a)/a = x/v + o(1), along the path.
Pass criterion: the hazard ratio converges (|ratio - 1| decreasing in q and below 3% at
q = 10^-5), and the moments are within 3% of their limits at q = 10^-5 or strictly
approaching them. For p = 1/3 convergence is slow: the error terms of the proof include
u(q)/sqrt(q), which is bounded only by a power q^(1/(2-p) - 1/2) = q^0.1, so at these q only
the trend is visible.

Run from the repository root: python3 -I -B code/remediation/rayleigh_limit.py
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

beta, mu = 0.5, 2.0 / 3.0
m = beta * mu / (1 - beta)
Sg, C1 = informed_good(4096, beta, mu)
D = C1 - (-mu * Sg ** 2 / (2 * (1 - beta)))
Dfun = lambda s: np.interp(s, Sg, D)
D0 = D[0]
Dmax = beta ** 2 / (2 * (1 - beta))

def solve(q, p, eta, X=4.0, N=2000, NA=400, it=60):
    rq = np.sqrt(q)
    x = np.linspace(0, X, N + 1)
    S = x * rq
    A = q * np.logspace(-6, 1, NA)                    # candidate actions
    W = np.zeros(N + 1)
    def Wint(s, W):
        xx = s / rq
        out = np.interp(xx, x, W)
        return np.where(xx > X, W[-1] * X / np.maximum(xx, 1e-300), out)
    for _ in range(it):
        SS = S[:, None]; AA = A[None, :]
        h = eta * AA ** p
        val = AA * (beta * q - m * SS) + beta * q * h * Dfun(SS + AA) - (1 + m) * AA ** 2 / 2 \
              + beta * (1 - h) * Wint(SS + AA, W)
        best = np.maximum(val.max(axis=1), beta * W)
        if np.max(np.abs(best - W)) < 1e-12 * q:
            W = best; break
        W = best
    return x, W, Wint, rq

def follow(q, p, eta, x, W, Wint, rq):
    def obj(s, aa):
        hh = eta * aa ** p
        return aa * (beta * q - m * s) + beta * q * hh * Dfun(s + aa) - (1 + m) * aa ** 2 / 2 \
               + beta * (1 - hh) * Wint(s + aa, W)
    s = 0.0; surv = 1.0; m1 = 0.0; m2 = 0.0
    tail_pts = {}; checks = []
    targets = [0.1, 0.2, 0.3, 0.4]
    A = q * np.logspace(-7, 1, 3000)
    a = A[int(np.argmax(obj(s, A)))]
    while surv > 1e-10:
        # local search around the previous action (the optimal action moves slowly along the path)
        for _ in range(20):
            aa = a * np.logspace(-0.3, 0.3, 61)
            vv = obj(s, aa); k = int(np.argmax(vv))
            a = aa[k]
            if 0 < k < len(aa) - 1:
                break
        aa = np.linspace(a * 10 ** -0.01, a * 10 ** 0.01, 41)
        vv = obj(s, aa); a = aa[int(np.argmax(vv))]
        if vv.max() <= beta * Wint(np.array([s]), W)[0]:
            break                                   # zero optimal (excluded by part 1 of the proof)
        xs = s / rq
        for tx in targets:
            if tx not in tail_pts and xs >= tx:
                tail_pts[tx] = surv
        if 0.05 < xs < 0.5:
            checks.append((xs, rq * eta * a ** p / a))
        pr = eta * a ** p
        s_new = s + a
        m1 += surv * pr * s_new; m2 += surv * pr * s_new ** 2
        surv *= (1 - pr)
        s = s_new
    m1 += surv * s; m2 += surv * s * s
    return m1, m2, tail_pts, checks

ok = True
# Two cases, so that the program runs in under two minutes. The case (p, eta) = (1/2, 1/2)
# also passes (moments within about 1% of the limits at q = 1e-5) and takes about four
# more minutes; add (0.5, 0.5) to the list to run it.
CASES = [(0.5, 1.0), (1.0 / 3.0, 1.0)]
for (p, eta) in CASES:
    v = p * (1 - beta) * D0 / mu
    print("p=%.3f eta=%.2f: v = %.6f, limits sqrt(pi v/2) = %.5f, 2v = %.5f" % (p, eta, v, np.sqrt(np.pi * v / 2), 2 * v))
    rel = []
    for q in [1e-3, 1e-4, 1e-5]:
        x, W, Wint, rq = solve(q, p, eta)
        m1, m2, tails, checks = follow(q, p, eta, x, W, Wint, rq)
        r1 = m1 / rq; r2 = m2 / q
        bound_ok = m2 <= 2 * q * (2 + Dmax) / mu
        ok &= bound_ok
        tl = " ".join("P(x>=%.1f)=%.4f[%.4f]" % (t, tails.get(t, float('nan')), np.exp(-t * t / (2 * v))) for t in [0.2, 0.4])
        hz = np.median([c[1] / (c[0] / v) for c in checks]) if checks else float('nan')
        print("   q=%.0e: E S/sqrt q = %.5f, E S^2/q = %.5f, %s, median of sqrt(q)h(a)/a / (x/v) = %.4f, second-moment bound %s"
              % (q, r1, r2, tl, hz, "ok" if bound_ok else "VIOLATED"))
        rel.append((abs(r1 / np.sqrt(np.pi * v / 2) - 1), abs(r2 / (2 * v) - 1), abs(hz - 1)))
    # pass: the hazard relation (29) converges (|ratio - 1| decreasing in q, below 3% at q=1e-5), and
    # the moments are either within 3% of the limits at q=1e-5 or strictly approaching them.
    # (For p=1/3 the error terms of the proof are of order u(q)/sqrt(q) = O(q^(1/(2-p)-1/2)) = O(q^0.1),
    # so convergence is slow and only the trend can be seen at these q.)
    hz_ok = rel[2][2] < rel[1][2] < rel[0][2] and rel[2][2] < 0.03
    close = rel[-1][0] < 0.03 and rel[-1][1] < 0.03
    trend = rel[2][0] < rel[1][0] < rel[0][0] and rel[2][1] < rel[1][1] < rel[0][1]
    passed = hz_ok and (close or trend)
    ok &= passed
    print("%s p=%.3f eta=%.2f: relative errors at q=1e-5: mean %.3f, second moment %.3f, hazard ratio %.4f"
          % ("PASS" if passed else "FAIL", p, eta, rel[-1][0], rel[-1][1], rel[-1][2]))
print("RESULT: PASS" if ok else "RESULT: FAIL")
