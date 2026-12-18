"""Checks for Section 13 (Proposition 7): Bayesian tests and self-confirmation.

1. Pathwise coupling: with the same uniforms, actual deviations x_t and posteriors
   m_t stay below the random bound (8) (R_t, M_t), for random games whose
   zero-bit targets satisfy |g(x) - g(y)| <= H(d(x,y)), H_i(d) = gamma_i max_{j != i} d_j,
   g(0) = 0, and nonincreasing test probabilities h_i.  Exact rationals.
2. Attainment: zero-bit target H_i, one-bit target 1, prior delta_i gives (8) exactly.
3. Closed-form example: delta = 1/8, H_i(x) = min(2 x_j, 1), h(x) = (1-x)/2:
   no-test path 0, 1/8, 11/32, 93/128, 1 and nonrevelation probability 85527/524288.
"""
from fractions import Fraction as Fr
import random

random.seed(10)
ok = True


def rnd(den=10):
    return Fr(random.randint(0, den), den)


comparisons = 0
for trial in range(300):
    n = random.choice([2, 3])
    gam = [rnd() for _ in range(n)]
    delta = [rnd() * Fr(9, 10) for _ in range(n)]
    prior = [d * rnd() for d in delta]           # q_i0 <= delta_i
    # zero-bit target: g_i0(x) = sum_j beta_ij x_j with beta >= 0, sum beta_ij <= gamma_i
    beta = []
    for i in range(n):
        row = [Fr(0)] * n
        rest = gam[i]
        for j in range(n):
            if j != i:
                row[j] = rest * rnd(4)
                rest -= row[j]
        beta.append(row)
    # one-bit target: any value in [0,1] Lipschitz in x (here alpha + small slope)
    one = [(rnd() * Fr(1, 2), gam[i] * rnd() * Fr(1, 2)) for i in range(n)]
    # test probability: nonincreasing in every coordinate
    hc = [(rnd(), rnd()) for _ in range(n)]

    def h(i, x):
        c0, c1 = hc[i]
        return c0 * (1 - c1 * sum(x) / n)

    x = [Fr(0)] * n
    m = list(prior)
    R = [Fr(0)] * n
    M = list(delta)
    for t in range(12):
        U = [Fr(random.randint(0, 1000), 1000) for _ in range(n)]
        g0 = [sum(beta[i][j] * x[j] for j in range(n)) for i in range(n)]
        g1 = [one[i][0] + one[i][1] * x[(i + 1) % n] for i in range(n)]
        xn = [m[i] * g1[i] + (1 - m[i]) * g0[i] for i in range(n)]
        mn = [m[i] if U[i] > h(i, x) else Fr(0) for i in range(n)]
        HR = [gam[i] * max(R[j] for j in range(n) if j != i) for i in range(n)]
        Rn = [M[i] + (1 - M[i]) * HR[i] for i in range(n)]
        Mn = [M[i] if U[i] > h(i, R) else Fr(0) for i in range(n)]
        x, m, R, M = xn, mn, Rn, Mn
        for i in range(n):
            comparisons += 1
            if x[i] > R[i] or m[i] > M[i]:
                ok = False
                print("coupling fails", trial, t, i)
print(f"[1] pathwise coupling x_t <= R_t, m_t <= M_t holds in {comparisons} exact comparisons")

# ---------- 2. attainment -----------------------------------------------------
for trial in range(100):
    n = 3
    gam = [rnd() for _ in range(n)]
    delta = [rnd() * Fr(9, 10) for _ in range(n)]
    hc = [(rnd(), rnd()) for _ in range(n)]
    h = lambda i, x: hc[i][0] * (1 - hc[i][1] * sum(x) / n)
    Hf = lambda v: [gam[i] * max(v[j] for j in range(n) if j != i) for i in range(n)]
    x, m, R, M = [Fr(0)] * n, list(delta), [Fr(0)] * n, list(delta)
    for t in range(10):
        U = [Fr(random.randint(0, 1000), 1000) for _ in range(n)]
        Hx, HR = Hf(x), Hf(R)
        xn = [m[i] * 1 + (1 - m[i]) * Hx[i] for i in range(n)]
        mn = [m[i] if U[i] > h(i, x) else Fr(0) for i in range(n)]
        Rn = [M[i] + (1 - M[i]) * HR[i] for i in range(n)]
        Mn = [M[i] if U[i] > h(i, R) else Fr(0) for i in range(n)]
        x, m, R, M = xn, mn, Rn, Mn
        if x != R or m != M:
            ok = False
print("[2] the zero-bit/one-bit construction with prior delta attains (8) pathwise")

# ---------- 3. closed-form example ---------------------------------------------
d = Fr(1, 8)
z = [Fr(0)]
for k in range(8):
    z.append(d + (1 - d) * min(2 * z[-1], Fr(1)))
print("[3] no-test path:", [str(v) for v in z[:6]])
if z[:5] != [Fr(0), Fr(1, 8), Fr(11, 32), Fr(93, 128), Fr(1)] or any(v != 1 for v in z[4:]):
    ok = False
prob = Fr(1)
for k in range(len(z)):
    prob *= 1 - (1 - z[k]) / 2
print(f"    probability of permanent nonrevelation = {prob}")
if prob != Fr(85527, 524288):
    ok = False

print("RESULT: PASS" if ok else "RESULT: FAIL")
