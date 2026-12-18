"""The bound that accounts for repeated transitions and the example with two models
(the worked example of the dynamic welfare bound, version 2.0 additions).

1. The coupling bound: for two stationary policies g, h with |g(s) - h(s)| <= c,
   utility with |u| <= m0 and |du/da| <= m1, and next-state laws under g and h within
   total variation delta at every state,
       (1-beta) ||W_g - W_h|| <= ((1-beta) c0 + 2 m0 beta delta)/(1 - beta + beta delta),
   c0 = min(2 m0, m1 c). Tested in exact rational arithmetic on 3000 random finite
   Markov decision problems with two policies (values from the exact linear system), and
   attained with equality on a two-state instance.
2. In the worked example (beta = 999/1000, delta = 1/1000, c = 1, m0 = 1, m1 = 1/5000):
   Delta = V(1) - V(0) = 10^6/3997 under both constant policies, the loss
   9986003/39970000 > 0.2498, the right side of the bound (about 0.9996, above the loss),
   and Pinsker's input sqrt(k/2) at k = 1/999, which is at least the one-step distance 0.001.
3. The example with two models: the second model has P(1|s) = 0.0005 + 0.997 s. Neither
   model depends on the action; at action zero the first model equals the true law; the
   second has positive Kullback-Leibler divergence from the true law at s = 0 and s = 1;
   its probabilities lie in [0.0005, 0.9975]; the density ratio of the true law with
   respect to it is at most 4 (at most 2 for the first model).
The coupling argument is that of Proposition 12.

Run from the repository root: python3 -I -B code/transitions/repeated_transition_bound.py
"""
from fractions import Fraction as F
import math
import random


def solve(A, b):
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = next(r for r in range(c, n) if M[r][c] != 0)
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def values(beta, P, r):
    n = len(r)
    A = [[(1 if i == j else 0) - beta * P[i][j] for j in range(n)] for i in range(n)]
    return solve(A, r)


ok = True


def check(cond, msg):
    global ok
    print(("PASS " if cond else "FAIL ") + msg)
    ok &= bool(cond)


# 1. random finite Markov decision problems
random.seed(20261218)
worst = F(0)
N = 3000
viol = 0
for trial in range(N):
    n = random.randint(2, 4)
    beta = F(random.randint(1, 19), 20)
    m0 = F(1)
    m1 = F(random.randint(0, 8), 4)
    acts = [F(k, 4) for k in range(5)]
    g = [random.choice(acts) for _ in range(n)]
    h = [random.choice(acts) for _ in range(n)]
    # utility u(s,a) = base(s) + slope(s) a, clipped to [-1,1]: |u| <= 1 and |du/da| <= m1
    base = [F(random.randint(-4, 4), 8) for _ in range(n)]
    slope = [F(random.randint(-4, 4), 4) * m1 / 1 if m1 else F(0) for _ in range(n)]
    slope = [max(-m1, min(m1, s)) for s in slope]

    def u(s, a):
        v = base[s] + slope[s] * a
        return max(F(-1), min(F(1), v))

    def row():
        w = [random.randint(0, 5) for _ in range(n)]
        if sum(w) == 0:
            w[0] = 1
        t = sum(w)
        return [F(x, t) for x in w]

    Pg = [row() for _ in range(n)]
    Ph = [r_[:] if random.random() < 0.3 else row() for r_ in Pg]
    Wg = values(beta, Pg, [u(s, g[s]) for s in range(n)])
    Wh = values(beta, Ph, [u(s, h[s]) for s in range(n)])
    d = max(sum(abs(a - b) for a, b in zip(Pg[s], Ph[s])) / 2 for s in range(n))
    c = max(abs(g[s] - h[s]) for s in range(n))
    c0 = min(2 * m0, m1 * c)
    bound = ((1 - beta) * c0 + 2 * m0 * beta * d) / (1 - beta + beta * d)
    lhs = (1 - beta) * max(abs(x - y) for x, y in zip(Wg, Wh))
    if lhs > bound:
        viol += 1
    if bound > 0:
        worst = max(worst, lhs / bound)
check(viol == 0, f"coupling bound holds on {N} random finite problems (largest ratio left side/bound = {float(worst):.6f})")

# equality: two states, rewards +1 and -1, kernels that differ by d at state 0, c0 = 0
beta, d = F(9, 10), F(1, 5)
Pg = [[F(1), F(0)], [F(0), F(1)]]
Ph = [[1 - d, d], [F(0), F(1)]]
Wg = values(beta, Pg, [F(1), F(-1)])
Wh = values(beta, Ph, [F(1), F(-1)])
bound = (2 * beta * d) / (1 - beta + beta * d)
check((1 - beta) * abs(Wg[0] - Wh[0]) == bound, f"bound attained with c0 = 0, m0 = 1: {(1 - beta) * abs(Wg[0] - Wh[0])} = {bound}")

# 2. the worked example
beta = F(999, 1000)


def p_true(s, a):
    return F(1, 1000) + F(997, 1000) * s + F(1, 1000) * a


def u(s, a):
    return F(3, 2) * s - F(1, 2) * s * s - F(1, 10000) * a * a


for a in (0, 1):
    P = [[1 - p_true(s, a), p_true(s, a)] for s in (0, 1)]
    V = values(beta, P, [u(0, a), u(1, a)])
    check(V[1] - V[0] == F(10**6, 3997), f"Delta = V(1) - V(0) = 10^6/3997 under the constant action {a}")
Delta = F(10**6, 3997)
loss = F(1, 1000) * beta * Delta - F(1, 10000)
check(loss == F(9986003, 39970000) and loss > F(2498, 10000), "normalized loss 9986003/39970000 > 0.2498")
d = F(1, 1000)
m0 = F(1)
m1 = F(1, 5000)
c = F(1)
c0 = min(2 * m0, m1 * c)
B = ((1 - beta) * c0 + 2 * m0 * beta * d) / (1 - beta + beta * d)
check(round(float(B), 4) == 0.9996 and B > loss,
      f"right side of the bound in the example = {B} = {float(B):.6f}, about 0.9996, above the loss {float(loss):.6f}")
k = F(1, 999)
check(math.sqrt(float(k) / 2) >= float(d),
      f"Pinsker input sqrt(k/2) = {math.sqrt(float(k) / 2):.6f} at k = 1/999 is at least the one-step distance 0.001")
vals = [u(F(i, 100), F(j, 100)) for i in range(101) for j in range(101)]
check(max(abs(v) for v in vals) <= 1 and min(vals) == F(-1, 10000), "|u| <= 1 on the grid (range [-0.0001, 1])")


# 3. the second model
def q2(s):
    return F(5, 10000) + F(997, 1000) * s


def q1(s):
    return F(1, 1000) + F(997, 1000) * s


def kl(p, q):
    return float(p) * math.log(float(p) / float(q)) + float(1 - p) * math.log(float(1 - p) / float(1 - q))


check(all(q1(s) == p_true(s, 0) for s in (F(0), F(1, 3), F(1))), "the first model equals the true law at action zero")
check(kl(p_true(0, 0), q2(0)) > 0 and kl(p_true(1, 0), q2(1)) > 0,
      "the second model has positive Kullback-Leibler divergence from the true law at s = 0 and s = 1 (action zero)")
grid = [F(i, 200) for i in range(201)]
r2 = max(max(p_true(s, a) / q2(s), (1 - p_true(s, a)) / (1 - q2(s))) for s in grid for a in (F(0), F(1)))
r1 = max(max(p_true(s, a) / q1(s), (1 - p_true(s, a)) / (1 - q1(s))) for s in grid for a in (F(0), F(1)))
check(r1 == 2 and r2 == 4, f"density ratio of the true law: at most {r1} for the first model, at most {r2} for the second "
      "(each ratio is monotone in s and linear in a, so the endpoints s, a in {0, 1} give the maxima)")
check(min(q2(s) for s in grid) == F(5, 10000) and max(q2(s) for s in grid) == F(9975, 10000),
      "the probabilities of the second model lie in [0.0005, 0.9975]")
print("RESULT: PASS" if ok else "RESULT: FAIL")
