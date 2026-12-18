"""Worked example of the dynamic welfare bound (end of Section 18) and its comparison
with the welfare bound of Ghosh (2025, Theorem 5, eq. (17) of version 2 of the preprint)
in Section 23, exact where the number is rational.

One decision maker, states and actions s, a in [0,1], discount beta = 999/1000,
utility u(s,a) = 3/2 s - 1/2 s^2 - a^2/10000, next state in {0,1}.
True probability of next state 1: 1/1000 + 997/1000 s + 1/1000 a; the subjective
model omits the term a/1000. The program evaluates the two stationary policies
a = 1 (true optimum) and a = 0 (subjective optimum) exactly under the true law
and recomputes the printed numbers: Delta = V(1) - V(0) = 10^6/3997, the normalized
loss 9986003/39970000 > 0.2498, and D = beta eta/(1 - beta + beta eta) = 999/1999
at eta = 1/1000.

Part 2 (Section 23) checks the hypotheses used in the comparison (probabilities in
[0.001, 0.999], joint strict concavity, m0 = 1, m1 = 0.0002, c = 1, the subjective
optimum and the coincidence of the two laws at action zero), the Bernoulli divergence
bound and k* = 1/999 in both directions (exact), the supremum over states of the
one-step divergence in both directions (50-digit arithmetic on a grid), the right side
of (17) multiplied by 1 - beta with and without the square root (50 digits, with exact
rational upper bounds), the divergences between the laws of the state t periods ahead
under the two policies (exact closed form, checked against the recursion) and their
limit (1/3) ln 2, and the right side at that limit.

Run from the repository root: python3 -I -B code/transitions/worked_example.py
"""
from fractions import Fraction as Fr
import mpmath as mp
import sympy as sp

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


beta = Fr(999, 1000)
c_s, c_a = Fr(997, 1000), Fr(1, 1000)

D = Fr(1) / (1 - c_s * beta)
check("V(1) - V(0) = 1/(1 - 0.997 beta) = 10^6/3997", D == Fr(10**6, 3997))

slope_at_1 = beta * c_a * D - Fr(2, 10000)
check("true optimum at a = 1: derivative of 0.001 beta (V(1)-V(0)) a - 0.0001 a^2 at a = 1 is positive",
      slope_at_1 > 0)

# total variation between the true and subjective next-state laws: 0.001 a <= 0.001
check("one-step total variation at most 1/1000 for every a in [0,1]", c_a * 1 <= Fr(1, 1000))


def values(a):
    a = Fr(a)
    p0 = Fr(1, 1000) + c_a * a
    p1 = Fr(1, 1000) + c_s + c_a * a
    u0 = -a * a / 10000
    u1 = Fr(3, 2) - Fr(1, 2) - a * a / 10000
    V0, V1 = sp.symbols("V0 V1")
    sol = sp.solve([sp.Eq(V0, u0 + beta * (V0 + p0 * (V1 - V0))),
                    sp.Eq(V1, u1 + beta * (V0 + p1 * (V1 - V0)))], [V0, V1])
    return sp.Rational(sol[V0]), sp.Rational(sol[V1])


V0a1, V1a1 = values(1)
V0a0, V1a0 = values(0)
check("V(1) - V(0) is the same under a = 1 and a = 0", V1a1 - V0a1 == sp.Rational(D) and V1a0 - V0a0 == sp.Rational(D))
gap0 = V0a1 - V0a0
gap1 = V1a1 - V1a0
s = sp.symbols("s")
Ds = sp.Rational(D)


def gen(a, V0):
    return (sp.Rational(3, 2) * s - s**2 / 2 - sp.Rational(a * a, 10000)
            + sp.Rational(beta) * (V0 + (sp.Rational(1, 1000) + sp.Rational(c_s) * s
                                         + sp.Rational(c_a) * a) * Ds))


gen_gap = sp.simplify(gen(1, V0a1) - gen(0, V0a0))
check("the loss is the same at s = 0, s = 1 and a generic s", gap0 == gap1 == gen_gap)
norm_gap = sp.Rational(1 - beta) * gap0
print("normalized loss (1 - beta) x gap =", norm_gap, "=", float(norm_gap))
check("normalized loss = 9986003/39970000", norm_gap == sp.Rational(9986003, 39970000))
check("normalized loss = 0.001 beta (V(1)-V(0)) - 0.0001",
      norm_gap == sp.Rational(Fr(1, 1000) * beta * D - Fr(1, 10000)))
check("normalized loss > 0.2498", norm_gap > sp.Rational(2498, 10000))
eta = Fr(1, 1000)
Dbound = beta * eta / (1 - beta + beta * eta)
print("D at eta = 1/1000, beta = 999/1000:", Dbound, "=", float(Dbound))
check("D = 999/1999", Dbound == Fr(999, 1999))

print()
print("Part 2: comparison with the welfare bound of Section 23")
mp.mp.dps = 50
a_ = sp.symbols("a")
u = sp.Rational(3, 2) * s - s**2 / 2 - a_**2 / 10000
p_true = sp.Rational(1, 1000) + sp.Rational(997, 1000) * s + sp.Rational(1, 1000) * a_
p_subj = sp.Rational(1, 1000) + sp.Rational(997, 1000) * s
corners = [(x, y) for x in (0, 1) for y in (0, 1)]
pt = [p_true.subs({s: x, a_: y}) for x, y in corners]
check("true probabilities (linear in s, a) lie in [0.001, 0.999], with both ends attained",
      min(pt) == sp.Rational(1, 1000) and max(pt) == sp.Rational(999, 1000))
ps = [p_subj.subs(s, x) for x in (0, 1)]
check("subjective probabilities lie in [0.001, 0.998]",
      min(ps) == sp.Rational(1, 1000) and max(ps) == sp.Rational(998, 1000))
Hs = sp.hessian(u, (s, a_))
print("Hessian of u:", Hs)
check("u is jointly strictly concave (Hessian diag(-1, -1/5000), negative definite)",
      Hs == sp.Matrix([[-1, 0], [0, -sp.Rational(1, 5000)]]))
# 3/2 s - s^2/2 is increasing on [0,1] (derivative 3/2 - s > 0), from 0 to 1; a^2/10000 in [0, 1/10000]
check("sup |u| on [0,1]^2 is m0 = 1 (u ranges over [-1/10000, 1])",
      sp.diff(u, s).subs(s, 1) > 0 and u.subs({s: 1, a_: 0}) == 1 and u.subs({s: 0, a_: 1}) == -sp.Rational(1, 10000))
check("sup |du/da| on [0,1]^2 is m1 = 1/5000 = 0.0002",
      sp.diff(u, a_) == -a_ / 5000 and abs(sp.diff(u, a_).subs(a_, 1)) == sp.Rational(1, 5000))
check("subjective objective: transitions do not depend on a, so -a^2/10000 is maximized at a = 0",
      sp.diff(p_subj, a_) == 0 and sp.diff(-a_**2 / 10000, a_).subs(a_, 0) == 0)
check("at action zero the subjective law coincides with the true law", sp.simplify(p_true.subs(a_, 0) - p_subj) == 0)
c_pol = 1 - 0
check("policies g = 1 and g = 0 at every state: c = 1", c_pol == 1)

# Bernoulli divergence bound from log x <= x - 1:
# KL(p||q) <= sum p_i^2/q_i - 1 = (p - q)^2/(q(1 - q))
pp, qq = sp.symbols("p q", positive=True)
check("for Bernoulli laws, sum p_i^2/q_i - 1 = (p - q)^2/(q(1 - q))",
      sp.simplify(pp**2 / qq + (1 - pp)**2 / (1 - qq) - 1 - (pp - qq)**2 / (qq * (1 - qq))) == 0)
# the two laws at the same state differ by 1/1000 in P(next = 1); q(1 - q) is concave in q,
# so its minimum over an interval is at an end point
q_ranges = {"KL(law under a=0 || law under a=1)": (Fr(2, 1000), Fr(999, 1000)),
            "KL(law under a=1 || law under a=0)": (Fr(1, 1000), Fr(998, 1000))}
kbounds = []
for name, (lo, hi) in q_ranges.items():
    mn = min(lo * (1 - lo), hi * (1 - hi))
    kb = Fr(1, 10**6) / mn
    kbounds.append(kb)
    print(name, ": min q(1-q) =", mn, "; bound (p-q)^2/(q(1-q)) <=", kb)
kstar = Fr(1, 999)
check("Bernoulli bound gives k* = 1/999 in both directions", all(kb == kstar for kb in kbounds))


def kl(p, q):
    return p * mp.log(p / q) + (1 - p) * mp.log((1 - p) / (1 - q))


grid = [mp.mpf(i) / 2000 for i in range(2001)]
d01 = [kl(mp.mpf(1) / 1000 + mp.mpf(997) / 1000 * x, mp.mpf(2) / 1000 + mp.mpf(997) / 1000 * x) for x in grid]
d10 = [kl(mp.mpf(2) / 1000 + mp.mpf(997) / 1000 * x, mp.mpf(1) / 1000 + mp.mpf(997) / 1000 * x) for x in grid]
sup01, sup10 = max(d01), max(d10)
print("sup over 2001 grid states of the one-step divergence, a=0 w.r.t. a=1:", mp.nstr(sup01, 12),
      "; a=1 w.r.t. a=0:", mp.nstr(sup10, 12))
check("the grid maxima are attained at end points (s = 1 and s = 0)", d01[-1] == sup01 and d10[0] == sup10)
check("both one-step suprema are below k* = 1/999", sup01 < mp.mpf(1) / 999 and sup10 < mp.mpf(1) / 999)

b_, m0, m1 = mp.mpf(999) / 1000, 1, mp.mpf(2) / 10000


def rhs(k, root):
    x = 1 - mp.e**(-k)
    return 2 * b_ * m0 * (mp.sqrt(x) if root else x) + m1 * c_pol


r_lin, r_sqrt = rhs(mp.mpf(1) / 999, False), rhs(mp.mpf(1) / 999, True)
print("right side of (17) times 1 - beta, k* = 1/999:", mp.nstr(r_lin, 15), "; with the square root:", mp.nstr(r_sqrt, 15))
check("0.002198 <= right side < 0.002199 (< 0.0022)", mp.mpf("0.002198") <= r_lin < mp.mpf("0.002199"))
check("0.063398 <= right side with square root < 0.063399 (< 0.06342)", mp.mpf("0.063398") <= r_sqrt < mp.mpf("0.063399"))
# exact rational upper bounds from 1 - exp(-k) < k
bq, m1q = Fr(999, 1000), Fr(2, 10000)
check("exact: 2 beta k* + m1 c = 0.0022, so the right side is below 0.0022", 2 * bq * kstar + m1q == Fr(22, 10000))
check("exact: (0.06342 - m1 c)^2 > (2 beta)^2 k*, so the right side with the square root is below 0.06342",
      (Fr(6342, 100000) - m1q)**2 > (2 * bq)**2 * kstar)
check("the loss 9986003/39970000 exceeds both", norm_gap > sp.Rational(Fr(22, 10000)) and norm_gap > sp.Rational(Fr(6342, 100000)))

# laws of the state t periods ahead from s0, under the stationary policy a:
# P(s_1 = 1) = 1/1000 + 997/1000 s0 + a/1000; afterwards the chain lives on {0,1} with
# P(1|0) = (1 + a)/1000, P(1|1) = (998 + a)/1000, second eigenvalue 997/1000.
lam = Fr(997, 1000)


def pi1(a):
    p0, p1 = Fr(1 + a, 1000), Fr(998 + a, 1000)
    return p0 / (1 - p1 + p0)


check("stationary P(state 1) = 2/3 under a = 1 and 1/3 under a = 0", pi1(1) == Fr(2, 3) and pi1(0) == Fr(1, 3))


def law_rec(a, s0, T):
    pr = Fr(1, 1000) + Fr(997, 1000) * s0 + Fr(a, 1000)
    out = [pr]
    for _ in range(T - 1):
        pr = pr * Fr(998 + a, 1000) + (1 - pr) * Fr(1 + a, 1000)
        out.append(pr)
    return out


def law_closed(a, s0, t):
    p1 = Fr(1, 1000) + Fr(997, 1000) * s0 + Fr(a, 1000)
    return pi1(a) + (p1 - pi1(a)) * lam**(t - 1)


def fr2mp(x):
    return mp.mpf(x.numerator) / x.denominator


def law_mp(a, s0, t):
    p1 = fr2mp(Fr(1, 1000) + Fr(997, 1000) * s0 + Fr(a, 1000))
    return fr2mp(pi1(a)) + (p1 - fr2mp(pi1(a))) * (mp.mpf(997) / 1000)**(t - 1)


okc = True
for s0 in (Fr(0), Fr(1, 2), Fr(1)):
    for a in (0, 1):
        rec = law_rec(a, s0, 60)
        okc = okc and all(rec[t - 1] == law_closed(a, s0, t) for t in range(1, 61))
check("closed form pi + (P(s_1 = 1) - pi) (997/1000)^(t-1) equals the exact recursion for t <= 60, s0 in {0, 1/2, 1}", okc)
for s0 in (Fr(0), Fr(1, 2), Fr(1)):
    vals = []
    for t in (1, 10, 100, 1000, 10000, 100000):
        x1, x0 = law_mp(1, s0, t), law_mp(0, s0, t)
        vals.append((t, kl(x0, x1), kl(x1, x0)))
    print("s0 =", s0, ": divergences at t =", ", ".join(f"{t}: {mp.nstr(u1, 6)} / {mp.nstr(u2, 6)}" for t, u1, u2 in vals))
lim = sp.Rational(2, 3) * sp.log(sp.Rational(2, 3) / sp.Rational(1, 3)) + sp.Rational(1, 3) * sp.log(sp.Rational(1, 3) / sp.Rational(2, 3))
lim_r = sp.Rational(1, 3) * sp.log(sp.Rational(1, 3) / sp.Rational(2, 3)) + sp.Rational(2, 3) * sp.log(sp.Rational(2, 3) / sp.Rational(1, 3))
check("limit of the divergences, both directions: KL(2/3 || 1/3) = KL(1/3 || 2/3) = (1/3) ln 2",
      sp.simplify(lim - sp.log(2) / 3) == 0 and sp.simplify(lim_r - sp.log(2) / 3) == 0)
klim = mp.log(2) / 3
x1, x0 = law_mp(1, Fr(0), 100000), law_mp(0, Fr(0), 100000)
check("at t = 100000 the divergences agree with (1/3) ln 2 to 30 digits",
      abs(kl(x0, x1) - klim) < mp.mpf(10)**-30 and abs(kl(x1, x0) - klim) < mp.mpf(10)**-30)
print("(1/3) ln 2 =", mp.nstr(klim, 12))
check("(1/3) ln 2 = 0.231 to three decimals", abs(klim - mp.mpf("0.231")) < mp.mpf("0.0005"))
R_lin, R_sqrt = rhs(klim, False), rhs(klim, True)
print("right side of (17) times 1 - beta at k = (1/3) ln 2:", mp.nstr(R_lin, 12), "; with the square root:", mp.nstr(R_sqrt, 12))
check("these are 0.41 and 0.91 to two decimals, both above the loss",
      abs(R_lin - mp.mpf("0.41")) < mp.mpf("0.005") and abs(R_sqrt - mp.mpf("0.91")) < mp.mpf("0.005")
      and R_lin > mp.mpf(9986003) / 39970000 and R_sqrt > mp.mpf(9986003) / 39970000)
print("RESULT: PASS" if ok else "RESULT: FAIL")
