"""Worked example of the dynamic welfare bound (end of Section 18), exact.

One decision maker, states and actions s, a in [0,1], discount beta = 999/1000,
utility u(s,a) = 3/2 s - 1/2 s^2 - a^2/10000, next state in {0,1}.
True probability of next state 1: 1/1000 + 997/1000 s + 1/1000 a; the subjective
model omits the term a/1000. The program evaluates the two stationary policies
a = 1 (true optimum) and a = 0 (subjective optimum) exactly under the true law
and recomputes the printed numbers: V(1) - V(0) = 10^6/3997, the normalized loss
9986003/39970000 > 0.2498, and D = beta eta/(1 - beta + beta eta) = 999/1999
at eta = 1/1000.

Run from the repository root: python3 -I -B code/transitions/worked_example.py
"""
from fractions import Fraction as Fr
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
print("RESULT: PASS" if ok else "RESULT: FAIL")
