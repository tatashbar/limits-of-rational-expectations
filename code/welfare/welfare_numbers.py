"""Recompute, in exact rational arithmetic, the printed welfare numbers of
the abstract and introduction, Sections 15, 17 and 18, including the worked example at the end of Section 18.

Notation (as in the text): common error e, common stake ratio kappa = 1,
peer response h(v) = gamma * v, b = kappa e / (1 - e + kappa e),
z = least root of z = b + (1 - b) h(z), s = h(z),
C_s = 1 - (1 - 2 s)_+^2, p_b = min(1/2, 1 - b),
L(b, s) = b^2 + C_s p_b (1 - p_b).
"""
from fractions import Fraction as F

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and cond


def pos(x):
    return x if x > 0 else F(0)


def C(s):
    return 1 - pos(1 - 2 * s) ** 2


def pb(b):
    return min(F(1, 2), 1 - b)


def L(b, s):
    p = pb(b)
    return b * b + C(s) * p * (1 - p)


def bweight(e, kappa):
    return kappa * e / (1 - e + kappa * e)


def welfare10(e, kappa, s):
    """Equation (10): max over q in {q0, 1} of q L(e/q, s)."""
    q0 = e + (1 - e) / kappa
    return max(q * L(e / q, s) for q in (q0, F(1)))


# Abstract and introduction: displacement F(e) = e / (1 - gamma + gamma e).
e = F(1, 100)
for gamma, printed in ((F(1, 2), F(198, 10000)), (F(99, 100), F(5025, 10000))):
    Fe = e / (1 - gamma + gamma * e)
    print(f"gamma={gamma}: F(0.01) = {Fe} = {float(Fe):.8f}")
    # printed as a percentage with two decimals
    check(f"F(0.01) at gamma={gamma} rounds to {float(printed) * 100:.2f}%",
          abs(Fe - printed) <= F(5, 10 ** 5))

# Section 15 example: e = 0.01, gamma = 0.99, kappa = 1.
gamma = F(99, 100)
b = bweight(e, F(1))
check("b = e when kappa = 1", b == e)
z = b / (1 - (1 - b) * gamma)          # least (unique) root for linear h
s = gamma * z
print("z =", z, "s = h(z) =", s)
check("z = 100/199", z == F(100, 199))
check("s = 99/199", s == F(99, 199))
W = welfare10(e, F(1), s)
t = min(s, F(1, 2))
check("kappa = 1, e <= 1/2: (10) equals e^2 + t(1 - t)", W == e * e + t * (1 - t))
print("(10) at e=0.01, gamma=0.99:", W, "=", f"{float(W):.10f}")
check("(10) is 'about 0.25009' (0.250090 <= W < 0.250095)",
      F(250090, 10 ** 6) <= W < F(250095, 10 ** 6))
check("abstract and introduction 'about 0.2501': W < 0.2501 and 0.2501 - W < 1e-5",
      W < F(2501, 10000) and F(2501, 10000) - W < F(1, 10 ** 5))
check("private regret bound e^2 = 0.0001", e * e == F(1, 10000))

# Section 15, no common margin: sup over gamma < 1 of (10) with kappa = 1.
# gamma z -> 1 as gamma -> 1, so t = 1/2 is reached at finite gamma.
for ee in (F(1, 100), F(1, 4), F(1, 2), F(3, 5), F(9, 10), F(1)):
    # pick gamma close to 1 so that gamma z >= 1/2
    g = F(999999, 1000000)
    zz = ee / (1 - (1 - ee) * g)
    ss = g * zz
    val = welfare10(ee, F(1), ss)
    target = ee * ee + F(1, 4) if ee <= F(1, 2) else ee
    check(f"no-margin supremum at e={ee}: gamma z >= 1/2 and (10) = {target}",
          ss >= F(1, 2) and val == target)
    # and it is an upper bound for every s
    check(f"no-margin value is an upper bound of L(e,s) over s at e={ee}",
          all(L(ee, F(k, 100)) <= target for k in range(101)))

# Theorem 11 / equation (13) at the same parameters (not printed; for record).
a = pos(1 - 2 * s)
U = pb(e) * (1 - pb(e))
check("U* = 1/4 for e <= 1/2", U == F(1, 4))
reg13 = e * e + U - pos(a * F(1, 2) - s) ** 2
print("(13) at e=0.01, gamma=0.99:", reg13, "=", float(reg13))
check("(13) at e=0.01, gamma=0.99 equals e^2 + 1/4 (since s > 1/4)", reg13 == e * e + F(1, 4))

# Section 18: geometric weights, constant eta: D = beta eta / (1 - beta + beta eta).
for beta in (F(0), F(1, 2), F(9, 10), F(99, 100)):
    for eta in (F(0), F(1, 7), F(1, 2), F(1)):
        # sum_t (1-beta) beta^t (1 - (1-eta)^t) in closed form
        D = 1 - (1 - beta) / (1 - beta * (1 - eta))
        check(f"Section 18 geometric D at beta={beta}, eta={eta}",
              D == beta * eta / (1 - beta + beta * eta))

# Section 18: numbers of the worked example of the dynamic welfare bound.
beta = F(999, 1000)
D = 1 / (1 - F(997, 1000) * beta)
loss = F(1, 1000) * beta * D - F(1, 10000)
print("Section 18 worked example: V(1) - V(0) =", D, " normalized loss =", loss, "=", float(loss))
check("normalized loss = 9986003/39970000", loss == F(9986003, 39970000))
check("normalized loss > 0.2498", loss > F(2498, 10000))
# true optimum at a = 1: derivative of 0.001 beta D a - 0.0001 a^2 at a = 1 positive
check("true optimum is a = 1 (marginal value at a=1 positive)",
      F(1, 1000) * beta * D - 2 * F(1, 10000) > 0)
print("RESULT: PASS" if ok else "RESULT: FAIL")
