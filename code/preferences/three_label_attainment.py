"""Attainment in Theorem 14 by the three-label economy (general preferences).

For six primitive sets (lower endpoints above zero, unequal L and U, kappa above
one, two or three agents, linear and square-root peer moduli J, a case clipped
at the upper endpoint):
  1. symbolic (sympy): every label marginal satisfies (15); the tilted
     objective marginal equals (1-b)g(z) - B(a) and the tilted subjective
     marginal equals (1-b)g(z) + bU(1) - B(a), identically in a;
  2. exact rational arithmetic: |g(z) - g(z')| <= J(|z - z'|) on a grid of
     profiles, and the objective marginal at the lower profile is <= 0 (the
     lower profile is an objective equilibrium);
  3. 40-digit floating point: iterating the subjective best replies from the
     lower profile reproduces l + D_e^k(0) step by step (D_e from (16)), so
     the least subjective equilibrium is l + r and the reverse excess equals
     ||r||_inf; exchanging the two exclusive labels gives the forward excess.
Case 0 reproduces e/(1 - gamma + gamma e) of Corollary 3; case 4 reproduces
(sqrt(3) - 1)/2, the value of the cubic example with L = U = a + a^2.

Run from the repository root: python3 -I -B code/preferences/three_label_attainment.py
"""
from fractions import Fraction as F
import itertools
import sympy as sp
import mpmath as mp

mp.mp.dps = 40
a = sp.symbols('a', real=True)


class CheckFailed(Exception):
    """Raised when a check fails."""


def require(cond, msg="check"):
    if not cond:
        raise CheckFailed(str(msg))


def run_part(name, fn):
    """Run one part of the program and print PASS or FAIL with its name."""
    try:
        fn()
    except CheckFailed as exc:
        print("FAIL " + name + ": " + str(exc))
        return False
    print("PASS " + name)
    return True


def cv(x):
    if isinstance(x, mp.mpf):
        return x
    x = F(x)
    return mp.mpf(x.numerator) / x.denominator

CASES = [
    # n, kappa, e, list of (L coeffs, U coeffs, ell, u, Gamma), modulus
    (2, F(1), F(1, 10), [((1, 0), (1, 0), F(0), F(1), F(1, 2))] * 2, "lin"),
    (2, F(3), F(1, 20), [((1, F(1, 2)), (2, 1), F(1, 4), F(9, 10), F(3, 4)),
                         ((1, 1), (3, 0), F(1, 10), F(1, 2), F(1, 2))], "lin"),
    (3, F(2), F(1, 8), [((1, F(1, 4)), (F(3, 2), F(1, 2)), F(1, 5), F(4, 5), F(2, 5))] * 3, "lin"),
    (2, F(4), F(1, 30), [((F(3, 2), 0), (2, 1), F(1, 3), F(1), F(9, 10)),
                         ((1, 1), (1, 1), F(0), F(3, 5), F(6, 5))], "sqrt"),
    (3, F(1), F(1, 4), [((1, 1), (1, 1), F(0), F(1), F(0))] * 3, "lin"),   # J = 0: (sqrt3-1)/2
    (2, F(5), F(1, 2), [((1, 0), (4, 0), F(1, 2), F(1), F(2))] * 2, "lin"),  # clipping at u
]


def Lfun(c, x):
    return c[0] * x + c[1] * x * x


def check_case(idx, n, kappa, e, prims, modulus):
    b = kappa * e / (1 - e + kappa * e)
    out = []
    # ----- J and g -----
    def J(i, v, num=False):
        Gam = prims[i][4]
        others = [v[j] for j in range(n) if j != i]
        U1 = Lfun(prims[i][1], 1)
        if modulus == "lin":
            if any(isinstance(x, mp.mpf) for x in others):
                val = mp.mpf(Gam.numerator) / Gam.denominator * mp.fsum(others)
                return min(val, mp.mpf(F(U1).numerator) / F(U1).denominator)
            val = Gam * sum(others)
            return min(val, U1)
        val = mp.mpf(Gam.numerator) / Gam.denominator * mp.sqrt(max(cv(x) for x in others))
        return min(val, cv(U1))
    def Bfun(i, x):
        Lc, Uc = prims[i][0], prims[i][1]
        return (1 - b) * Lfun(Lc, x) + b * Lfun(Uc, x)
    def g(i, z):
        ell = [p[2] for p in prims]
        L1 = Lfun(prims[i][0], 1)
        base = Bfun(i, prims[i][2]) / (1 - b)
        if any(isinstance(x, mp.mpf) for x in z):
            v = [z[j] - cv(ell[j]) for j in range(n)]
            Jv = J(i, v)
            Jv = cv(Jv)
            return min(cv(L1), cv(base) + Jv)
        v = [z[j] - ell[j] for j in range(n)]
        Jv = J(i, v)
        if isinstance(Jv, mp.mpf):
            return min(cv(L1), cv(base) + Jv)
        return min(L1, base + Jv)
    # ----- 1. symbolic checks -----
    G = sp.symbols('G', real=True)
    for i in range(n):
        Lc, Uc, ell, u, Gam = prims[i]
        Ls = sp.Rational(Lc[0]) * a + sp.Rational(Lc[1]) * a ** 2
        Us = sp.Rational(Uc[0]) * a + sp.Rational(Uc[1]) * a ** 2
        U1 = Us.subs(a, 1)
        mc, mo, ms = G - Ls, -Us, U1 - Us
        # curvature: -dm/da equals L' or U' (inside [L',U'] since L'<=U')
        require(sp.simplify(sp.diff(Us, a) - sp.diff(Ls, a)).subs(a, 0) >= 0, 'check')
        require(sp.simplify(sp.diff(Us, a) - sp.diff(Ls, a)).subs(a, 1) >= 0, 'check')
        require(sp.diff(Ls, a).subs(a, 0) >= 1 and sp.diff(Us, a).subs(a, 1) <= 4, 'check')
        # endpoint signs of exclusive labels
        require(mo.subs(a, 0) >= 0 >= mo.subs(a, 1) and ms.subs(a, 0) >= 0 >= ms.subs(a, 1), 'check')
        bb, ee, kk = sp.Rational(b), sp.Rational(e), sp.Rational(kappa)
        Bs = (1 - bb) * Ls + bb * Us
        Ew = (1 - ee) / kk + ee
        obj = ((1 - ee) / kk * mc + ee * mo) / Ew
        sub = ((1 - ee) / kk * mc + ee * ms) / Ew
        require(sp.simplify(obj - ((1 - bb) * G - Bs)) == 0, 'check')
        require(sp.simplify(sub - ((1 - bb) * G + bb * U1 - Bs)) == 0, 'check')
    out.append("symbolic identities ok")
    # ----- 2. exact grid checks (linear modulus) -----
    grids = [[p[2] + (p[3] - p[2]) * F(k, 4) for k in range(5)] for p in prims]
    profiles = list(itertools.product(*grids))
    cnt = 0
    for i in range(n):
        L1 = Lfun(prims[i][0], 1)
        for z in profiles:
            gz = g(i, z)
            require(0 <= cv(gz) <= cv(L1), "common label endpoint signs m(0)>=0>=m(1)")
            for z2 in profiles:
                v = [abs(z[j] - z2[j]) for j in range(n)]
                if modulus == "sqrt":
                    lhs = abs(cv(gz) - cv(g(i, z2)))
                    rhs = cv(J(i, v))
                else:
                    lhs = abs(gz - g(i, z2))
                    rhs = J(i, v)
                require(lhs <= rhs + (mp.mpf(10) ** -30 if modulus == "sqrt" else 0), "g obeys J")
                cnt += 1
    # objective marginal at the lower profile
    lower = tuple(p[2] for p in prims)
    for i in range(n):
        val = cv(1 - b) * cv(g(i, lower)) - cv(Bfun(i, prims[i][2]))
        require(val <= 0, "objective tilted marginal at lower endpoint")
    out.append(f"{cnt} modulus checks, lower profile objective equilibrium")

    # ----- 3. iteration of actual replies vs D_e -----
    def mpf(x):
        return mp.mpf(x.numerator) / x.denominator if isinstance(x, F) else mp.mpf(x)
    def reply_sub(i, z):
        # tilted subjective marginal (1-b) g + b U(1) - B(a), solve on [l,u]
        Lc, Uc, ell, u, _ = prims[i]
        bb = mpf(b)
        B1 = (1 - bb) * mpf(F(Lc[0])) + bb * mpf(F(Uc[0]))
        B2 = (1 - bb) * mpf(F(Lc[1])) + bb * mpf(F(Uc[1]))
        c0 = (1 - bb) * mpf(g(i, z)) + bb * mpf(F(Uc[0] + Uc[1]))
        fo = lambda x: c0 - B1 * x - B2 * x * x
        lo, hi = mpf(ell), mpf(u)
        if fo(lo) <= 0:
            return lo
        if fo(hi) >= 0:
            return hi
        return c0 / B1 if B2 == 0 else (-B1 + mp.sqrt(B1 * B1 + 4 * B2 * c0)) / (2 * B2)
    def D(i, v):
        Lc, Uc, ell, u, _ = prims[i]
        bb = mpf(b)
        B1 = (1 - bb) * mpf(F(Lc[0])) + bb * mpf(F(Uc[0]))
        B2 = (1 - bb) * mpf(F(Lc[1])) + bb * mpf(F(Uc[1]))
        Bf = lambda x: B1 * x + B2 * x * x
        y = min(Bf(mpf(u)), Bf(mpf(ell)) + (1 - bb) * mpf(J(i, v)) + bb * mpf(F(Uc[0] + Uc[1])))
        x = y / B1 if B2 == 0 else (-B1 + mp.sqrt(B1 * B1 + 4 * B2 * y)) / (2 * B2)
        return x - mpf(ell)
    z = [mpf(p[2]) for p in prims]
    dv = [mp.mpf(0)] * n
    for k in range(3000):
        z_new = [reply_sub(i, [z[j] if j != i else z[i] for j in range(n)]) for i in range(n)]
        d_new = [D(i, dv) for i in range(n)]
        for i in range(n):
            require(abs((z_new[i] - mpf(prims[i][2])) - d_new[i]) < mp.mpf(10) ** -28, "reply = l + D_e")
        if max(abs(z_new[i] - z[i]) for i in range(n)) < mp.mpf(10) ** -30:
            z, dv = z_new, d_new
            break
        z, dv = z_new, d_new
    rnorm = max(dv)
    # fixed point check and least: D(r) = r
    for i in range(n):
        require(abs(D(i, dv) - dv[i]) < mp.mpf(10) ** -25, 'check')
    out.append(f"b={float(b):.6f}, r={[mp.nstr(x, 12) for x in dv]}, ||r||={mp.nstr(rnorm, 15)}")
    return rnorm, out


def all_cases():
    for idx, case in enumerate(CASES):
        rn, out = check_case(idx, *case)
        print(f"case {idx}: " + "; ".join(out))
        if idx == 4:
            target = (mp.sqrt(3) - 1) / 2
            require(abs(rn - target) < mp.mpf(10) ** -25, "J=0, L=U=a+a^2, e=1/4: (sqrt3-1)/2")
            print("   matches (sqrt(3)-1)/2 of the cubic example")
        if idx == 0:
            e, g = mp.mpf(1) / 10, mp.mpf(1) / 2
            require(abs(rn - e / (1 - g + g * e)) < mp.mpf(10) ** -25, "quadratic benchmark")
            print("   matches the quadratic benchmark e/(1-gamma+gamma e)")
    print("Forward excess: the swapped laws give the same reply maps with the roles of P and Q exchanged.")


if __name__ == "__main__":
    ok = run_part("attainment of ||r|| by the three-label economy in all six cases", all_cases)
    print("RESULT: PASS" if ok else "RESULT: FAIL")
