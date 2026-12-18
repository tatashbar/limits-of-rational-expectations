"""The class of preferences with curvature bounds (condition (15)) and its
examples: the claims in running text and every printed number, exact (sympy).

Class: -U(a) <= m(a) <= U(1) - U(a) from (15); state utility in [-1, 0]
     after normalization; statewise span of (2/K) w m at most 2U(1)/K
     (300 random exact marginals).
Special cases of D_e in (16):
     (a) L = U = a, J = H, l = 0, u = 1: D_e is b + (1-b)H;
     (b) L = a, U = Ka: D_e is min(1, bhat + (1-bhat)J), bhat = kappa K e/(1-e+kappa K e);
     (c) L = U = a + a^2 forces a cubic utility; J = 0, kappa = 1, e = 1/4 gives
         (sqrt(3)-1)/2, and the broader class with K = 3 (L = a, U = 3a) gives 1/2.
The borrowing example: the first-order condition, -29/125, -1/5, 0.232, 0.200,
     the limit -11/50, curvature range [1, 4], span 2/3, slope 2/3, the table, and
     membership of the example in the class with K = 4 (L = a, U = 4a, w = 1,
     utility multiplied by 1/2).
The risk comparison: the closed form for x, absolute risk aversion rising in rho,
     dampening at W = 1.

Run from the repository root: python3 -I -B code/preferences/preference_examples.py
"""
import random
from fractions import Fraction as F
import sympy as sp

a, x, q, rho, W, k, c, e, kap, K, J, Hs, b = sp.symbols('a x q rho W k c e kappa K J H b', real=True)
rng = random.Random(31)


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


def sec31():
    # random marginals m = c0 - [th L + (1-th) U] with 1<=L'<=U'<=K, c0 in [0, L(1)]
    n = 0
    for _ in range(300):
        Kv = rng.randint(1, 5)
        l1 = sp.Rational(rng.randint(10, 10 * Kv), 10)
        l1 = min(l1, Kv)
        l2 = sp.Rational(rng.randint(0, 10), 20) * (Kv - l1)
        u1 = l1 + sp.Rational(rng.randint(0, 10), 10) * (Kv - l1 - 2 * l2) if Kv - l1 - 2 * l2 > 0 else l1
        u2 = l2 + (Kv - u1 - 2 * l2) * sp.Rational(rng.randint(0, 10), 20) if Kv - u1 - 2 * l2 > 0 else l2
        Lf = l1 * a + l2 * a ** 2
        Uf = u1 * a + u2 * a ** 2
        require(sp.diff(Lf, a).subs(a, 0) >= 1 and sp.diff(Uf, a).subs(a, 1) <= Kv, 'check')
        require(u1 >= l1 and u1 + 2 * u2 >= l1 + 2 * l2, 'check')
        th = sp.Rational(rng.randint(0, 10), 10)
        c0 = Lf.subs(a, 1) * sp.Rational(rng.randint(0, 10), 10)
        m = c0 - (th * Lf + (1 - th) * Uf)
        for t in range(11):
            av = sp.Rational(t, 10)
            require(-Uf.subs(a, av) <= m.subs(a, av) <= Uf.subs(a, 1) - Uf.subs(a, av), 'check')
        # state utility (2/K) w * integral of m from its root, w <= 1
        root = [r for r in sp.solve(sp.Eq(m, 0), a) if r.is_real and 0 <= r <= 1]
        require(root, "m(0)>=0>=m(1) gives a root in [0,1]")
        ast = root[0]
        util = sp.Rational(2, Kv) * sp.integrate(m, (a, ast, a))
        for t in range(11):
            val = util.subs(a, sp.Rational(t, 10))
            require(-1 - sp.Rational(1, 10 ** 30) <= sp.N(val, 40) <= sp.Rational(1, 10 ** 30), 'check')
        n += 1
    print(f"class: bounds on m and utility range [-1,0] on {n} random exact marginals")


def sec34():
    # (a)
    bb = sp.symbols('bb', positive=True)
    Bf = lambda y: y                     # (1-b) a + b a
    De = sp.Min(Bf(1), Bf(0) + (1 - bb) * Hs + bb * 1)
    for hv in [0, sp.Rational(1, 3), 1]:
        for bv in [0, sp.Rational(1, 7), sp.Rational(1, 2), 1]:
            require(De.subs({Hs: hv, bb: bv}) == bv + (1 - bv) * hv, 'check')
    # (b)
    bexpr = kap * e / (1 - e + kap * e)
    D = ((1 - bexpr) * J + bexpr * K) / ((1 - bexpr) + bexpr * K)
    bhat = kap * K * e / (1 - e + kap * K * e)
    require(sp.simplify(D - (bhat + (1 - bhat) * J)) == 0, 'check')
    # (c)
    m = c - a - a ** 2
    u = sp.integrate(m, a)
    require(sp.Poly(u, a).degree() == 3, 'check')
    r1 = sp.solve(sp.Eq(a + a ** 2, sp.Rational(1, 4) * 2), a)
    r1 = [r for r in r1 if r > 0][0]
    require(sp.simplify(r1 - (sp.sqrt(3) - 1) / 2) == 0, 'check')
    bh = bhat.subs({kap: 1, K: 3, e: sp.Rational(1, 4)})
    require(bh == sp.Rational(1, 2), 'check')
    print("special cases: b+(1-b)H; bhat formula; cubic utility; (sqrt3-1)/2 =",
          sp.N(r1, 12), "and 1/2 in the K=3 class")
    # (d) borrowing example
    R = sp.symbols('R')
    Ck = lambda cc: cc - (cc - 1) ** 2 / 2 - k / 4 * (cc - 1) ** 4
    util = Ck(1 - x) + sp.Rational(2, 3) * (2 + R * x)
    exp_util = (1 - q) * util.subs(R, 1) + q * util.subs(R, 2)
    foc = sp.expand(sp.diff(exp_util, x))
    require(sp.expand(foc - (sp.Rational(2, 3) * (q - sp.Rational(1, 2)) - x - k * x ** 3)) == 0, 'check')
    qv = sp.Rational(19, 125)
    rhs = sp.Rational(2, 3) * (qv - sp.Rational(1, 2))
    require(rhs == sp.Rational(-29, 125), 'check')
    sols = {}
    for kv in (0, 4):
        roots = [rt for rt in sp.solve(sp.Eq(x + kv * x ** 3, rhs), x) if rt.is_real]
        require(len(roots) == 1, 'check')
        sols[kv] = roots[0]
    require(sols[0] == sp.Rational(-29, 125) and sols[4] == sp.Rational(-1, 5), 'check')
    require(sp.N(-sols[0]) == sp.Float('0.232') and -sols[4] == sp.Rational(1, 5), 'check')
    lim = sp.Rational(-11, 50)
    require(sols[0] < lim < sols[4], 'check')
    # table with clipping (concave problem => clip the unconstrained optimum)
    table = {(rule, kv): max(sols[kv], lo) for rule, lo in (("|x|<=1/2", sp.Rational(-1, 2)), ("x>=-11/50", lim))
             for kv in (0, 4)}
    require(table[("|x|<=1/2", 0)] == sp.Rational(-29, 125) and table[("|x|<=1/2", 4)] == sp.Rational(-1, 5), 'check')
    require(table[("x>=-11/50", 0)] == lim and table[("x>=-11/50", 4)] == sp.Rational(-1, 5), 'check')
    for kv in (0, 4):
        # concavity on the whole interval
        curv = sp.expand(-sp.diff(util.subs(k, kv), x, 2))
        require(sp.simplify(curv - (1 + 3 * kv * x ** 2)) == 0, 'check')
        require(curv.subs(x, 0) == 1 and curv.subs(x, sp.Rational(1, 2)) == (4 if kv == 4 else 1), 'check')
        # current marginal utility C_k'(1-x) = 1 + x + k x^3 >= 0 on [-1/2,1/2] (increasing in x)
        cm = 1 + x + kv * x ** 3
        require(cm.subs(x, sp.Rational(-1, 2)) >= 0, 'check')
        # slope at truth
        require(sp.Rational(2, 3) / curv.subs(x, 0) == sp.Rational(2, 3), 'check')
        # marginal span across returns
        span = sp.diff(util.subs({k: kv, R: 2}), x) - sp.diff(util.subs({k: kv, R: 1}), x)
        require(sp.simplify(span) == sp.Rational(2, 3), 'check')
        # class membership with K = 4, L = a, U = 4a, w = 1, utility scaled by 1/2:
        # m(a) = d util / d a with a = x + 1/2; endpoint signs in each state
        for Rv in (1, 2):
            mm = sp.diff(util.subs({k: kv, R: Rv}), x)
            require(mm.subs(x, sp.Rational(-1, 2)) >= 0 >= mm.subs(x, sp.Rational(1, 2)), 'check')
    print("borrowing example: FOC x+kx^3=(2/3)(q-1/2); q=19/125 gives -29/125 and -1/5; the limit -11/50 binds",
          "only for k=0; curvature 1+3kx^2 in [1,4]; span 2/3; slope 2/3; endpoint signs (class K=4)")
    # (e) risk comparison
    v = lambda cc: cc - rho * (cc - 2) ** 2 / 2
    Ck0 = lambda cc: cc - (cc - 1) ** 2 / 2
    util = Ck0(W - x) + sp.Rational(2, 3) * v(2 + R * x)
    eu = (1 - q) * util.subs(R, 1) + q * util.subs(R, 2)
    xs = sp.solve(sp.diff(eu, x), x)[0]
    target = (W - 1 + sp.Rational(2, 3) * (q - sp.Rational(1, 2))) / (1 + sp.Rational(2, 3) * rho * (1 + 3 * q))
    require(sp.simplify(xs - target) == 0, 'check')
    require(sp.simplify(sp.diff(eu, x, 2) + 1 + sp.Rational(2, 3) * rho * (1 + 3 * q)) == 0, 'check')
    cc = sp.symbols('cc')
    ara = -sp.diff(v(cc), cc, 2) / sp.diff(v(cc), cc)
    require(sp.simplify(ara - rho / (1 - rho * (cc - 2))) == 0, 'check')
    dara = sp.simplify(sp.diff(ara, rho))
    require(sp.simplify(dara - 1 / (1 - rho * (cc - 2)) ** 2) == 0, 'check')
    # v' > 0 on the terminal range c in [1,3] for rho <= 1/2
    require((1 - sp.Rational(1, 2) * (3 - 2)) > 0, 'check')
    # dampening at W=1: |x| decreasing in rho for q != 1/2
    for qv2 in (sp.Rational(1, 10), sp.Rational(19, 125), sp.Rational(9, 10)):
        vals = [abs(target.subs({W: 1, q: qv2, rho: sp.Rational(j, 8)})) for j in range(5)]
        require(all(vals[j + 1] < vals[j] for j in range(4)), 'check')
    print("risk comparison: x = [W-1+(2/3)(q-1/2)]/[1+(2/3)rho(1+3q)]; ARA rho/[1-rho(c-2)] rises with rho;"
          " |x| falls with rho at W=1")


if __name__ == "__main__":
    ok = run_part("the class: bounds on marginals and utility range", sec31)
    ok = run_part("special cases, borrowing example and risk comparison", sec34) and ok
    print("RESULT: PASS" if ok else "RESULT: FAIL")
