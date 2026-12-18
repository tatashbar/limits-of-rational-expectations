"""Optimal investment before learning: the gap equation (22), Theorem 20 and the
small-error response of the optimal action A(q).

Checks
 1. Symbolic identities used in the proof of Theorem 20 (sympy, exact).
 2. Equation (22): the stationary gap Delta = q C(1) - C(q) obtained by an
    independent scalar Bellman iteration on C(q) (double precision) equals the minimum
    of the ratio N/(2(1-beta+beta h)), and the Bellman maximizer equals the root of G.
 3. Theorem 20 (40-digit arithmetic, 90 parameter sets times 11 priors, sign changes and
    the minimum of the ratio on a grid of 200 actions): a unique sign change of G on (0,1],
    A(0) = 0, A(1) = beta, A strictly increasing in q, A = beta q for passive tests, A > beta q for eta > 0 and 0 < q < 1, and dG/dq < 0 on (0,beta].
 4. The small-error response of A(q) for p < 1, p = 1 and 1 < p <= 2 (asymptotic as q
    tends to zero; for p < 1 the relative error is of order q^(p/(2-p)), so convergence
    is slow).

Run from the repository root: python3 -I -B code/information/optimal_investment.py
"""
import itertools
import mpmath as mp
import sympy as sp

mp.mp.dps = 40
ok = True


def report(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


# ---------- 1. symbolic identities ----------
a, q, b, d, K, p = sp.symbols('a q beta d K p', positive=True)
N = a**2 - 2*b*q*a + b**2*q
G = (a - b*q)*(d + K*a**p) - K*p*a**(p - 1)*N/2
expanded = d*a**(2-p) - d*b*q*a**(1-p) + K*(1-p/sp.Integer(2))*a**2 + K*b*q*(p-1)*a - K*p*b**2*q/2
report("a^(1-p) G equals the polynomial used in the proof", sp.simplify(sp.expand(a**(1-p)*G - expanded)) == 0)
Gb = sp.simplify(G.subs(a, b))
report("G(beta) = beta(1-q)[d+K(1-p/2)beta^p]",
       sp.simplify(Gb - b*(1-q)*(d + K*(1-p/2)*b**p)) == 0)
dGdq = sp.diff(G, q)
report("dG/dq = -beta[d+K a^(p-1)((1-p)a+p beta/2)]",
       sp.simplify(dGdq + b*(d + K*a**(p-1)*((1-p)*a + p*b/2))) == 0)
Gp = sp.diff(G, a)
report("G'(a) = d + K a^p - K p (p-1) a^(p-2) N/2",
       sp.simplify(Gp - (d + K*a**p - K*p*(p-1)*a**(p-2)*N/2)) == 0)
# derivative of the ratio has the sign of G
R = N/(2*(d + K*a**p))
report("dR/da = G/(d+K a^p)^2", sp.simplify(sp.diff(R, a) - G/(d + K*a**p)**2) == 0)
# Bellman reduction: Delta = min_a {N/2 + beta(1-h) Delta}
C1 = b**2/(2*(1-b))
Dl, h = sp.symbols('Delta h')
# C(q) = q C1 - Delta ; objective inside max: -a^2/2 + beta q a + beta[h q C1 + (1-h)(q C1 - Delta)]
inner = -a**2/2 + b*q*a + b*(h*q*C1 + (1-h)*(q*C1 - Dl))
# Delta = q C1 - max(inner)  =>  Delta = min(q C1 - inner)
report("q C1 - inner = N/2 + beta(1-h)Delta",
       sp.simplify(q*C1 - inner - (N/2 + b*(1-h)*Dl)) == 0)


# ---------- functions ----------
def hfun(x, l, eta, pp):
    return l + eta*mp.power(x, pp) if x > 0 else mp.mpf(l)


def Gfun(x, qq, beta, l, eta, pp):
    dd = 1 - beta + beta*l
    KK = beta*eta
    NN = x*x - 2*beta*qq*x + beta**2*qq
    return (x - beta*qq)*(dd + KK*mp.power(x, pp)) - KK*pp*mp.power(x, pp-1)*NN/2


def Aopt(qq, beta, l, eta, pp):
    qq = mp.mpf(qq)
    if qq == 0:
        return mp.mpf(0)
    lo, hi = beta*qq, mp.mpf(beta)
    if Gfun(hi, qq, beta, l, eta, pp) <= 0:
        return hi
    if Gfun(lo, qq, beta, l, eta, pp) >= 0:
        return lo
    for _ in range(200):
        mid = (lo + hi)/2
        if Gfun(mid, qq, beta, l, eta, pp) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi)/2


def ratio(x, qq, beta, l, eta, pp):
    return (x*x - 2*beta*qq*x + beta**2*qq)/(2*(1 - beta + beta*hfun(x, l, eta, pp)))


params = []
for beta, l, eta, pp in itertools.product([mp.mpf('0.3'), mp.mpf('0.5'), mp.mpf('0.9')],
                                          [mp.mpf(0), mp.mpf('0.2')],
                                          [mp.mpf(0), mp.mpf('0.5'), mp.mpf('0.8')],
                                          [mp.mpf('0.3'), mp.mpf('0.5'), mp.mpf(1), mp.mpf('1.5'), mp.mpf(2)]):
    if l + eta <= 1:
        params.append((beta, l, eta, pp))

# ---------- 2. Bellman check of the gap equation on a subset (double precision) ----------
def argmax_float(f, grid=200):
    xs = [i/grid for i in range(grid + 1)]
    i = max(range(grid + 1), key=lambda k: f(xs[k]))
    a0, b0 = xs[max(i-1, 0)], xs[min(i+1, grid)]
    g = (5**0.5 - 1)/2
    for _ in range(60):
        c1 = b0 - g*(b0 - a0)
        c2 = a0 + g*(b0 - a0)
        if f(c1) > f(c2):
            b0 = c2
        else:
            a0 = c1
    x = (a0 + b0)/2
    return x, f(x)


worst_gap = 0.0
worst_arg = 0.0
for (beta, l, eta, pp) in params[::3]:
    be, le, ee, pe = float(beta), float(l), float(eta), float(pp)
    for qq in [0.05, 0.4, 0.85]:
        C1v = be**2/(2*(1-be))
        C = 0.0
        hf = lambda x: le + ee*x**pe if x > 0 else le
        for it in range(2000):
            f = lambda x: -x*x/2 + be*qq*x + be*(hf(x)*qq*C1v + (1 - hf(x))*C)
            xbest, val = argmax_float(f)
            if abs(val - C) < 1e-15:
                C = val
                break
            C = val
        Delta_bell = qq*C1v - C
        A = Aopt(qq, beta, l, eta, pp)
        Delta_ratio = float(ratio(A, mp.mpf(qq), beta, l, eta, pp))
        worst_gap = max(worst_gap, abs(Delta_bell - Delta_ratio))
        worst_arg = max(worst_arg, abs(xbest - float(A)))
print("  max |Delta(Bellman) - min ratio| = %.2e ; max |argmax - root of G| = %.2e" % (worst_gap, worst_arg))
report("(22) and the optimal action agree with an independent Bellman iteration", worst_gap < 1e-9 and worst_arg < 1e-5)

# ---------- 3. the theorem on optimal investment ----------
# Sample kept small so that the program runs in about one minute: 11 priors and a grid of
# 200 actions (with 21 priors and 400 actions the check also passes and takes about
# three and a half minutes).
NPRIOR, NGRID = 10, 200
qgrid = [mp.mpf(k)/NPRIOR for k in range(NPRIOR + 1)]
allgood = True
for (beta, l, eta, pp) in params:
    prevA = None
    for qq in qgrid:
        A = Aopt(qq, beta, l, eta, pp)
        if 0 < qq < 1:
            xs = [mp.mpf(i)/NGRID for i in range(1, NGRID + 1)]
            signs = [Gfun(x, qq, beta, l, eta, pp) > 0 for x in xs]
            changes = sum(1 for i in range(1, len(signs)) if signs[i] != signs[i-1])
            if changes != 1:
                allgood = False
                print("  sign changes", changes, beta, l, eta, pp, qq)
            # minimum of the ratio on a grid is at A
            rmin = min(ratio(x, qq, beta, l, eta, pp) for x in [mp.mpf(0)] + xs)
            if rmin < ratio(A, qq, beta, l, eta, pp) - mp.mpf(10)**-25:
                allgood = False
                print("  grid ratio below the root", beta, l, eta, pp, qq)
            if eta > 0 and not (A > beta*qq):
                allgood = False
            if eta == 0 and abs(A - beta*qq) > mp.mpf(10)**-30:
                allgood = False
            # dG/dq < 0 on (0, beta]
            for x in [beta*mp.mpf(i)/50 for i in range(1, 51)]:
                dd = 1 - beta + beta*l
                coeff = beta*(dd + beta*eta*mp.power(x, pp-1)*((1-pp)*x + pp*beta/2))
                if not coeff > 0:
                    allgood = False
        if qq == 0 and A != 0:
            allgood = False
        if qq == 1 and abs(A - beta) > mp.mpf(10)**-30:
            allgood = False
        if prevA is not None and not (A > prevA):
            allgood = False
            print("  not increasing", beta, l, eta, pp, qq)
        prevA = A
report("Theorem 20 on %d parameter sets x %d priors (grid of %d actions)" % (len(params), NPRIOR + 1, NGRID), allgood)

# ---------- 4. small-error response ----------
asym_ok = True
for (beta, l, eta, pp) in params:
    if eta == 0:
        continue
    dd = 1 - beta + beta*l
    KK = beta*eta
    errs = []
    for qq in [mp.mpf(10)**-8, mp.mpf(10)**-16, mp.mpf(10)**-24]:
        A = Aopt(qq, beta, l, eta, pp)
        if pp < 1:
            pred = mp.power(KK*pp*beta**2*qq/(2*dd), 1/(2-pp))
        elif pp == 1:
            pred = (beta + KK*beta**2/(2*dd))*qq
        else:
            pred = beta*qq
        errs.append(abs(A/pred - 1))
    if not (errs[-1] < errs[0] and errs[-1] < 1e-3):
        asym_ok = False
        print("  asymptotic", beta, l, eta, pp, [mp.nstr(e, 3) for e in errs])
report("small-error response A(q) ~ displayed cases (relative error decreasing in q, < 1e-3 at q=1e-24; it is of order q^(p/(2-p)) for p<1)", asym_ok)

print("RESULT: PASS" if ok else "RESULT: FAIL")
