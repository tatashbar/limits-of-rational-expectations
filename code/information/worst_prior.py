"""The worst prior for the price: the mean permanent price M(a), Theorem 25 and the
numerical example that follows it.

gamma = 1, h(a) = eta a, n = floor(1/a).
Checks:
 1. M(a) = 1/eta - ((1-eta)/eta + n a)(1-eta a)^n equals E min(1, a tau) (exact); its
    derivative on an interval is n eta (1-eta a)^(n-1)[(n+1)a - 1] (sympy, symbolic n);
    neighbouring formulas agree at a = 1/n (sympy, symbolic eta, n <= 30); and at every
    date T the mean E min(1, a min(T, tau)) is nondecreasing in a and equals the two
    stated formulas (exact grid, T = 1..25).
 2. Theorem 25 (eta = 1): f(a) = 2 - a - [1 + (2n-1)a + n^2 a^2](1-a)^n equals the tail sum
    and E min(1, a tau)^2 (exact); the second derivative formula (sympy, n = 1..20);
    continuity at reciprocals; f(1/n) decreasing in n (n = 2..3000) and the inequalities
    of the proof (40-digit arithmetic on a grid); f(1) = 1, f(1/2) = 5/8; the maximum over
    (0,B] equals max{f(B), f(1/(floor(1/B)+1))} against a brute-force search
    (200 values of B, 2000 grid points each, and the reciprocals below B).
 3. The example: beta = 1/2, e = 1/4: A(e) = (sqrt(21)-4)/4, f(A(e)) < 0.54545; the prior
    12/49 gives a = 1/7, f(1/7) = 3147787/5764801 > 0.54603; the regret
    (f(1/7) - 1/20)/2 = 0.248018 (six decimals).

Run from the repository root: python3 -I -B code/information/worst_prior.py
"""
from fractions import Fraction as F
import random
import mpmath as mp
import sympy as sp

ok = True


def report(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def floor_inv(x):
    return x.denominator // x.numerator


def M_formula(x, eta):
    n = floor_inv(x)
    return 1/eta - ((1-eta)/eta + n*x)*(1 - eta*x)**n


def mean_T(x, eta, T):
    """E min(1, x min(T, tau)) with hazard eta x, by enumeration."""
    hz = eta*x
    tot = F(0)
    for j in range(1, T):
        tot += hz*(1-hz)**(j-1)*min(F(1), x*j)
    tot += (1-hz)**(T-1)*min(F(1), x*T)
    return tot


def mean_perm(x, eta):
    hz = eta*x
    K = floor_inv(x) + 1
    return sum((hz*(1-hz)**(j-1)*min(F(1), x*j) for j in range(1, K + 1)), F(0)) + (1-hz)**K


# 1. mean
grid = sorted(set([F(k, 240) for k in range(1, 241)] + [F(1, n) for n in range(1, 40)]))
m_ok = True
for eta in [F(1, 3), F(1, 2), F(1)]:
    for x in grid:
        if M_formula(x, eta) != mean_perm(x, eta):
            m_ok = False
report("M(a) equals the permanent mean (exact, 3 x %d points)" % len(grid), m_ok)
a, eta_s, n = sp.symbols('a eta n', positive=True)
Ms = 1/eta_s - ((1-eta_s)/eta_s + n*a)*(1 - eta_s*a)**n
report("dM/da = n eta (1-eta a)^(n-1)[(n+1)a-1] (symbolic n)",
       sp.simplify(sp.powsimp(sp.expand((sp.diff(Ms, a) - n*eta_s*(1-eta_s*a)**(n-1)*((n+1)*a - 1))
                                        / (1-eta_s*a)**(n-1)), force=True)) == 0)
left = Ms.subs(a, 1/n)
right = (1/eta_s - ((1-eta_s)/eta_s + (n-1)*a)*(1 - eta_s*a)**(n-1)).subs(a, 1/n)
report("neighbouring formulas agree at a = 1/n (symbolic eta, n = 1..30)",
       all(sp.simplify((left - right).subs(n, k)) == 0 for k in range(1, 31)))
t_ok = True
for eta in [F(1, 2), F(1)]:
    for T in range(1, 26):
        prev = F(-1)
        for x in grid:
            v = mean_T(x, eta, T)
            n_ = floor_inv(x)
            expect = (1 - (1-eta*x)**T)/eta if T <= n_ else M_formula(x, eta)
            if v != expect or v < prev:
                t_ok = False
            prev = v
report("date-T mean: stated formulas and monotone in a (exact, T = 1..25)", t_ok)


# 2. the maximum second moment
def f_closed(x):
    n_ = floor_inv(x)
    return 2 - x - (1 + (2*n_-1)*x + n_*n_*x*x)*(1-x)**n_


def f_tail(x):
    n_ = floor_inv(x)
    return sum(((2*j+1)*x*x*(1-x)**j for j in range(n_)), F(0)) + (1 - n_*n_*x*x)*(1-x)**n_


def f_series(x):
    K = floor_inv(x) + 1
    return sum((x*(1-x)**(j-1)*min(F(1), x*j)**2 for j in range(1, K + 1)), F(0)) + (1-x)**K


f_ok = all(f_closed(x) == f_tail(x) == f_series(x) for x in grid)
report("f(a): closed form = tail sum = E min(1, a tau)^2 (exact)", f_ok)
d2_ok = True
for nn in range(1, 21):
    fpoly = 2 - a - (1 + (2*nn-1)*a + nn*nn*a*a)*(1-a)**nn
    claim = nn*(nn-1)*(1-a)**(nn-1) + nn*nn*(nn+2)*a*(1-a)**(nn-2)*(2 - (nn+1)*a)
    if sp.simplify(sp.diff(fpoly, a, 2) - claim) != 0:
        d2_ok = False
report("second derivative formula, n = 1..20 (sympy)", d2_ok)
# nonnegativity on the interval: 2 - (n+1)a >= (n-1)/n >= 0 for a <= 1/n
report("2-(n+1)a >= 0 on (1/(n+1), 1/n]", all(2 - F(nn+1, nn) >= 0 for nn in range(1, 1000)))
cont_ok = True
for nn in range(1, 200):
    x = F(1, nn+1)
    lhs = 2 - x - (1 + (2*nn-1)*x + nn*nn*x*x)*(1-x)**nn       # formula of the interval above
    if lhs != f_closed(x):
        cont_ok = False
report("f continuous at reciprocals (exact, n = 1..199)", cont_ok)
mp.mp.dps = 40
fr = [2 - mp.mpf(1)/k - (4 - mp.mpf(1)/k)*(1 - mp.mpf(1)/k)**k for k in range(1, 3001)]
report("f(1/n) = 2 - 1/n - (4-1/n)(1-1/n)^n strictly decreasing for n = 2..3000",
       all(fr[i] > fr[i+1] for i in range(1, 2999)))
report("f(1) = 1 and f(1/2) = 5/8", f_closed(F(1)) == 1 and f_closed(F(1, 2)) == F(5, 8))
ineq_ok = 4/mp.log(4) < mp.mpf(7)/2 and 1 + mp.mpf(7)/4 - mp.e > 0
for i in range(0, 2001):
    t = mp.mpf(i + 1)/4002            # t in (0, 1/2]
    u = -mp.log(1 - t)
    v = u/t
    vp = (mp.exp(u) - 1 - u)/t**2
    dnum = mp.diff(lambda s: (-mp.log(1 - s))/s, t)
    if not (abs(vp - dnum) < mp.mpf(10)**-20 and vp >= v*v/2 and 1 <= v <= mp.log(4)
            and 1 + 7*v*v/4 - mp.exp(v) > 0
            and mp.diff(lambda s: 2 - s - (4 - s)*mp.exp(-(-mp.log(1 - s))/s), t) > 0):
        ineq_ok = False
report("inequalities of the proof: v' formula, v' >= v^2/2, 1 <= v <= log 4, 1+7v^2/4 > e^v, endpoint derivative > 0",
       ineq_ok)

# brute force maximum over (0, B]
mp.mp.dps = 30


def f_mp(x):
    n_ = int(mp.floor(1/x))
    return 2 - x - (1 + (2*n_-1)*x + n_*n_*x*x)*(1-x)**n_


random.seed(20)
bf_ok = True
worst = 0
# 200 budgets and a grid of 2000 points per budget, so that the program runs in about one minute
# (with 600 budgets and 4000 points it also passes and takes about four minutes).
Bs = [mp.mpf(random.uniform(0.002, 0.99)) for _ in range(160)] + [mp.mpf(1)/k for k in range(2, 42)]
for B in Bs:
    N0 = int(mp.floor(1/B))
    thm = max(f_mp(B), f_mp(mp.mpf(1)/(N0 + 1)))
    pts = [B*k/2000 for k in range(1, 2001)] + [mp.mpf(1)/k for k in range(N0 + 1, N0 + 400)]
    brute = max(f_mp(x) for x in pts)
    worst = max(worst, brute - thm)
    if brute > thm + mp.mpf(10)**-25:
        bf_ok = False
        print("  brute force exceeds the formula", B)
print("  largest (brute force - formula) over %d budgets: %s" % (len(Bs), mp.nstr(worst, 3)))
report("maximum of Theorem 25 agrees with brute force", bf_ok)

# 3. callout
q, x = sp.symbols('q x', positive=True)
beta = sp.Rational(1, 2)
d, K = 1 - beta, beta
G = (x - beta*q)*(d + K*x) - K*(x**2 - 2*beta*q*x + beta**2*q)/2
roots = [r for r in sp.solve(G.subs(q, sp.Rational(1, 4)), x) if r.is_positive]
report("A(1/4) = (sqrt(21)-4)/4", len(roots) == 1 and sp.simplify(roots[0] - (sp.sqrt(21) - 4)/4) == 0)
qroot = sp.solve(G.subs(x, sp.Rational(1, 7)), q)
report("the prior 12/49 gives a = 1/7, and 12/49 < 1/4", qroot == [sp.Rational(12, 49)] and sp.Rational(12, 49) < sp.Rational(1, 4))
mp.mp.dps = 50
B = (mp.sqrt(21) - 4)/4
fB = f_mp(B)
f17 = F(3147787, 5764801)
print("  B = %s, floor(1/B) = %d, f(B) = %s, f(1/7) = %s" % (mp.nstr(B, 12), int(mp.floor(1/B)), mp.nstr(fB, 12),
                                                            mp.nstr(mp.mpf(f17.numerator)/f17.denominator, 12)))
report("f(B) < 0.54545", fB < mp.mpf('0.54545'))
report("f(1/7) = 3147787/5764801 > 0.54603", f_closed(F(1, 7)) == f17 and f17 > F(54603, 100000))
reg = (f17 - F(1, 20))/2
print("  regret = %s = %s" % (reg, mp.nstr(mp.mpf(reg.numerator)/reg.denominator, 12)))
report("regret (f(1/7) - 1/20)/2 rounds to 0.248018", round(float(reg), 6) == 0.248018)
report("the mean is larger at the budget than at 1/7 (largest prior maximizes the mean)",
       mp.mpf(M_formula(F(1, 7), F(1)).numerator)/M_formula(F(1, 7), F(1)).denominator
       < 1 - (1 - B)**6*(6*B))
print("RESULT: PASS" if ok else "RESULT: FAIL")
