"""Testing when both states are possible (active and passive tests) and the dead-zone
test (investment before learning).

Model: theta in {-1,+1}, P(+1) = 1/2, prior q = Q(+1), beta = 1/2, gamma = 1,
payoff theta k - a^2/2.
Checks:
 1. The gap equation with N = a^2 - 2 beta(2q-1)a + beta^2 q (sympy), and an independent
    scalar Bellman iteration (double precision) for h(a) = a^2: the maximizer equals the
    root given by q = (4A + 2(1-A^2))/(A + 4(1-A^2)), and zero for q <= 1/2.
 2. The derivative of the ratio has the sign of (4-q)a - 2(2q-1)(1-a^2) (positive factor).
 3. A ~ (8/7)(q - 1/2).
 4. The long-run moments 1/2 + (1/2) E min(1, A tau)^m (hazard A^2) increase to one as q
    tends to 1/2, each below one; revelation within ceil(1/A) choices has probability at
    most A^2 ceil(1/A).
 5. The exact finite-date formula (average of min(1, Aj) and min(1, Aj + (T-j)/2), and
    min(1, AT) on survival) equals a direct simulation (exact) and is at most TA + TA^2.
 6. Passive test h = 1/2: optimal action beta(2q-1)_+ = (q - 1/2)_+; E tau^2 = 6;
    E min(1, delta tau) <= 2 delta; long-run mean gap <= delta; second-moment gap <= 3 delta^2.
 7. Dead zone h(a) = eta (a - a0)_+ in the model with objective quality zero: for
    0 < q < min{a0/(2 beta), (1-beta) a0^2/(4 beta^2)} the unique optimum is beta q
    (no test); 300 random cases on a grid of step 1/20000.

Run from the repository root: python3 -I -B code/information/two_state_tests.py
"""
from fractions import Fraction as F
import itertools
import math
import random
import sympy as sp

ok = True


def report(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


# 1. symbolic gap equation
a, q, b, Dl, h = sp.symbols('a q beta Delta h')
C1 = b**2/(2*(1-b))
inner = -a**2/2 + b*(2*q-1)*a + b*(h*q*C1 + (1-h)*(q*C1 - Dl))
N_two = a**2 - 2*b*(2*q-1)*a + b**2*q
report("two-sided gap equation: q C1 - inner = N/2 + beta(1-h)Delta",
       sp.simplify(q*C1 - inner - (N_two/2 + b*(1-h)*Dl)) == 0)
# 2. sign of the ratio derivative at beta = 1/2, h = a^2
Nh = N_two.subs(b, sp.Rational(1, 2))
R = Nh/(2*(1 - sp.Rational(1, 2) + sp.Rational(1, 2)*a**2))
target = (4-q)*a - 2*(2*q-1)*(1-a**2)
quot = sp.simplify(sp.diff(R, a)/target)
report("dR/da = target / (2(1+a^2)^2) (positive factor)", sp.simplify(quot - 1/(2*(1+a**2)**2)) == 0)
# q(A) and slope
qA = (4*a + 2*(1-a**2))/(a + 4*(1-a**2))
report("target vanishes at q = q(A)", sp.simplify(target.subs(q, qA)) == 0)
report("q(0) = 1/2 and q'(0) = 7/8, so A ~ (8/7)(q-1/2)",
       qA.subs(a, 0) == sp.Rational(1, 2) and sp.simplify(sp.diff(qA, a).subs(a, 0)) == sp.Rational(7, 8))
# q(A) increasing on (0,1): numerator of derivative positive
dq = sp.factor(sp.together(sp.diff(qA, a)))
xs = [i/1000 for i in range(1, 1000)]
report("q(A) strictly increasing on (0,1)", all(float(sp.diff(qA, a).subs(a, x)) > 0 for x in xs[::25]))
print("  dq/dA =", dq)


# Bellman check, h = a^2, beta = 1/2
def argmax_float(f, grid=400):
    pts = [i/grid for i in range(grid + 1)]
    i = max(range(grid + 1), key=lambda k: f(pts[k]))
    a0, b0 = pts[max(i-1, 0)], pts[min(i+1, grid)]
    g = (5**0.5 - 1)/2
    for _ in range(70):
        c1 = b0 - g*(b0 - a0)
        c2 = a0 + g*(b0 - a0)
        if f(c1) > f(c2):
            b0 = c2
        else:
            a0 = c1
    x = (a0 + b0)/2
    return x, f(x)


def A_of_q(qq):
    if qq <= 0.5:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = (lo + hi)/2
        if (4*mid + 2*(1-mid**2))/(mid + 4*(1-mid**2)) < qq:
            lo = mid
        else:
            hi = mid
    return (lo + hi)/2


beta = 0.5
C1v = beta**2/(2*(1-beta))
bell_ok = True
for qq in [0.1, 0.3, 0.5, 0.52, 0.6, 0.75, 0.9]:
    C = 0.0
    for it in range(400):
        f = lambda x: -x*x/2 + beta*(2*qq-1)*x + beta*(x*x*qq*C1v + (1 - x*x)*C)
        xb, val = argmax_float(f)
        if abs(val - C) < 1e-16:
            break
        C = val
    if abs(xb - A_of_q(qq)) > 1e-6:
        bell_ok = False
        print("  Bellman", qq, xb, A_of_q(qq))
report("Bellman maximizer equals the root of the stated equation (zero for q <= 1/2)", bell_ok)
# uniqueness: target has one positive root on (0,1) for q > 1/2
uq = True
for qq in [0.501, 0.55, 0.7, 0.95]:
    vals = [(4-qq)*x - 2*(2*qq-1)*(1-x*x) for x in xs]
    if sum(1 for i in range(1, len(vals)) if (vals[i] > 0) != (vals[i-1] > 0)) != 1:
        uq = False
report("one sign change of the derivative on (0,1) for q > 1/2", uq)

# 4. long-run moments as q -> 1/2
mom_ok = True
prev = None
for k in [2, 3, 4, 5]:
    qq = 0.5 + 10**-k
    A = A_of_q(qq)
    hz = A*A
    n = int(1/A)
    r = 1 - hz
    m1 = A*(1 - r**n)/hz + (1 - n*A)*r**n
    m2 = sum((2*j+1)*A*A*r**j for j in range(n)) + (1 - n*n*A*A)*r**n
    lim1, lim2 = 0.5 + 0.5*m1, 0.5 + 0.5*m2
    rev = 1 - r**math.ceil(1/A)
    if not (lim1 < 1 and lim2 < 1 and rev <= hz*math.ceil(1/A) + 1e-15):
        mom_ok = False
    if prev is not None and not (lim1 > prev[0] and lim2 > prev[1]):
        mom_ok = False
    prev = (lim1, lim2)
    print("  q-1/2 = 1e-%d: A = %.6e, A/(8/7 (q-1/2)) = %.6f, moments %.8f %.8f" % (k, A, A/(8/7*10**-k), lim1, lim2))
report("long-run moments below one and increasing to one as q -> 1/2", mom_ok and prev[0] > 0.999 and prev[1] > 0.999)


# 5. exact finite-date formula against simulation
def formula_T(T, A):
    hz = A*A
    tot = F(0)
    for j in range(1, T):
        pj = hz*(1-hz)**(j-1)
        tot += pj*(F(1, 2)*min(F(1), A*j) + F(1, 2)*min(F(1), A*j + F(T-j, 2)))
    tot += (1-hz)**(T-1)*min(F(1), A*T)
    return tot


def simulate_T(T, A):
    hz = A*A
    tot = F(0)
    for theta in [-1, 1]:
        for outcome in itertools.product([0, 1], repeat=T):
            prob = F(1, 2)
            S = F(0)
            informed = False
            for t in range(T):
                act = (F(1, 2) if theta == 1 else F(0)) if informed else A
                S = min(F(1), S + act)
                hh = act*act if not informed else F(0)   # tests irrelevant once informed
                if not informed:
                    prob *= hh if outcome[t] else 1 - hh
                    informed = bool(outcome[t])
                elif outcome[t]:
                    prob = F(0)
            tot += prob*S
    return tot


fin_ok = True
for A in [F(1, 10), F(1, 5), F(2, 7), F(1, 2)]:
    for T in range(1, 9):
        v = formula_T(T, A)
        if v != simulate_T(T, A) or v > T*A + T*A*A:
            fin_ok = False
            print("  finite", A, T)
report("finite-date formula equals simulation and is at most TA + TA^2 (exact)", fin_ok)

# 6. passive test
qs, bs = sp.symbols('q beta', positive=True)
Np = a**2 - 2*bs*(2*qs-1)*a + bs**2*qs
report("passive test: unconstrained minimizer of N is beta(2q-1); at beta=1/2 it is q-1/2",
       sp.solve(sp.diff(Np, a), a) == [bs*(2*qs-1)])
k = sp.symbols('k', integer=True, positive=True)
Et2 = sp.summation(k**2*sp.Rational(1, 2)**k, (k, 1, sp.oo))
report("E tau^2 = 6 for a geometric time with success probability 1/2", Et2 == 6)
pas_ok = True
for delta in [F(1, 100), F(1, 20), F(1, 7), F(1, 4), F(9, 20)]:
    K = int(1/delta) + 1
    m1 = sum((F(1, 2)**kk*min(F(1), delta*kk) for kk in range(1, K + 1)), F(0)) + F(1, 2)**K
    m2 = sum((F(1, 2)**kk*min(F(1), delta*kk)**2 for kk in range(1, K + 1)), F(0)) + F(1, 2)**K
    if not (m1 <= 2*delta and m1/2 <= delta and m2/2 <= 3*delta**2):
        pas_ok = False
report("passive: E min(1,delta tau) <= 2 delta, long-run mean gap <= delta, second-moment gap <= 3 delta^2", pas_ok)

# 7. dead zone
random.seed(77)
dz_ok = True
for trial in range(300):
    bt = random.uniform(0.05, 0.98)
    a0 = random.uniform(0.02, 0.98)
    eta = random.uniform(0.01, 1.0)
    qmax = min(a0/(2*bt), (1-bt)*a0**2/(4*bt**2), 1.0)
    qq = qmax*random.uniform(0.001, 0.999)
    hz = lambda x: eta*max(x - a0, 0.0)
    ratio = lambda x: (x*x - 2*bt*qq*x + bt**2*qq)/(2*(1 - bt + bt*hz(x)))
    grid = [i/20000 for i in range(20001)]
    best = min(grid, key=ratio)
    Delta = ratio(bt*qq)
    above = min(ratio(x) for x in grid if x >= a0)
    if not (abs(best - bt*qq) <= 1/20000 and Delta < a0**2/8 <= above + 1e-15 and hz(bt*qq) == 0):
        dz_ok = False
        print("  dead zone", bt, a0, eta, qq)
report("dead-zone test: unique optimum beta q below the threshold, never tests (300 random cases)", dz_ok)

print("RESULT: PASS" if ok else "RESULT: FAIL")
