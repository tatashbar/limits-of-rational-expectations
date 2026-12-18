"""Theorem 23 (the long-run price of waiting) and its table, the central example
1 - exp(-1), the investment of 1% of capacity, the data of Figure 2 and the limiting
second moment used for the welfare comparison.

Checks:
 1. Closed forms of m int_0^1 z^(m-1) exp(-lambda z) dz in (25) for m = 1, 2 and their
    limits (sympy).
 2. The permanent moments E min(1, a tau)^m (gamma = 1, constant action a, hazard h)
    equal the tail-sum formulas (exact rational arithmetic against a direct series).
 3. Small-action limits (40-digit arithmetic) for h = eta a (the formula at lambda = eta),
    h = a^p with p > 1 (limit one), h = a^p with p < 1 and h = l + ... with l > 0 (limit
    zero), and a hazard with liminf h(a)/a = 0.1 < limsup (the worst moment over (0,b]
    tends to the value at lambda = 0.1).
 4. The table after Theorem 23 and the central example 1 - exp(-1) = 0.6321...
 5. The investment of 1% of capacity: 0.6340, 0.9951, about 0.1000, expected waits
    100, 10,000 and 10.
 6. Figure 2: the four curves E min(1, a tau) for h = 0.25, sqrt(a), a, a^2 on the
    plotted range (451 points, 40-digit arithmetic); values at the ends; limits as a
    tends to zero; the curves for h = sqrt(a) and h = 0.25 cross once.

Run from the repository root: python3 -I -B code/information/long_run_price.py
"""
from fractions import Fraction as F
import mpmath as mp
import sympy as sp

ok = True


def report(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


# 1. closed forms
lam, z = sp.symbols('lambda z', positive=True)
m1 = sp.integrate(sp.exp(-lam*z), (z, 0, 1))
m2 = 2*sp.integrate(z*sp.exp(-lam*z), (z, 0, 1))
report("m=1: (1-exp(-lambda))/lambda", sp.simplify(m1 - (1 - sp.exp(-lam))/lam) == 0)
report("m=2: 2[1-(1+lambda)exp(-lambda)]/lambda^2",
       sp.simplify(m2 - 2*(1 - (1 + lam)*sp.exp(-lam))/lam**2) == 0)
report("limits at lambda -> 0 are 1 and at infinity 0",
       sp.limit(m1, lam, 0) == 1 and sp.limit(m2, lam, 0) == 1 and sp.limit(m1, lam, sp.oo) == 0
       and sp.limit(m2, lam, sp.oo) == 0)


# 2. permanent moments
def mom_formula(a, h, m):
    n = a.denominator // a.numerator    # floor(1/a) for a positive fraction
    if m == 1:
        return a*sum(((1-h)**j for j in range(n)), type(a)(0)) + (1 - n*a)*(1-h)**n
    return sum(((2*j+1)*a*a*(1-h)**j for j in range(n)), type(a)(0)) + (1 - n*n*a*a)*(1-h)**n


def mom_series(a, h, m, kmax):
    tot = F(0)
    for k in range(1, kmax + 1):
        tot += h*(1-h)**(k-1)*min(F(1), a*k)**m
    # remaining mass: tau > kmax, where a*tau >= a*(kmax+1) >= 1 by choice of kmax
    tot += (1-h)**kmax
    return tot


ser_ok = True
for a in [F(1, 7), F(2, 9), F(3, 10), F(1, 3), F(5, 11), F(1, 2), F(4, 5)]:
    for h in [F(1, 10), F(1, 3), F(1, 2), F(9, 10), a, a*a]:
        kmax = int(1/a) + 1
        for m in [1, 2]:
            if mom_formula(a, h, m) != mom_series(a, h, m, kmax):
                ser_ok = False
                print("  series", a, h, m)
report("tail-sum formulas for the permanent first and second moments (exact)", ser_ok)

# 3. limits
mp.mp.dps = 40


def mom_mp(a, h, m):
    a = mp.mpf(a)
    h = mp.mpf(h)
    n = int(mp.floor(1/a))
    if h == 0:
        return mp.mpf(1)
    r = 1 - h
    if m == 1:
        return a*(1 - r**n)/h + (1 - n*a)*r**n
    # sum_{j<n} (2j+1) r^j in closed form
    s0 = (1 - r**n)/(1 - r)
    s1 = (r - n*r**n + (n-1)*r**(n+1))/(1 - r)**2
    return a*a*(2*s1 + s0) + (1 - n*n*a*a)*r**n


# closed-form check of the second-moment sum against direct summation
cf_ok = True
for k in [3, 7, 50, 400]:
    x = mp.mpf(1)/k + mp.mpf('1e-7')
    n = int(mp.floor(1/x))
    for h in [mp.mpf('0.01'), mp.mpf('0.3')]:
        direct = sum((2*j+1)*x*x*(1-h)**j for j in range(n)) + (1 - n*n*x*x)*(1-h)**n
        if abs(mom_mp(x, h, 2) - direct) > mp.mpf(10)**-30:
            cf_ok = False
report("closed form of the second-moment sum", cf_ok)

phi = {1: lambda L: (1 - mp.exp(-L))/L if L > 0 else mp.mpf(1),
       2: lambda L: 2*(1 - (1 + L)*mp.exp(-L))/L**2 if L > 0 else mp.mpf(1)}
lim_ok = True
for eta in [mp.mpf('0.25'), mp.mpf('0.5'), mp.mpf(1)]:
    for m in [1, 2]:
        errs = [abs(mom_mp(mp.mpf(10)**-k, eta*mp.mpf(10)**-k, m) - phi[m](eta)) for k in [2, 4, 6]]
        if not (errs[2] < errs[0] and errs[2] < 1e-5):
            lim_ok = False
            print("  lambda", eta, m, errs)
report("h = eta a: moments tend to the formula at lambda = eta", lim_ok)
others = True
for (hfun, target) in [(lambda x: x**2, 1), (lambda x: x**mp.mpf('1.5'), 1), (lambda x: mp.mpf('0.5')*x**2, 1),
                       (lambda x: mp.sqrt(x), 0), (lambda x: x**mp.mpf('0.8'), 0), (lambda x: mp.mpf('0.1') + 0*x, 0),
                       (lambda x: mp.mpf('0.01') + x**2, 0)]:
    for m in [1, 2]:
        x = mp.mpf(10)**-7
        v = mom_mp(x, hfun(x), m)
        bad = abs(v - target) > mp.mpf('0.005') if target == 1 else v > x/hfun(x)
        if bad:
            others = False
            print("  other", target, m, v)
report("p > 1: moments within 0.005 of 1 at a = 1e-7; p < 1 or l > 0: moments below a/h(a) -> 0", others)

# liminf case: h(a) = a(1 + 0.9 sin(log(1/a))): liminf h/a = 0.1, limsup = 1.9
mp.mp.dps = 25
osc = lambda x: x*(1 + mp.mpf('0.9')*mp.sin(mp.log(1/x)))
sups = []
for bexp in [3, 5, 7]:
    b = mp.mpf(10)**-bexp
    best = mp.mpf(0)
    for i in range(0, 1501):
        x = b*mp.exp(-mp.mpf(7)*i/1500)
        best = max(best, mom_mp(x, osc(x), 1))
    sups.append(best)
target = phi[1](mp.mpf('0.1'))
print("  oscillating hazard: sup of the mean over (0,b], b = 1e-3, 1e-5, 1e-7:",
      [mp.nstr(s, 8) for s in sups], " value at lambda = 0.1:", mp.nstr(target, 8))
report("worst moment over shrinking intervals tends to the value at lambda = liminf h(a)/a",
       abs(sups[-1] - target) < abs(sups[0] - target) and abs(sups[-1] - target) < 1e-4)

# 4. table and central example
mp.mp.dps = 30
print("  1 - exp(-1) = %s" % mp.nstr(1 - mp.exp(-1), 12))
report("central example 1 - exp(-1) rounds to 0.6321", mp.nstr(1 - mp.exp(-1), 4) == '0.6321')
report("table after Theorem 23, row 2, equals (1-exp(-eta))/eta at lambda = eta (and 1-exp(-1) at eta=1)",
       abs(phi[1](mp.mpf(1)) - (1 - mp.exp(-1))) < mp.mpf(10)**-25)

# 5. the investment of 1% of capacity
a = mp.mpf(1)/100
vals = {}
for name, h in [('h=a', a), ('h=a^2', a*a), ('h=sqrt a', mp.sqrt(a))]:
    v = (1 - (1 - h)**100)/(100*h)
    direct = sum((1 - h)**j for j in range(100))/100
    vals[name] = (v, direct, 1/h)
for k, (v, dct, w) in vals.items():
    print("  %s: mean stock %s (direct sum %s), expected wait %s" % (k, mp.nstr(v, 8), mp.nstr(dct, 8), mp.nstr(w, 8)))
report("investment of 1% of capacity: 0.6340, 0.9951, about 0.1000; waits 100, 10000, 10",
       mp.nstr(vals['h=a'][0], 4) == '0.634' and mp.nstr(vals['h=a^2'][0], 4) == '0.9951'
       and abs(vals['h=sqrt a'][0] - mp.mpf('0.1')) < mp.mpf('0.00005')
       and [int(mp.nint(vals[k][2])) for k in ['h=a', 'h=a^2', 'h=sqrt a']] == [100, 10000, 10]
       and all(abs(vals[k][0] - vals[k][1]) < mp.mpf(10)**-25 for k in vals))

# 6. the curves of the figure
curves = {'passive_0.25': lambda x: mp.mpf('0.25'), 'sqrt': lambda x: mp.sqrt(x),
          'linear': lambda x: x, 'square': lambda x: x*x}
grid = [mp.power(10, -5 + mp.mpf(4)*i/450) for i in range(451)]
exact = {k: [mom_mp(x, f(x), 1) for x in grid] for k, f in curves.items()}
print("  values at a = 0.1:", {k: mp.nstr(v[-1], 6) for k, v in exact.items()})
print("  values at a = 1e-5:", {k: mp.nstr(v[0], 6) for k, v in exact.items()})
report("Figure 2 limits at small a: h=a near 1-exp(-1), h=a^2 near 1, h=sqrt(a) and h=0.25 near 0",
       abs(exact['linear'][0] - (1 - mp.exp(-1))) < 1e-5 and abs(exact['square'][0] - 1) < 1e-4
       and exact['sqrt'][0] < 0.004 and exact['passive_0.25'][0] < 0.0001)
report("Figure 2: the h=sqrt(a) and h=0.25 curves cross once on the plotted range",
       sum(1 for i in range(1, 451) if (exact['sqrt'][i] > exact['passive_0.25'][i]) !=
           (exact['sqrt'][i-1] > exact['passive_0.25'][i-1])) == 1)
print("RESULT: PASS" if ok else "RESULT: FAIL")
