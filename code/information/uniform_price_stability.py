"""Theorem 22 (uniform price stability) and the limits of depreciation, accumulation and
growth that follow it.

Checks:
 1. The two bounds behind criterion (24): for gamma <= 1 and a constant action a
    with hazard h, u = max(1-gamma, h):
    E S_T <= min(1, a/u) for T = 1..24 (exact rational arithmetic, 300 random cases; the
    bound for all T is the argument of the proof) and E S_T >= min(1, a/u)/8 at
    T = floor(1/(2u)) + 1 (exact).
 2. beta_- e <= A(e) <= beta_+ [e + sqrt(e/(1-beta_+))] for power technologies
    (40-digit root of G, 400 random members).
 3. With no tests, gamma_k = 1-1/k and e_k = 1/k the limiting stock is beta; for
    gamma > 1 a single positive investment saturates the stock; for gamma < 1 and
    positive hazard the maximal expected stock tends to zero as T grows (illustration).

Run from the repository root: python3 -I -B code/information/uniform_price_stability.py
"""
from fractions import Fraction as F
import random
import mpmath as mp

ok = True


def report(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def ES(T, a, g, h):
    tot = F(0)
    for j in list(range(1, T)) + [None]:
        prob = h*(1-h)**(j-1) if j is not None else (1-h)**(T-1)
        S = F(0)
        for t in range(T):
            S = min(F(1), g*S + (a if (j is None or t < j) else 0))
        tot += prob*S
    return tot


random.seed(18)
upper_ok = True
lower_ok = True
ntest = 0
for trial in range(300):
    g = F(random.randint(0, 20), 20)
    a = F(random.randint(1, 40), 40)
    h = F(random.randint(0, 20), 20)
    u = max(1 - g, h)
    bound = F(1) if u == 0 else min(F(1), a/u)
    for T in range(1, 25):
        if ES(T, a, g, h) > bound:
            upper_ok = False
            print("  upper", g, a, h, T)
    if u > 0:
        T = int(1/(2*u)) + 1
        if T <= 60:
            ntest += 1
            if ES(T, a, g, h) < bound/8:
                lower_ok = False
                print("  lower", g, a, h, T)
    else:
        # u = 0: gamma = 1 and h = 0, stock reaches one
        T = int(1/a) + 2
        if ES(T, a, g, h) != 1:
            lower_ok = False
report("E S_T <= min(1, a/u) for T <= 24 on 300 random exact cases", upper_ok)
report("E S_T >= min(1, a/u)/8 at T = floor(1/(2u))+1 (%d exact cases)" % ntest, lower_ok)

# 2. bounds on A(e)
mp.mp.dps = 40


def Aopt(q, beta, l, eta, p):
    d = 1 - beta + beta*l
    K = beta*eta
    G = lambda x: (x - beta*q)*(d + K*mp.power(x, p)) - K*p*mp.power(x, p-1)*(x*x - 2*beta*q*x + beta**2*q)/2
    lo, hi = beta*q, mp.mpf(beta)
    if G(lo) >= 0:
        return lo
    for _ in range(200):
        mid = (lo + hi)/2
        if G(mid) < 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi)/2


bnd_ok = True
worst = mp.mpf(0)
for trial in range(400):
    bm = mp.mpf(random.uniform(0.05, 0.95))
    bp = bm + (mp.mpf('0.99') - bm)*mp.mpf(random.random())
    beta = bm + (bp - bm)*mp.mpf(random.random())
    l = mp.mpf(random.choice([0, 0, random.random()*0.5]))
    eta = (1 - l)*mp.mpf(random.random())
    p = mp.mpf(random.choice([random.uniform(0.05, 2), 1, 2]))
    e = mp.power(10, -mp.mpf(random.uniform(0.1, 8)))
    A = Aopt(e, beta, l, eta, p)
    up = bp*(e + mp.sqrt(e/(1 - bp)))
    if not (bm*e <= A <= up):
        bnd_ok = False
        print("  A bound", bm, bp, beta, l, eta, p, e, A)
    worst = max(worst, A/up)
print("  largest A(e)/upper bound seen: %s" % mp.nstr(worst, 6))
report("beta_- e <= A(e) <= beta_+[e + sqrt(e/(1-beta_+))] on 400 random members", bnd_ok)

# 3. depreciation, accumulation and growth
beta = F(1, 2)
lim_ok = True
for k in [2, 5, 10, 100, 1000]:
    g = 1 - F(1, k)
    e = F(1, k)
    a = beta*e                       # A(e) = beta e without tests
    limit = min(F(1), a/(1 - g))     # S_T -> min(1, a/(1-gamma))
    if limit != beta:
        lim_ok = False
report("no tests, gamma_k = 1-1/k, e_k = 1/k: limiting stock equals beta", lim_ok)

sat_ok = True
for g in [F(11, 10), F(3, 2), F(2)]:
    a = F(1, 1000)
    S = a                            # one investment, revealed at once
    t = 1
    while S < 1 and t < 10000:
        S = min(F(1), g*S)
        t += 1
    if S != 1:
        sat_ok = False
report("gamma > 1: one positive investment followed by revelation saturates the stock", sat_ok)

# expected stock maximum tends to zero for gamma < 1 and positive hazard (h = a), B = 0.3
mp.mp.dps = 20
vals = []
for T in [10, 100, 1000, 10000]:
    best = mp.mpf(0)
    for k in range(1, 301, 3):
        a = mp.mpf(k)/1000
        g = mp.mpf('0.9')
        h = a
        # E S_T by summing over revelation dates in closed form for gamma<1 without saturation (a/(1-g) can exceed 1: cap)
        tot = mp.mpf(0)
        surv = mp.mpf(1)
        for j in range(1, T):
            sm = min(1, a*(1 - g**j)/(1 - g))
            tot += surv*h*min(1, g**(T-j)*sm)
            surv *= (1 - h)
            if surv < mp.mpf(10)**-25:
                break
        tot += (1 - h)**(T-1)*min(1, a*(1 - g**T)/(1 - g))
        best = max(best, tot)
    vals.append(best)
print("  gamma = 0.9, h = a, actions in (0, 0.3]: max E S_T at T = 10, 100, 1000, 10000:", [mp.nstr(v, 6) for v in vals])
report("for gamma < 1 with positive hazard the maximal expected stock falls toward zero",
       vals[0] > vals[1] > vals[2] > vals[3] and vals[3] < mp.mpf('0.01'))

print("RESULT: PASS" if ok else "RESULT: FAIL")
