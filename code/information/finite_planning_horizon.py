"""The finite planning horizon (investment before learning).

Checks (double precision, tolerances stated):
 1. Delta_j = min_a {N/2 + beta(1-h)Delta_{j-1}} equals q C_j(1) - C_j(q) from a direct
    backward Bellman recursion with terminal payoff theta k.
 2. The first-order expression g_j(a) = a - beta q - beta eta p a^(p-1) Delta_{j-1} has a
    single sign change on (0,1], and its root equals the Bellman maximizer A_j.
 3. beta q <= A_j <= A, A_j nondecreasing in j, and A_j tends to A.
 4. The finite-horizon path weights h(a_{j-1}) prod_{i<j-1}(1-h(a_i)) reproduce the
    simulated terminal stock (exact rational arithmetic, varying actions, 200 cases).
 5. At gamma = 1, h(a) = a, beta = 1/2: the finite-horizon terminal mean stock at a fixed
    prior approaches the stationary value E min(1, A tau) as the horizon grows (one case).

Run from the repository root: python3 -I -B code/information/finite_planning_horizon.py
"""
from fractions import Fraction as F
import itertools
import random

ok = True


def report(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def hf(x, l, eta, p):
    return l + eta*x**p if x > 0 else l


def argmin_float(f, grid=400):
    xs = [i/grid for i in range(grid + 1)]
    vals = [f(x) for x in xs]
    i = min(range(grid + 1), key=lambda k: vals[k])
    a0, b0 = xs[max(i-1, 0)], xs[min(i+1, grid)]
    g = (5**0.5 - 1)/2
    for _ in range(70):
        c1 = b0 - g*(b0 - a0)
        c2 = a0 + g*(b0 - a0)
        if f(c1) < f(c2):
            b0 = c2
        else:
            a0 = c1
    x = (a0 + b0)/2
    return x, f(x)


def bisect(fun, lo, hi, it=200):
    flo = fun(lo)
    for _ in range(it):
        mid = (lo + hi)/2
        if (fun(mid) < 0) == (flo < 0):
            lo = mid
        else:
            hi = mid
    return (lo + hi)/2


def stationary_A(q, beta, l, eta, p):
    d = 1 - beta + beta*l
    K = beta*eta
    G = lambda x: (x - beta*q)*(d + K*x**p) - K*p*x**(p-1)*(x*x - 2*beta*q*x + beta**2*q)/2
    if q == 0:
        return 0.0
    if eta == 0:
        return beta*q
    return bisect(G, beta*q, beta)


params = [(b, l, e, p) for b, l, e, p in itertools.product([0.5, 0.95], [0.0, 0.1], [0.6, 0.9],
                                                           [0.5, 1.0, 1.5, 2.0]) if l + e <= 1]
max_dgap = 0.0
max_agap = 0.0
order_ok = True
unique_ok = True
conv_ok = True
for (beta, l, eta, p) in params:
    for q in [0.1, 0.5, 0.9]:
        C1 = 0.0
        Cq = 0.0
        Dprev = 0.0
        A = stationary_A(q, beta, l, eta, p)
        Aprev = 0.0
        for j in range(1, 301):
            # direct Bellman with terminal payoff theta k
            f = lambda x: -(-x*x/2 + beta*q*x + beta*hf(x, l, eta, p)*q*C1 + beta*(1 - hf(x, l, eta, p))*Cq)
            xb, val = argmin_float(f)
            newCq = -val
            newC1 = beta**2/2 + beta*C1
            # gap recursion
            fg = lambda x: (x*x - 2*beta*q*x + beta**2*q)/2 + beta*(1 - hf(x, l, eta, p))*Dprev
            g = lambda x: x - beta*q - beta*eta*p*x**(p-1)*Dprev
            Aj = bisect(g, beta*q, 1.0) if g(beta*q) < 0 else beta*q
            Dj = fg(Aj)
            if j <= 40:
                xs = [i/1000 for i in range(1, 1001)]
                sg = [g(x) > 0 for x in xs]
                if sum(1 for i in range(1, 1000) if sg[i] != sg[i-1]) > 1:
                    unique_ok = False
            max_dgap = max(max_dgap, abs((q*newC1 - newCq) - Dj))
            max_agap = max(max_agap, abs(xb - Aj))
            if not (beta*q - 1e-12 <= Aj <= A + 1e-9 and Aj >= Aprev - 1e-12):
                order_ok = False
            C1, Cq, Dprev, Aprev = newC1, newCq, Dj, Aj
        if abs(Aprev - A) > 1e-6:
            conv_ok = False
            print("  no convergence", beta, l, eta, p, q, Aprev, A)
print("  max |Delta_j (recursion) - Delta_j (Bellman)| = %.2e ; max |A_j - Bellman argmax| = %.2e" % (max_dgap, max_agap))
report("gap recursion with terminal payoff theta k", max_dgap < 1e-9)
report("Bellman maximizer equals the first-order root", max_agap < 1e-5)
report("first-order expression has one sign change on (0,1]", unique_ok)
report("beta q <= A_j <= A and A_j nondecreasing", order_ok)
report("A_j -> A (|A_300 - A| < 1e-6)", conv_ok)

# 4. path weights with varying actions, exact
random.seed(5)
w_ok = True
for trial in range(200):
    T = random.randint(1, 8)
    g = random.choice([F(0), F(1, 2), F(1), F(3, 2)])
    acts = [F(random.randint(1, 9), 10) for _ in range(T)]
    hs = [F(random.randint(0, 9), 10) for _ in range(T)]
    # weights formula
    tot = F(0)
    for j in range(1, T + 1):
        if j < T:
            w = hs[j-1]
            for i in range(j-1):
                w *= (1 - hs[i])
        else:
            w = F(1)
            for i in range(T-1):
                w *= (1 - hs[i])
        S = F(0)
        for t in range(T):
            S = min(F(1), g*S + (acts[t] if t < j else 0))
        tot += w*S
    # simulation over all test outcome sequences
    tot2 = F(0)
    for outcome in itertools.product([0, 1], repeat=T):
        prob = F(1)
        revealed = False
        S = F(0)
        for t in range(T):
            act = 0 if revealed else acts[t]
            S = min(F(1), g*S + act)
            if not revealed:
                prob *= hs[t] if outcome[t] else (1 - hs[t])
                revealed = bool(outcome[t])
            elif outcome[t]:
                prob = F(0)
        tot2 += prob*S
    if tot != tot2:
        w_ok = False
report("finite-horizon path weights reproduce the simulated terminal stock (200 exact cases)", w_ok)

# 5. convergence of the finite-horizon terminal mean at gamma = 1
beta, l, eta, p, q = 0.5, 0.0, 1.0, 1.0, 0.2
A = stationary_A(q, beta, l, eta, p)
n = int(1/A)
stat = A*(1 - (1-A)**n)/A + (1 - n*A)*(1-A)**n
vals = []
for T in [20, 80, 320, 1280]:
    D = [0.0]
    Aj = [0.0]
    for j in range(1, T + 1):
        Dp = D[-1]
        g = lambda x: x - beta*q - beta*eta*p*x**(p-1)*Dp
        a = bisect(g, beta*q, 1.0) if g(beta*q) < 0 else beta*q
        Aj.append(a)
        D.append((a*a - 2*beta*q*a + beta**2*q)/2 + beta*(1 - a)*Dp)
    acts = [Aj[T - i] for i in range(T)]
    # E S_T = E min(1, sum of actions through the revealing one)
    surv = 1.0
    cum = 0.0
    tot = 0.0
    for j in range(1, T + 1):
        cum += acts[j-1]
        if j < T:
            tot += surv*acts[j-1]*min(1.0, cum)
            surv *= (1 - acts[j-1])
        else:
            tot += surv*min(1.0, cum)
    vals.append(tot)
print("  stationary E min(1,A tau) = %.10f; finite-horizon values:" % stat, ["%.10f" % v for v in vals])
report("finite-horizon terminal mean converges to the stationary value",
       abs(vals[-1] - stat) < 1e-6 and abs(vals[-1] - stat) <= abs(vals[0] - stat))

print("RESULT: PASS" if ok else "RESULT: FAIL")
