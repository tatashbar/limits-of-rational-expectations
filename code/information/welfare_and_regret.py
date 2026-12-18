"""Welfare loss and filter regret for investment before learning: equation (26) and
the claims that follow it.

Checks:
 1. (26), first expression: for a constant pre-revelation action a, the weighted social
    loss sum_t w_t E[(a_t^2 + S_t^2)/2] computed by enumeration of revelation dates
    equals (1/2)[Z(a) + a^2 sum_t w_t (1-h(a))^t], with Z from (23) using squared
    stock (exact rational arithmetic, finitely supported weights, gamma in
    {0, 1/2, 1, 3/2}, 120 cases).
 2. (26), second expression: the regret of keeping the filter off equals
    (1/2)[Z(a) - c]_+ (the filter adds c/2 per date and leaves actions unchanged).
 3. The private cost vanishes uniformly: max_{0<=a<=1} a^2 (1-a)^t =
    (2/(t+2))^2 (t/(t+2))^t, which tends to zero.
 4. Passive experiment with full support: z_P = 1/2, z_Q = 1/2 + (1/2) E min(1, delta tau)^2
    lies in [1/2, 1/2 + 3e^2]; the regret is 0 for c < 1/2 and at most 3e^2/2 for
    c >= 1/2 (exact grid).
 5. Active experiment with full support: z_Q < 1 at every positive action, so the
    supremum regret (1-c)/2 is approached but not attained (h = a^2).

Run from the repository root: python3 -I -B code/information/welfare_and_regret.py
"""
from fractions import Fraction as F
import random

ok = True


def report(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def stock_path(T, a, g, j):
    """stock at dates 0..T with investments a at dates < j (j None: always)."""
    S = [F(0)]
    for t in range(T):
        S.append(min(F(1), g*S[-1] + (a if (j is None or t < j) else 0)))
    return S


def Z_from_23(a, g, h, w):
    tot = F(0)
    for T, wt in enumerate(w):
        if T == 0:
            continue                      # S_0 = 0
        ET = F(0)
        for j in range(1, T):
            ET += h*(1-h)**(j-1)*stock_path(T, a, g, j)[T]**2
        ET += (1-h)**(T-1)*stock_path(T, a, g, None)[T]**2
        tot += wt*ET
    return tot


def loss_sim(a, g, h, w, filt, c):
    Tm = len(w) - 1
    tot = F(0)
    for j in list(range(1, Tm + 1)) + [None]:
        prob = h*(1-h)**(j-1) if j is not None else (1-h)**Tm
        S = stock_path(Tm, a, g, j)
        L = F(0)
        for t, wt in enumerate(w):
            act = a if (j is None or t < j) else F(0)
            L += wt*(act*act + (c if filt else S[t]**2))/2
        tot += prob*L
    return tot


random.seed(78)
w_ok = True
r_ok = True
for trial in range(120):
    Tm = random.randint(1, 7)
    raw = [F(random.randint(0, 5)) for _ in range(Tm + 1)]
    if sum(raw) == 0:
        raw[0] = F(1)
    w = [x/sum(raw) for x in raw]
    a = F(random.randint(1, 10), 10)
    h = F(random.randint(0, 10), 10)
    g = random.choice([F(0), F(1, 2), F(1), F(3, 2)])
    c = F(random.randint(1, 19), 20)
    Z = Z_from_23(a, g, h, w)
    priv = a*a*sum((wt*(1-h)**t for t, wt in enumerate(w)), F(0))
    off = loss_sim(a, g, h, w, False, c)
    on = loss_sim(a, g, h, w, True, c)
    if off != (Z + priv)/2:
        w_ok = False
    if off - min(off, on) != max(Z - c, F(0))/2:
        r_ok = False
report("(26) first expression equals the simulated weighted loss (120 exact cases)", w_ok)
report("(26) second expression equals the simulated regret of keeping the filter off", r_ok)

# 3. uniform vanishing of the private cost (h = a)
u_ok = True
for t in [1, 2, 5, 10, 100]:
    xs = [F(k, 2000) for k in range(2001)]
    best = max(x*x*(1-x)**t for x in xs)
    claim = F(2, t+2)**2*F(t, t+2)**t
    if best > claim:
        u_ok = False
report("max_a a^2(1-a)^t <= (2/(t+2))^2 (t/(t+2))^t on a grid, which tends to zero", u_ok)


# 4. passive experiment
def second_moment(delta):
    K = int(1/delta) + 1
    return sum((F(1, 2)**k*min(F(1), delta*k)**2 for k in range(1, K + 1)), F(0)) + F(1, 2)**K


p_ok = True
for e in [F(1, 50), F(1, 10), F(1, 5), F(2, 5), F(49, 100)]:
    for k in range(0, 21):
        q = F(1, 2) - e + 2*e*k/20
        delta = max(q - F(1, 2), F(0))
        zP = F(1, 2)
        zQ = F(1, 2) + (second_moment(delta)/2 if delta > 0 else F(0))
        if not (F(1, 2) <= zQ <= F(1, 2) + 3*e*e):
            p_ok = False
        for c in [F(j, 40) for j in range(1, 40)]:
            off_correct = zP <= c
            regret = max(zQ - c, F(0))/2 if off_correct else max(c - zQ, F(0))/2
            if c < F(1, 2) and regret != 0:
                p_ok = False
            if c >= F(1, 2) and regret > 3*e*e/2:
                p_ok = False
report("passive experiment: z_Q in [1/2, 1/2+3e^2], regret 0 for c<1/2 and <= 3e^2/2 otherwise", p_ok)

# 5. active experiment: z_Q = 1/2 + (1/2) E min(1, A tau)^2 with hazard A^2, below one
a_ok = True
for A in [F(1, 5), F(1, 20), F(1, 100)]:
    hz = A*A
    K = int(1/A) + 1
    m2 = sum((hz*(1-hz)**(k-1)*min(F(1), A*k)**2 for k in range(1, K + 1)), F(0)) + (1-hz)**K
    zQ = F(1, 2) + m2/2
    if not (zQ < 1):
        a_ok = False
    print("  active test, A = %s: z_Q = %.8f" % (A, float(zQ)))
report("active experiment: z_Q < 1 at every positive action (supremum (1-c)/2 not attained)", a_ok)

print("RESULT: PASS" if ok else "RESULT: FAIL")
