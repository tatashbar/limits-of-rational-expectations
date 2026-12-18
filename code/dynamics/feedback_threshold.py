"""Checks for Section 11 (Theorem 6) and Section 12.

Recursion (6):  r+ = m + (1-m) H(r),  m+ = (1-a) m + a J(r),  H = A r, J = C r.
1. The extremal construction of (6) (p = x* = 0, targets H_i and 1, q_0 = delta,
   s = J) reproduces (6) exactly (rational arithmetic).
2. Theorem 6 on random irreducible K = A + C: rho(K) <= 1 gives paths -> 0;
   rho(K) > 1 gives the same positive limit (R, C R) from different seeds, with
   R = K R - (A R)(C R).
3. Section 12: R_i = (gamma+eta-1)/(gamma eta); gamma = 3/4, eta = 1/2, a = 1/2 gives
   (2/3, 1/3) from one mistaken agent; eta = 1/4 gives 0; a = 1 with C = I/2 has
   the exact 2-cycle; the two iterated limits 2/3 and 0.
4. Small repeated contamination b = t u: limits r/t -> (I-K)^{-1} u (rho < 1),
   r/sqrt(t) -> v sqrt(w'u / w'((Av)(Cv))) (rho = 1), r -> R (rho > 1).
"""
from fractions import Fraction as Fr
import random

import numpy as np

random.seed(5)
np.random.seed(5)
ok = True


def step(r, m, A, C, a, b=None):
    if b is None:
        rep = C @ r
    else:
        rep = b + (1 - b) * (C @ r)
    return m + (1 - m) * (A @ r), (1 - a) * m + a * rep


# ---------- 1. construction ---------------------------------------------
for trial in range(50):
    n = 3
    A = [[Fr(0) if i == j else Fr(random.randint(0, 3), 9) for j in range(n)] for i in range(n)]
    C = [[Fr(random.randint(0, 3), 9) for j in range(n)] for i in range(n)]
    a = [Fr(random.randint(1, 4), 4) for _ in range(n)]
    delta = [Fr(random.randint(0, 5), 10) for _ in range(n)]
    Hf = lambda v: [sum(A[i][j] * v[j] for j in range(n)) for i in range(n)]
    Jf = lambda v: [sum(C[i][j] * v[j] for j in range(n)) for i in range(n)]
    # economy: x* = 0, objective p = 0; agent i: bit 0 -> target H_i(x), bit 1 -> target 1
    x = [Fr(0)] * n
    q = list(delta)
    r = [Fr(0)] * n
    m = list(delta)
    for t in range(12):
        Hx = Hf(x)
        xn = [q[i] * 1 + (1 - q[i]) * Hx[i] for i in range(n)]      # unit stakes
        s = Jf(x)                                                   # reported shares
        qn = [(1 - a[i]) * q[i] + a[i] * s[i] for i in range(n)]
        Hr, Jr = Hf(r), Jf(r)
        rn = [m[i] + (1 - m[i]) * Hr[i] for i in range(n)]
        mn = [(1 - a[i]) * m[i] + a[i] * Jr[i] for i in range(n)]
        x, q, r, m = xn, qn, rn, mn
        if x != r or q != m:
            ok = False
            print("construction does not reproduce (6)")
print("[1] extremal learning economy reproduces recursion (6) exactly (50 instances, 12 dates)")


# ---------- 2. Theorem 6 on random networks ----------------------------------
def run(r, m, A, C, a, T=20000, b=None):
    for _ in range(T):
        r, m = step(r, m, A, C, a, b)
    return r, m


cnt_sup = cnt_sub = 0
for trial in range(150):
    n = random.randint(2, 4)
    while True:
        A = np.random.rand(n, n) * (np.random.rand(n, n) < 0.6)
        np.fill_diagonal(A, 0)
        C = np.random.rand(n, n) * (np.random.rand(n, n) < 0.6)
        if (A.sum(1) > 0).all() and (C.sum(1) > 0).all():
            K = A + C
            P = np.linalg.matrix_power(np.eye(n) + (K > 0), n)
            if (P > 0).all():
                break
    A = A / A.sum(1, keepdims=True) * np.random.uniform(0.05, 1, (n, 1))
    C = C / C.sum(1, keepdims=True) * np.random.uniform(0.05, 1, (n, 1))
    a = np.random.uniform(0.1, 1, n)
    a[random.randrange(n)] = random.uniform(0.1, 0.9)  # at least one a_i < 1
    rho = max(abs(np.linalg.eigvals(A + C)))
    if abs(rho - 1) < 0.05:
        continue
    seeds = [(np.zeros(n), np.eye(n)[random.randrange(n)] * 1e-3),
             (np.ones(n), np.ones(n)),
             (np.random.rand(n), np.random.rand(n))]
    lims = [run(r0, m0, A, C, a) for r0, m0 in seeds]
    if rho < 1:
        cnt_sub += 1
        if max(np.max(l[0]) + np.max(l[1]) for l in lims) > 1e-8:
            ok = False
            print("subcritical path does not vanish", rho)
    else:
        cnt_sup += 1
        R = lims[0][0]
        for l in lims:
            if np.max(np.abs(l[0] - R)) > 1e-9 or np.max(np.abs(l[1] - C @ R)) > 1e-9:
                ok = False
                print("different limits", rho)
        res = np.max(np.abs(R - ((A + C) @ R - (A @ R) * (C @ R))))
        if res > 1e-10 or R.min() <= 0:
            ok = False
            print("limit is not a positive root of (7)")
print(f"[2] Theorem 6: {cnt_sub} subcritical cases vanish, {cnt_sup} supercritical cases "
      f"converge to one positive root of (7) from three seeds")

# ---------- 3. Section 12 ---------------------------------------------------
E = np.array([[0.0, 1.0], [1.0, 0.0]])
gam, eta = Fr(3, 4), Fr(1, 2)
R = (gam + eta - 1) / (gam * eta)
if R != Fr(2, 3) or eta * R != Fr(1, 3):
    ok = False
# exact root of (7) for the symmetric pair
if (gam + eta) * R - (gam * R) * (eta * R) != R:
    ok = False
A, C, a = 0.75 * E, 0.5 * E, np.array([0.5, 0.5])
r, m = run(np.zeros(2), np.array([1e-6, 0.0]), A, C, a, T=5000)
print(f"[3] gamma=3/4, eta=1/2, a=1/2, one mistaken agent (delta=1e-6): limit r={r}, m={m}")
if np.max(np.abs(r - 2 / 3)) > 1e-9 or np.max(np.abs(m - 1 / 3)) > 1e-9:
    ok = False
# iterated limits: at fixed t the path tends to zero with delta
for T in [5, 50]:
    r, m = run(np.zeros(2), np.array([1e-12, 1e-12]), A, C, a, T=T)
    if np.max(r) > 1e-6:
        ok = False
print("    at fixed dates (5, 50) with delta = 1e-12 the action error stays below 1e-6")
# eta = 1/4: critical, paths go to zero (slowly)
C2 = 0.25 * E
r, m = run(np.zeros(2), np.array([0.5, 0.5]), A, C2, a, T=200000)
print(f"    eta = 1/4 (rho = 1): after 2e5 steps r = {r}")
if np.max(r) > 1e-3:
    ok = False
# 2-cycle with a = 1 and C = I/2 (exact)
Af = [[Fr(0), Fr(3, 4)], [Fr(3, 4), Fr(0)]]
Cf = [[Fr(1, 2), Fr(0)], [Fr(0), Fr(1, 2)]]
r0, m0 = [Fr(2, 3), Fr(0)], [Fr(0), Fr(1, 3)]
r, m = r0, m0
traj = []
for t in range(4):
    Ar = [sum(Af[i][j] * r[j] for j in range(2)) for i in range(2)]
    Cr = [sum(Cf[i][j] * r[j] for j in range(2)) for i in range(2)]
    r, m = [m[i] + (1 - m[i]) * Ar[i] for i in range(2)], Cr
    traj.append((tuple(r), tuple(m)))
print("    a = 1, C = I/2 orbit:", [(tuple(map(str, x)), tuple(map(str, y))) for x, y in traj])
if traj[0] != ((Fr(0), Fr(2, 3)), (Fr(1, 3), Fr(0))) or traj[1] != (tuple(r0), tuple(m0)):
    ok = False


# ---------- 4. contamination -------------------------------------------------
def least_root(A, C, b, iters=4_000_000, tol=1e-17):
    """least root of r = b + (1-b) f(r), f(r) = K r - (A r)(C r): monotone iteration from 0"""
    r = np.zeros(len(b))
    for k in range(iters):
        rn = b + (1 - b) * ((A + C) @ r - (A @ r) * (C @ r))
        if np.max(np.abs(rn - r)) < tol:
            return rn
        r = rn
    return r


u = np.array([1.0, 0.3, 0.6])
A0 = np.array([[0, .5, .2], [.3, 0, .4], [.2, .3, 0]])
C0 = np.array([[.2, .1, .3], [.1, .3, 0], [.4, 0, .1]])
K0 = A0 + C0
rho0 = max(abs(np.linalg.eigvals(K0)))
for label, s in [("rho<1", 0.7 / rho0), ("rho=1", 1 / rho0), ("rho>1", 1.3 / rho0)]:
    A, C = A0 * s, C0 * s   # row sums stay <= 1 for these scalings
    assert (A.sum(1) <= 1).all() and (C.sum(1) <= 1).all()
    K = A + C
    out = []
    for t in [1e-3, 1e-5, 1e-7]:
        r = least_root(A, C, t * u)
        out.append((t, r))
    if label == "rho<1":
        pred = np.linalg.solve(np.eye(3) - K, u)
        errs = [np.max(np.abs(r / t - pred) / pred) for t, r in out]
    elif label == "rho=1":
        ev, V = np.linalg.eig(K)
        v = np.abs(np.real(V[:, np.argmax(np.real(ev))]))
        ev, W = np.linalg.eig(K.T)
        w = np.abs(np.real(W[:, np.argmax(np.real(ev))]))
        pred = v * np.sqrt((w @ u) / (w @ ((A @ v) * (C @ v))))
        errs = [np.max(np.abs(r / np.sqrt(t) - pred) / pred) for t, r in out]
    else:
        Rlim, _ = run(np.zeros(3), np.array([1e-3, 0, 0]), A, C, np.array([.5, .5, .5]))
        errs = [np.max(np.abs(r - Rlim)) for t, r in out]
    print(f"[4] {label}: relative errors at t = 1e-3, 1e-5, 1e-7: " + ", ".join(f"{x:.2e}" for x in errs))
    if not (errs[2] < errs[0] and errs[2] < 5e-3):
        ok = False
# the two-component recursion from zero gives the same limit as the r-map (rho > 1 case)
A, C = A0 * 1.3 / rho0, C0 * 1.3 / rho0
b = 1e-3 * u
r, m = run(np.zeros(3), np.zeros(3), A, C, np.array([.5, .5, .5]), b=b)
if np.max(np.abs(r - least_root(A, C, b))) > 1e-10 or np.max(np.abs(m - (b + (1 - b) * (C @ r)))) > 1e-10:
    ok = False
print("    two-component recursion from zero converges to the least root of r = b + (1-b) f(r)")

print("RESULT: PASS" if ok else "RESULT: FAIL")
