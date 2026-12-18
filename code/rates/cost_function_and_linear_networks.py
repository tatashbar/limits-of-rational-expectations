"""Checks for Section 7: the cost function, best constants and clipped linear networks.

1. The cost function c_i(v): v_i <= b_i + (1-b_i) H_i(v)  iff  c_i(v) <= e_i,
   where b_i = kappa_i e_i / (1 - e_i + kappa_i e_i).  Exact rational arithmetic,
   random and boundary instances (h stands for the value H_i(v)).
2. Clipped linear networks H(v) = min(1, A v): least root r of r = b + (1-b) H(r)
   satisfies r <= e (I-A)^{-1} kappa, equals (I - D A)^{-1} b when no clipping is
   active, and r/e -> (I-A)^{-1} kappa.  A = beta W with W row-stochastic gives
   kappa/(1-beta).
3. Chain H_1 = 0, H_i(v) = v_{i-1}, kappa = 1: r_i = 1 - (1-e)^i exactly, and with
   n = ceil(1/e) the last node tends to 1 - exp(-1), the mean to exp(-1).
"""
from fractions import Fraction as Fr
import math
import random

import numpy as np

random.seed(20261218)
ok = True


def b_of(e, k):
    return k * e / (1 - e + k * e)


def cost(v, h, k):
    if v <= h:
        return Fr(0)
    return (v - h) / (k * (1 - v) + v - h)


# ---------- 1. equivalence -------------------------------------------------
grid = [Fr(0), Fr(1), Fr(1, 2), Fr(1, 3), Fr(2, 3), Fr(1, 7), Fr(9, 10)]
count = 0
for v in grid:
    for h in grid:
        for e in grid:
            for k in [Fr(1), Fr(2), Fr(7, 3)]:
                b = b_of(e, k)
                lhs = v <= b + (1 - b) * h
                rhs = cost(v, h, k) <= e
                count += 1
                if lhs != rhs:
                    ok = False
                    print("MISMATCH (grid)", v, h, e, k)
for _ in range(20000):
    v = Fr(random.randint(0, 60), 60)
    h = Fr(random.randint(0, 60), 60)
    e = Fr(random.randint(0, 60), 60)
    k = Fr(random.randint(10, 50), 10)
    b = b_of(e, k)
    lhs = v <= b + (1 - b) * h
    rhs = cost(v, h, k) <= e
    count += 1
    if lhs != rhs:
        ok = False
        print("MISMATCH (random)", v, h, e, k)
# exact boundary: e = c(v) gives equality v = b + (1-b) h when v > h
for _ in range(2000):
    v = Fr(random.randint(1, 60), 60)
    h = Fr(random.randint(0, 59), 60)
    if h >= v:
        continue
    k = Fr(random.randint(10, 50), 10)
    e = cost(v, h, k)
    b = b_of(e, k)
    if b + (1 - b) * h != v:
        ok = False
        print("boundary equality fails", v, h, k)
print(f"[1] cost-function equivalence checked on {count} exact cases; boundary equality exact")


# ---------- 2. clipped linear networks ------------------------------------
def least_root_clipped(A, kap, e, iters=200000, tol=1e-15):
    n = len(kap)
    b = kap * e / (1 - e + kap * e)
    r = np.zeros(n)
    for _ in range(iters):
        rn = b + (1 - b) * np.minimum(1.0, A @ r)
        if np.max(np.abs(rn - r)) < tol:
            r = rn
            break
        r = rn
    return r, b


worst = 0.0
for trial in range(300):
    n = random.randint(2, 6)
    A = np.array([[0.0 if i == j else random.random() for j in range(n)] for i in range(n)])
    rho = max(abs(np.linalg.eigvals(A)))
    A = A * (random.uniform(0.1, 0.95) / rho)
    kap = np.array([random.uniform(1, 4) for _ in range(n)])
    M = np.linalg.inv(np.eye(n) - A)
    for e in [0.5, 0.2, 0.05, 1e-3]:
        r, b = least_root_clipped(A, kap, e)
        bound = e * (M @ kap)
        if np.any(r > bound + 1e-10):
            ok = False
            print("bound r <= e(I-A)^{-1}kappa fails", trial, e)
        lin = np.linalg.solve(np.eye(n) - np.diag(1 - b) @ A, b)
        if np.all(A @ lin <= 1):
            worst = max(worst, float(np.max(np.abs(lin - r))))
        if np.any(r > lin + 1e-10):
            ok = False
            print("(I-DA)^{-1} b is not an upper bound", trial, e)
    e = 1e-7
    r, b = least_root_clipped(A, kap, e)
    rel = np.max(np.abs(r / e - M @ kap) / (M @ kap))
    if rel > 1e-4:
        ok = False
        print("r/e limit fails", trial, rel)
print(f"[2] clipped linear: bound and limit hold on 300 random networks; "
      f"unclipped formula matches iteration to {worst:.1e}")

# A = beta W, W row-stochastic with zero diagonal, common kappa
for beta in [0.3, 0.9]:
    n = 5
    W = np.array([[0.0 if i == j else random.random() for j in range(n)] for i in range(n)])
    W = W / W.sum(axis=1, keepdims=True)
    kap = 2.5
    val = np.linalg.solve(np.eye(n) - beta * W, kap * np.ones(n))
    if np.max(np.abs(val - kap / (1 - beta))) > 1e-12:
        ok = False
        print("beta W formula fails")
print("[2b] (I - beta W)^{-1} kappa 1 = kappa/(1-beta) 1 confirmed")


# ---------- 3. chain ------------------------------------------------------
for e in [Fr(1, 3), Fr(1, 10), Fr(2, 7)]:
    n = 12
    r = []
    prev = None
    for i in range(1, n + 1):
        ri = e if i == 1 else e + (1 - e) * prev  # kappa = 1 gives b = e
        r.append(ri)
        prev = ri
    for i, ri in enumerate(r, start=1):
        if ri != 1 - (1 - e) ** i:
            ok = False
            print("chain formula fails", e, i)
print("[3] chain r_i = 1 - (1-e)^i exact for i <= 12 and three rational e")
for e in [1e-3, 1e-5, 1e-7]:
    n = math.ceil(1 / e)
    last = 1 - (1 - e) ** n
    mean = 1 - (1 - e) * (1 - (1 - e) ** n) / (n * e)
    print(f"    e={e:.0e}: last node {last:.6f} (1-exp(-1) ={1 - math.exp(-1):.6f}), "
          f"mean {mean:.6f} (exp(-1) = {math.exp(-1):.6f})")
    if abs(last - (1 - math.exp(-1))) > 5 * e or abs(mean - math.exp(-1)) > 5 * e:
        ok = False
        print("chain limits fail")

print("RESULT: PASS" if ok else "RESULT: FAIL")
