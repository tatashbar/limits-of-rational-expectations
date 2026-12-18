"""Check of Theorem 4 (Section 9): network exponents for critical sectors.

H_i(v) = phi_i((A v)_i), phi_i(s) = s - c_i s^{p_i} on [0, s*_i], constant after
(s*_i where phi_i' = 0), errors e_i(t) = u_i t^{a_i}, kappa_i given.
The least root r(t) of r = b + (1-b) H(r) is computed by Newton's method in high
precision (the root is unique because H has no nonzero postfixed vector), and
r_i(t) / (t^{alpha_S} z_{S,i}) is compared with 1 as t -> 0, where alpha_S, z_S
are computed from the recursive formulas of Theorem 4.

Network (8 nodes, blocks listed upstream to downstream):
  S1 = {0,1}: critical (exchange matrix), p = (2,2), own errors a = (1,1)
  S2 = {2,3}: critical, B = [[0,1/2],[2,0]], p = (2,3), fed by S1, own a = (1,1)
  S3 = {4}:   single node fed by S2, own error with a = 1/4 (ties with alpha_S2)
  S4 = {5,6}: subcritical B = [[0,.5],[.4,0]], fed by S3, own a = (1,2)
  S5 = {7}:   isolated source, a = 1
Predicted alphas: 1/2, 1/4, 1/4, 1/4, 1.
"""
import mpmath as mp

mp.mp.dps = 80
ok = True

n = 8
A = [[mp.mpf(0)] * n for _ in range(n)]
A[0][1] = A[1][0] = mp.mpf(1)                     # S1 exchange, rho = 1
A[2][3] = mp.mpf('0.5'); A[3][2] = mp.mpf(2)      # S2, rho = 1
A[2][0] = mp.mpf('0.3'); A[3][1] = mp.mpf('0.2')  # S1 -> S2
A[4][3] = mp.mpf('0.7')                           # S2 -> S3
A[5][6] = mp.mpf('0.5'); A[6][5] = mp.mpf('0.4')  # S4 subcritical, rho = sqrt(.2)
A[5][4] = mp.mpf('0.6')                           # S3 -> S4
p = [2, 2, 2, 3, 2, 2, 3, 2]
c = [mp.mpf(1) / 2, mp.mpf(1) / 4, mp.mpf(1) / 2, mp.mpf(1) / 3, mp.mpf(1) / 2,
     mp.mpf(1) / 2, mp.mpf(1) / 3, mp.mpf(1) / 2]
kap = [mp.mpf(x) for x in ['1', '2', '1.5', '1', '1', '3', '1', '2']]
u = [mp.mpf(x) for x in ['1', '3', '0.5', '2', '0.8', '1', '1', '0.5']]
a = [mp.mpf(1), mp.mpf(1), mp.mpf(1), mp.mpf(1), mp.mpf(1) / 4, mp.mpf(1), mp.mpf(2), mp.mpf(1)]


def phi(i, s):
    sstar = (1 / (c[i] * p[i])) ** (mp.mpf(1) / (p[i] - 1))
    s = min(s, sstar)
    return s - c[i] * s ** p[i]


def F(t, r):
    out = []
    for i in range(n):
        e = u[i] * t ** a[i]
        b = kap[i] * e / (1 - e + kap[i] * e)
        s = mp.fsum(A[i][j] * r[j] for j in range(n))
        out.append(b + (1 - b) * phi(i, s) - r[i])
    return out


# ---- predictions from Theorem 4 ------------------------------------------
pred_alpha = [None] * n
pred_z = [None] * n
# S1: q = 1, f = (kappa u) = (1, 6); v = (1,1), w = (1,1); p = 2 (both)
f1 = [kap[0] * u[0], kap[1] * u[1]]
v1, w1 = [1, 1], [1, 1]
den = w1[0] * c[0] * v1[0] ** 2 + w1[1] * c[1] * v1[1] ** 2
sc = ((w1[0] * f1[0] + w1[1] * f1[1]) / den) ** (mp.mpf(1) / 2)
pred_alpha[0] = pred_alpha[1] = mp.mpf(1) / 2
pred_z[0], pred_z[1] = v1[0] * sc, v1[1] * sc
# S2: q = min(1, 1/2) = 1/2, f = A_{S2,S1} z_S1 ; B = [[0,.5],[2,0]]: v = (1/2, 1), w = (1, 1/2)
f2 = [A[2][0] * pred_z[0], A[3][1] * pred_z[1]]
v2, w2 = [mp.mpf(1) / 2, mp.mpf(1)], [mp.mpf(1), mp.mpf(1) / 2]
pmin = 2  # p = (2, 3): only node 2 enters the denominator
den = w2[0] * c[2] * v2[0] ** 2
sc = ((w2[0] * f2[0] + w2[1] * f2[1]) / den) ** (mp.mpf(1) / pmin)
pred_alpha[2] = pred_alpha[3] = (mp.mpf(1) / 2) / pmin
pred_z[2], pred_z[3] = v2[0] * sc, v2[1] * sc
# S3 = {4}: q = min(a_4 = 1/4, alpha_S2 = 1/4) = 1/4; f = kappa u + A_{4,3} z_3; B = 0
pred_alpha[4] = mp.mpf(1) / 4
pred_z[4] = kap[4] * u[4] + A[4][3] * pred_z[3]
# S4 = {5,6}: q = min(1, 2, 1/4) = 1/4; f = (A_{5,4} z_4, 0); z = (I-B)^{-1} f
f4 = mp.matrix([A[5][4] * pred_z[4], 0])
B4 = mp.matrix([[0, A[5][6]], [A[6][5], 0]])
z4 = mp.lu_solve(mp.eye(2) - B4, f4)
pred_alpha[5] = pred_alpha[6] = mp.mpf(1) / 4
pred_z[5], pred_z[6] = z4[0], z4[1]
# S5 = {7}: q = 1, z = kappa u
pred_alpha[7] = mp.mpf(1)
pred_z[7] = kap[7] * u[7]

print("predicted alpha:", [mp.nstr(x, 4) for x in pred_alpha])
print("predicted z    :", [mp.nstr(x, 8) for x in pred_z])

# ---- cross-check uniqueness/least root at a moderate t by plain iteration ---
t = mp.mpf('1e-3')
r = [mp.mpf(0)] * n
for _ in range(200000):
    rn = [r[i] + x for i, x in enumerate(F(t, r))]
    if max(abs(rn[i] - r[i]) for i in range(n)) < mp.mpf('1e-30'):
        r = rn
        break
    r = rn
guess = [pred_z[i] * t ** pred_alpha[i] for i in range(n)]
rn = mp.findroot(lambda *x: F(t, list(x)), guess)
diff = max(abs(rn[i] - r[i]) for i in range(n))
print(f"t=1e-3: iteration from zero and Newton agree to {mp.nstr(diff, 3)}")
if diff > mp.mpf('1e-20'):
    ok = False

# ---- asymptotics ------------------------------------------------------------
prev_err = None
for ex in [8, 16, 32, 64, 128]:
    t = mp.mpf(10) ** (-ex)
    guess = [pred_z[i] * t ** pred_alpha[i] for i in range(n)]
    root = mp.findroot(lambda *x: F(t, list(x)), guess, tol=mp.mpf(10) ** (-150))
    res = max(abs(x) for x in F(t, list(root)))
    ratios = [root[i] / (t ** pred_alpha[i] * pred_z[i]) for i in range(n)]
    err = max(abs(x - 1) for x in ratios)
    print(f"t=1e-{ex}: residual {mp.nstr(res, 3)}, max |ratio-1| = {mp.nstr(err, 4)}; ratios",
          [mp.nstr(x, 6) for x in ratios])
    if min(root) <= 0:
        ok = False
    if prev_err is not None and err > prev_err:
        ok = False
    prev_err = err
if prev_err > mp.mpf('1e-3'):
    ok = False

print("RESULT: PASS" if ok else "RESULT: FAIL")
