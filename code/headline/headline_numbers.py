"""Recompute the numbers of the abstract and the introduction (Corollary 3, Figure 1,
Theorem 9) and the two-agent examples of Section 6.

Exact rational arithmetic where possible (fractions, sympy).
Run from the repository root: python3 -I -B code/headline/headline_numbers.py
"""
from fractions import Fraction as Fr
import sympy as sp

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def F(e, g):
    """Frontier e/(1-g+g e) for H_i(v) = g * max_{j != i} v_j, kappa = 1."""
    return e / (1 - g + g * e)


def lfp_scalar(e, g, kappa=1):
    """Least fixed point of z = b + (1-b) g z, by the closed form, with b = kappa e/(1-e+kappa e)."""
    b = kappa * e / (1 - e + kappa * e)
    return b / (1 - (1 - b) * g)


# --- the formula equals the least root of the recursion (2) for H = g*max, kappa = 1
e, g = sp.symbols('e g', positive=True)
z = sp.Symbol('z')
sol = sp.solve(sp.Eq(z, e + (1 - e) * g * z), z)[0]
check("least root of z = e+(1-e)g z equals e/(1-g+g e)", sp.simplify(sol - e / (1 - g + g * e)) == 0)

# iteration from zero, exact, converges to the formula (monotone increasing, bounded)
for (ee, gg) in [(Fr(1, 100), Fr(1, 2)), (Fr(1, 100), Fr(99, 100)), (Fr(1, 3), Fr(9, 10))]:
    zz = Fr(0)
    mono = True
    exact_gap = True
    for m in range(1, 201):
        nz = ee + (1 - ee) * gg * zz
        mono = mono and nz >= zz
        zz = nz
        # exact identity F - z_m = F * ((1-e) g)^m, so z_m increases to F geometrically
        exact_gap = exact_gap and (F(ee, gg) - zz == F(ee, gg) * ((1 - ee) * gg) ** m)
    check(f"iteration from 0 increases to F geometrically (exact identity) at e={ee}, g={gg}",
          mono and exact_gap)

# --- printed numbers
f1 = F(Fr(1, 100), Fr(1, 2))
f2 = F(Fr(1, 100), Fr(99, 100))
print("F(1%, 0.5)  =", f1, "=", float(f1))
print("F(1%, 0.99) =", f2, "=", float(f2))
check("1.98% at gamma=0.5", round(float(f1) * 100, 2) == 1.98)
check("50.25% at gamma=0.99", round(float(f2) * 100, 2) == 50.25)
check("gamma=1: F(e)=1 for e in (0,1]", all(F(Fr(k, 97), Fr(1)) == 1 for k in range(1, 98)))
# gamma = 1: least fixed point of e + (1-e) z on [0,1] is 1 (the only fixed point)
check("gamma=1: z = e + (1-e) z has the single solution z=1 for e>0",
      sp.solve(sp.Eq(z, e + (1 - e) * z), z) == [1])
# n = 1: no peers, H = 0, frontier is b = e (kappa = 1), not F(e) unless gamma = 0
check("n=1 (no peers) gives e, which differs from F(e) for gamma>0 (why 'at least two agents' is needed)",
      F(Fr(1, 100), Fr(1, 2)) != Fr(1, 100))

# --- Figure 1 key values
def nonlinear_root(ee):
    # least root of z = e + (1-e)(z - z^2/2): (1-e) z^2/2 + e z - e = 0
    ee = sp.nsimplify(ee)
    zz = (-ee + sp.sqrt(ee**2 + 2 * ee * (1 - ee))) / (1 - ee)
    return zz

for ee in [Fr(1, 100), Fr(5, 100)]:
    zz = nonlinear_root(ee)
    # confirm it is the least fixed point: G(s) > s on [0, z)
    G = lambda s: float(ee) + (1 - float(ee)) * (s - s * s / 2)
    zf = float(zz)
    least = all(G(zf * k / 1000) > zf * k / 1000 for k in range(0, 1000))
    print(f"Figure: e={float(ee):.2f}: gamma=0.5 {float(F(ee, Fr(1,2))):.4f}, "
          f"gamma=0.99 {float(F(ee, Fr(99,100))):.4f}, nonlinear {zf:.4f}")
    check(f"nonlinear root at e={float(ee)} is the least fixed point and in (0,1)", least and 0 < zf < 1)
# rounded values of the closed forms: 84.0%, 27.6% (nonlinear) and 9.5% at e = 5%; 13.2% (nonlinear) at e = 1%
check("closed forms round to 84.0%, 27.6%, 9.5% at e = 5% and 13.2% at e = 1% (to 0.5 points)",
      abs(float(F(Fr(5,100), Fr(99,100))) - 0.840) < 0.005 and abs(float(nonlinear_root(Fr(5,100))) - 0.276) < 0.005
      and abs(float(F(Fr(5,100), Fr(1,2))) - 0.095) < 0.005 and abs(float(nonlinear_root(Fr(1,100))) - 0.132) < 0.005)

# --- welfare numbers of the abstract and the introduction (formula (10), kappa = 1, e <= 1/2)
ee, gg = Fr(1, 100), Fr(99, 100)
zz = F(ee, gg)
s = gg * zz
t = min(s, Fr(1, 2))
W = ee**2 + t * (1 - t)
print("z =", zz, " s = gamma z =", s, " welfare bound e^2 + t(1-t) =", W, "=", float(W))
check("welfare supremum is about 0.25009 (Section 15) and rounds to 0.2501 (abstract)",
      round(float(W), 5) == 0.25009 and round(float(W), 4) == 0.2501 and W < Fr(2501, 10000))
check("private regret bound e^2 = 0.0001", ee**2 == Fr(1, 10000))

# --- Section 6: two agents, same probability error
# gamma = 1, all-zero objective law: X(P) = diagonal; subjective prob e: only (1,1)
x1, x2 = sp.symbols('x1 x2')
sol = sp.solve([sp.Eq(x1, e + (1 - e) * x2), sp.Eq(x2, e + (1 - e) * x1)], [x1, x2], dict=True)
check("gamma=1, prob e>0: unique equilibrium (1,1)", sol == [{x1: 1, x2: 1}])
# gamma<1: unique equilibria, displacement e/(1-g+g e)
sol = sp.solve([sp.Eq(x1, e + (1 - e) * g * x2), sp.Eq(x2, e + (1 - e) * g * x1)], [x1, x2], dict=True)
check("gamma<1, prob e: unique equilibrium with both coordinates e/(1-g+g e)",
      len(sol) == 1 and sp.simplify(sol[0][x1] - e / (1 - g + g * e)) == 0)
# inverse Jacobian row sum at all-zero objective law: 1/(1-g)
J = sp.Matrix([[0, g], [g, 0]])
inv = (sp.eye(2) - J).inv()
rowsum = sp.simplify(inv[0, 0] + inv[0, 1])
check("inverse Jacobian row sum is 1/(1-g); equals 2 at g=1/2", sp.simplify(rowsum - 1 / (1 - g)) == 0
      and rowsum.subs(g, sp.Rational(1, 2)) == 2)
ek = sp.Symbol('e_k', positive=True)
disp = sp.simplify((e / (1 - g + g * e)).subs({g: 1 - ek, e: ek}))
check("gamma_k = 1-e_k: displacement 1/(2-e_k), row sum 1/e_k",
      sp.simplify(disp - 1 / (2 - ek)) == 0 and sp.simplify(rowsum.subs(g, 1 - ek) - 1 / ek) == 0)
check("limits: 0 at gamma=1/2 and 1/2 at gamma_k=1-e_k",
      sp.limit(F(e, sp.Rational(1, 2)), e, 0) == 0 and sp.limit(disp, ek, 0) == sp.Rational(1, 2))
# interior version: objective prob p = e^2, subjective p + e
zf = lambda p, gam: p / (1 - gam + gam * p)
d_half = sp.simplify(zf(ek**2 + ek, sp.Rational(1, 2)) - zf(ek**2, sp.Rational(1, 2)))
d_crit = sp.simplify(zf(ek**2 + ek, 1 - ek) - zf(ek**2, 1 - ek))
check("interior version: same two limits (0 and 1/2)",
      sp.limit(d_half, ek, 0) == 0 and sp.limit(d_crit, ek, 0) == sp.Rational(1, 2))
obj_row = sp.simplify(1 / (1 - (1 - ek**2) * g))
check("objective inverse row sum at prob e_k^2 is 1/[1-g(1-e_k^2)]",
      sp.simplify(((sp.eye(2) - (1 - ek**2) * J).inv())[0, :].dot(sp.Matrix([1, 1])) - obj_row) == 0)
check("interior: probabilities in (0,1) for 0<e_k<=1/2", all(0 < Fr(k, 100)**2 and Fr(k, 100)**2 + Fr(k, 100) < 1
                                                             for k in range(1, 51)))

print("RESULT: PASS" if ok else "RESULT: FAIL")
