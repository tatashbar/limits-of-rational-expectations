"""Section 15, equation (10): weighted welfare frontier, exact checks.

For one follower with common error e, stake ratio kappa and peer movement s:
    bound(q) = q L(e/q, s),  q in [q0, 1],  q0 = e + (1 - e)/kappa,
and (10) claims sup = max(bound(q0), bound(1)).

Grid: e in {0, 1/12, ..., 1} (13 values), kappa in {1, 5/4, 3/2, 2, 3, 5}
(6 values), s in {0, 1/77, ..., 1} (78 values): 13 * 6 * 78 = 6,084 cases.
For each case the program checks
  (a) the piecewise formula of the proof of (10) on 21 grid points of q;
  (b) that bound(q) on those points never exceeds the larger endpoint;
  (c) that the explicit follower of the proof (two exclusive atoms of mass
      e with weight one, shared mass with weight (q - e)/(1 - e)) is
      admissible (weights in [1/kappa, 1], TV = e, probabilities in [0, 1])
      and gives exactly q L(e/q, s), at both endpoints q0 and 1;
  (d) monotonicity of (10) in the error: the value at every d <= e on the
      grid is at most the value at e.
A symbolic check (sympy) confirms that the two pieces have equal value and
derivative at q = 2d and are convex in q.
"""
from fractions import Fraction as F
import sympy as sp

ok = True


def pos(x):
    return x if x > 0 else F(0)


def C(s):
    return 1 - pos(1 - 2 * s) ** 2


def pb(b):
    return min(F(1, 2), 1 - b)


def L(b, s):
    p = pb(b)
    return b * b + C(s) * p * (1 - p)


def val10(e, kappa, s):
    q0 = e + (1 - e) / kappa
    return max(q * L(e / q, s) for q in (q0, F(1)))


def follower_delta(e, kappa, s, q):
    """Exact Delta of the Section 15 follower at weight level q."""
    beta = e / q
    p = pb(beta)
    t = min(s, F(1, 2))
    atoms = []  # (P mass, Q mass, weight, bit)
    atoms.append((e, F(0), F(1), 0))       # P-exclusive atom, bit 0
    atoms.append((F(0), e, F(1), 1))       # Q-exclusive atom, bit 1
    if e < 1:
        ws = (q - e) / (1 - e)
        frac1 = p / (1 - beta)
        atoms.append(((1 - e) * frac1, (1 - e) * frac1, ws, 1))
        atoms.append(((1 - e) * (1 - frac1), (1 - e) * (1 - frac1), ws, 0))
        if not (1 / kappa <= ws <= 1 and 0 <= frac1 <= 1):
            return None
    P = [a[0] for a in atoms]
    Q = [a[1] for a in atoms]
    w = [a[2] for a in atoms]
    A = [F(a[3]) for a in atoms]                      # target at v >= z
    B = [t + (1 - 2 * t) * F(a[3]) for a in atoms]    # target at v = 0
    if sum(P) != 1 or sum(Q) != 1:
        return None
    if sum(abs(x - y) for x, y in zip(P, Q)) / 2 != e:
        return None
    if max(abs(x - y) for x, y in zip(A, B)) > s:
        return None
    EQw = sum(q_ * w_ for q_, w_ in zip(Q, w))
    EPw = sum(p_ * w_ for p_, w_ in zip(P, w))
    x = sum(q_ * w_ * a for q_, w_, a in zip(Q, w, A)) / EQw
    y = sum(p_ * w_ * b for p_, w_, b in zip(P, w, B)) / EPw
    return sum(p_ * w_ * ((x - a) ** 2 - (y - b) ** 2) for p_, w_, a, b in zip(P, w, A, B))


Es = [F(k, 12) for k in range(13)]
Ks = [F(1), F(5, 4), F(3, 2), F(2), F(3), F(5)]
Ss = [F(k, 77) for k in range(78)]

cases = fa = fb = fc = fd = 0
for e in Es:
    for kappa in Ks:
        q0 = e + (1 - e) / kappa
        for s in Ss:
            cases += 1
            Cs = C(s)
            ends = max(q0 * L(e / q0, s), L(e, s))
            for j in range(21):
                q = q0 + (1 - q0) * F(j, 20)
                if q == 0:
                    continue
                bq = q * L(e / q, s)
                piece = (Cs * e + (1 - Cs) * e * e / q) if q <= 2 * e else (e * e / q + Cs * q / 4)
                if bq != piece:
                    fa += 1
                if bq > ends:
                    fb += 1
            for q in (q0, F(1)):
                d = follower_delta(e, kappa, s, q)
                if d is None or d != q * L(e / q, s):
                    fc += 1
            v = val10(e, kappa, s)
            for dd in Es:
                if dd <= e and val10(dd, kappa, s) > v:
                    fd += 1

print(f"cases: {cases}")
print(f"(a) piecewise formula mismatches: {fa}")
print(f"(b) interior q above the larger endpoint: {fb}")
print(f"(c) follower construction failures (admissibility or value): {fc}")
print(f"(d) monotonicity failures in the error: {fd}")
ok = cases == 6084 and fa == fb == fc == fd == 0

# symbolic: pieces of the proof of (10)
q, d, c = sp.symbols("q d C", positive=True)
left = c * d + (1 - c) * d ** 2 / q
right = d ** 2 / q + c * q / 4
same_val = sp.simplify((left - right).subs(q, 2 * d)) == 0
same_der = sp.simplify((sp.diff(left, q) - sp.diff(right, q)).subs(q, 2 * d)) == 0
conv_left = sp.simplify(sp.diff(left, q, 2) - 2 * (1 - c) * d ** 2 / q ** 3) == 0
conv_right = sp.simplify(sp.diff(right, q, 2) - 2 * d ** 2 / q ** 3) == 0
print("symbolic: equal value at q = 2d:", same_val, "; equal derivative:", same_der)
print("symbolic: second derivatives 2(1-C)d^2/q^3 and 2d^2/q^3 (>= 0 since C <= 1):",
      conv_left and conv_right)
ok = ok and same_val and same_der and conv_left and conv_right

print("RESULT: PASS" if ok else "RESULT: FAIL")
