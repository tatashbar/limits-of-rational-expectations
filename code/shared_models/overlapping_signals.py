"""The example of two agents with overlapping signals (shared-model classes): exact
check of every number.

theta = +1 or -1 with probability 1/2 each. Given theta, signal s1 equals theta with
probability 3/4 and signal s2 equals theta with probability 2/3, independently. Unit
stakes, H_i(v) = v_j / 2, cap 1/6 on every full conditional total variation distance.
Types (cells) in the order 1+, 1-, 2+, 2-. A state is (theta, s1, s2).
Common prior with the true likelihood: posteriors, the odds interval [1/2, 2], the errors
delta = (3/28, 3/20, 2/15, 1/6) at t = 2, the blocks of M, (I - M)^{-1} delta =
(2361, 2797, 2542, 2896)/10874 and its maximum 1448/5437, monotonicity in t, attainment by
(21) with lambda = 1. One shared likelihood: rows, unchanged marginals, total variation
1/6, row sums 5/12, root 2/7 (equal to the bound of Theorem 1 with kappa = 1). One fixed
game: the movements 5563/33176 and 320/4147. All arithmetic is exact (fractions).

Run from the repository root: python3 -I -B code/shared_models/overlapping_signals.py
"""
from fractions import Fraction as F
from itertools import product

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


half = F(1, 2)
acc = {1: F(3, 4), 2: F(2, 3)}
SIG = (1, -1)
STATES = list(product(SIG, SIG, SIG))  # (theta, s1, s2)
CELLS = [(1, 1), (1, -1), (2, 1), (2, -1)]


def lik(i, s, th):
    return acc[i] if s == th else 1 - acc[i]


def joint_from(prior_plus, L):
    """prior_plus = probability of theta=+1; L(th,s1,s2) = likelihood."""
    return {w: (prior_plus if w[0] == 1 else 1 - prior_plus) * L(*w) for w in STATES}


def true_L(th, s1, s2):
    return lik(1, s1, th) * lik(2, s2, th)


P = joint_from(half, true_L)


def row(J, cell):
    i, s = cell
    pts = [w for w in STATES if w[i] == s]
    tot = sum(J[w] for w in pts)
    return {w: J[w] / tot for w in pts}


def tv(a, b):
    return sum(abs(a[w] - b[w]) for w in a) / 2


def post_plus(r):
    return sum(v for w, v in r.items() if w[0] == 1)


def peer(cell):
    return 2 if cell[0] == 1 else 1


def M_matrix(J_P, J_Q):
    """M[k][(j,t)] = (1/2) sum over states in k with t_j = t of min(p, q)."""
    M = [[F(0)] * 4 for _ in range(4)]
    for a, k in enumerate(CELLS):
        p, q = row(J_P, k), row(J_Q, k)
        j = peer(k)
        for w in p:
            b = CELLS.index((j, w[j]))
            M[a][b] += half * min(p[w], q[w])
    return M


def solve(A, b):
    """Exact Gaussian elimination."""
    n = len(b)
    Mx = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = next(r for r in range(c, n) if Mx[r][c] != 0)
        Mx[c], Mx[piv] = Mx[piv], Mx[c]
        for r in range(n):
            if r != c and Mx[r][c] != 0:
                f = Mx[r][c] / Mx[c][c]
                Mx[r] = [x - f * y for x, y in zip(Mx[r], Mx[c])]
    return [Mx[i][n] / Mx[i][i] for i in range(n)]


def least_root(J_Q):
    M = M_matrix(P, J_Q)
    d = [tv(row(P, k), row(J_Q, k)) for k in CELLS]
    I_M = [[(1 if a == b else 0) - M[a][b] for b in range(4)] for a in range(4)]
    return solve(I_M, d), M, d


print("== Objective model ==")
check("posteriors (3/4,1/4,2/3,1/3)", [post_plus(row(P, k)) for k in CELLS] == [F(3, 4), F(1, 4), F(2, 3), F(1, 3)])
check("objective joint minimum is 1/24", min(P.values()) == F(1, 24))

print("== Common prior with the true likelihood ==")


def CP(t):
    """common prior with odds multiplier t: prior of theta=+1 is t/(1+t)."""
    return joint_from(t / (1 + t), true_L)


check("t=2 gives posteriors (6/7, 2/5, 4/5, 1/2)",
      [post_plus(row(CP(F(2)), k)) for k in CELLS] == [F(6, 7), F(2, 5), F(4, 5), F(1, 2)])
check("posterior 1/2 for agent 2+ needs t=1/2", post_plus(row(CP(F(1, 2)), (2, 1))) == half)
# full conditional TV equals the absolute posterior shift (peer likelihood unchanged)
for t in [F(1, 2), F(2, 3), F(1), F(3, 2), F(2)]:
    J = CP(t)
    check(f"t={t}: full conditional TV = |posterior shift| on all four cells",
          all(tv(row(P, k), row(J, k)) == abs(post_plus(row(P, k)) - post_plus(row(J, k))) for k in CELLS))
# odds interval of each cell under cap 1/6: posterior pi*t/(pi*t+1-pi) within 1/6 of pi
# solve the two linear inequalities exactly; intersection must be [1/2, 2]
lo, hi = F(0), F(10 ** 9)
for k in CELLS:
    pi = post_plus(row(P, k))
    o = pi / (1 - pi)
    # o t/(1+o t) in [pi-1/6, pi+1/6]  <=>  o t in [x/(1-x)] for x the endpoints
    a = max(pi - F(1, 6), F(0))
    b = min(pi + F(1, 6), F(1))
    t_lo = (a / (1 - a)) / o
    t_hi = (b / (1 - b)) / o if b < 1 else F(10 ** 9)
    lo, hi = max(lo, t_lo), min(hi, t_hi)
check("intersection of the four odds intervals is [1/2, 2]", (lo, hi) == (F(1, 2), F(2)))
check("cap binds at t=2 (cell 2-) and at t=1/2", max(tv(row(P, k), row(CP(F(2)), k)) for k in CELLS) == F(1, 6)
      and max(tv(row(P, k), row(CP(F(1, 2)), k)) for k in CELLS) == F(1, 6))

r2, M_t2, d2 = least_root(CP(F(2)))
check("errors at t=2: delta = (3/28, 3/20, 2/15, 1/6)", d2 == [F(3, 28), F(3, 20), F(2, 15), F(1, 6)])
check("M block (1 -> 2) = [[23/84, 29/168], [11/60, 29/120]]",
      [M_t2[0][2:], M_t2[1][2:]] == [[F(23, 84), F(29, 168)], [F(11, 60), F(29, 120)]])
check("M block (2 -> 1) = [[11/40, 19/120], [3/16, 11/48]]",
      [M_t2[2][:2], M_t2[3][:2]] == [[F(11, 40), F(19, 120)], [F(3, 16), F(11, 48)]])
check("diagonal blocks of M are zero", all(M_t2[a][b] == 0 for a in range(4) for b in range(4) if (a < 2) == (b < 2)))
check("(I-M)^{-1} delta = (2361, 2797, 2542, 2896)/10874",
      r2 == [F(2361, 10874), F(2797, 10874), F(2542, 10874), F(2896, 10874)])
check("max entry = 1448/5437", max(r2) == F(1448, 5437))
print("   1448/5437 =", float(F(1448, 5437)))
r_half, _, _ = least_root(CP(F(1, 2)))
check("t=1/2 gives the same maximum (symmetry)", max(r_half) == F(1448, 5437))
# monotonicity in t on a rational grid of [1/2, 2]
grid = [F(1, 2) + F(k, 60) * F(3, 2) for k in range(61)]
vals = [max(least_root(CP(t))[0]) for t in grid]
check("max_k r_k(t) <= 1448/5437 on a 61-point grid of [1/2, 2]", max(vals) == F(1448, 5437))
up = [least_root(CP(t))[0] for t in grid if t >= 1]
check("for t >= 1 the root increases coordinatewise in t (grid)",
      all(all(a <= b for a, b in zip(up[i], up[i + 1])) for i in range(len(up) - 1)))
check("free-row least root solves c = 1/6 + (5/12)c, c = 2/7", F(1, 6) / (1 - F(5, 12)) == F(2, 7))
# attainment with (21), lambda = 1: y is a P equilibrium and y + r a Q equilibrium; contraction 1/2
JQ = CP(F(2))
I = {}
B = {}
y = []
for a, k in enumerate(CELLS):
    p, q = row(P, k), row(JQ, k)
    j = peer(k)
    yk = F(0)
    for w in p:
        I[(k, w)] = 1 if q[w] > p[w] else 0
        h_r = r2[CELLS.index((j, w[j]))] / 2
        B[(k, w)] = (1 - h_r) * I[(k, w)]
        yk += p[w] * B[(k, w)]
    y.append(yk)


def target(k, w, z):
    j = peer(k)
    b = CELLS.index((j, w[j]))
    return B[(k, w)] + min(r2[b] / 2, max(z[b] - y[b], F(0)) / 2)


def reply(J, z):
    return [sum(pr * target(k, w, z) for w, pr in row(J, k).items()) for k in CELLS]


check("(21): y is a P equilibrium", reply(P, y) == y)
yr = [a + b for a, b in zip(y, r2)]
check("(21): y + r is a Q equilibrium", reply(JQ, yr) == yr)
check("(21): y + r <= 1", all(v <= 1 for v in yr))

print("== One shared likelihood (prior fixed at 1/2) ==")
base_plus = {(1, 1): F(6, 12), (1, -1): F(3, 12), (-1, 1): F(2, 12), (-1, -1): F(1, 12)}
check("initial likelihood rows (6,3,2,1)/12 and (1,2,3,6)/12",
      all(true_L(1, *c) == base_plus[c] for c in base_plus)
      and [true_L(-1, *c) for c in [(1, 1), (1, -1), (-1, 1), (-1, -1)]] == [F(1, 12), F(2, 12), F(3, 12), F(6, 12)])
shift = {(1, 1): -1, (1, -1): -1, (-1, 1): 1, (-1, -1): 1}


def SL(th, s1, s2):
    return true_L(th, s1, s2) + th * F(shift[(s1, s2)], 12)


check("new likelihood rows sum to one and are positive",
      all(sum(SL(th, a, b) for a in SIG for b in SIG) == 1 for th in SIG) and all(SL(*w) > 0 for w in STATES))
JS = joint_from(half, SL)
check("hidden prior unchanged", sum(v for w, v in JS.items() if w[0] == 1) == half)
check("signal-pair probabilities unchanged",
      all(sum(JS[(th, a, b)] for th in SIG) == sum(P[(th, a, b)] for th in SIG) for a in SIG for b in SIG))
check("each full conditional changes by 1/12 on all four atoms",
      all(all(abs(row(JS, k)[w] - row(P, k)[w]) == F(1, 12) for w in row(P, k)) for k in CELLS))
check("every TV cap binds (TV = 1/6)", all(tv(row(P, k), row(JS, k)) == F(1, 6) for k in CELLS))
rS, M_shared, dS = least_root(JS)
check("overlap row sums (1-1/6)/2 = 5/12", all(sum(M_shared[a]) == F(5, 12) for a in range(4)))
check("least root constant 2/7", rS == [F(2, 7)] * 4)
check("2/7 > 1448/5437", F(2, 7) > F(1448, 5437))
check("joint floor 1/36 holds in both common-model examples",
      min(CP(F(2)).values()) == F(1, 36) and min(JS.values()) >= F(1, 36))
print("   joint minima: common prior", min(CP(F(2)).values()), " shared likelihood", min(JS.values()))
mins = [min(row(J, k).values()) for J in (CP(F(2)), CP(F(1, 2)), JS) for k in CELLS]
check("conditional-row atoms at least 1/100 in the examples", min(mins) >= F(1, 100))
print("   smallest conditional atom in the examples:", min(mins))
# the shared-likelihood rows are not common-prior rows (two different odds multipliers)
tS = [(post_plus(row(JS, k)) / (1 - post_plus(row(JS, k)))) / (post_plus(row(P, k)) / (1 - post_plus(row(P, k))))
      for k in CELLS]
print("   odds multipliers implied by the shared-likelihood posteriors:", [str(x) for x in tS])
check("shared-likelihood posteriors need different odds multipliers", len(set(tS)) > 1)

print("== A single fixed game g_i = 1{theta=+1}/2 + x_j/2 ==")


def fixed_game(J1, J2):
    """agent i uses joint J_i; returns the 4 actions."""
    Js = {1: J1, 2: J2}
    A = [[F(0)] * 4 for _ in range(4)]
    b = [F(0)] * 4
    for a, k in enumerate(CELLS):
        r = row(Js[k[0]], k)
        j = peer(k)
        A[a][a] += 1
        b[a] = post_plus(r) / 2
        for w, pr in r.items():
            A[a][CELLS.index((j, w[j]))] -= pr / 2
    return solve(A, b)


xP = fixed_game(P, P)
xA = fixed_game(CP(F(2)), CP(F(2)))
xO = fixed_game(CP(F(2)), CP(F(1, 2)))
mvA = max(abs(a - b) for a, b in zip(xA, xP))
mvO = max(abs(a - b) for a, b in zip(xO, xP))
print("   aligned move", mvA, " opposed move", mvO)
check("aligned priors 2/3, 2/3 move the profile by 5563/33176", mvA == F(5563, 33176))
check("opposed priors 2/3, 1/3 move the profile by 320/4147", mvO == F(320, 4147))
check("opposed rows respect the cap 1/6", max(tv(row(P, k), row(CP(F(2)) if k[0] == 1 else CP(F(1, 2)), k)) for k in CELLS) <= F(1, 6))
check("both movements are below the class bound 1448/5437", mvA < F(1448, 5437) and mvO < F(1448, 5437))

print("RESULT: PASS" if ok else "RESULT: FAIL")
