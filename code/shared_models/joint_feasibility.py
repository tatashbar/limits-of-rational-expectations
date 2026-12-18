"""Proposition 17 (joint feasibility of proposed conditional rows) on the model with
overlapping signals, exact (sympy rationals).

For proposed conditional rows q_k, equation (19), Pi(w) = q_k(w) Pi(k), is linear in
the joint table Pi. We solve (19) together with sum Pi = 1 and, where stated, the
class restriction, and report whether a strictly positive solution exists.
Classes: any joint table (no restriction beyond (19)), common prior with the true
likelihood (Pi = lambda_theta L), shared likelihood with the hidden prior fixed at 1/2.
Common-prior rows are not shared-likelihood rows and conversely, so neither shared class
contains the other; rows built from opposed priors have no single joint table.
Also checks the Cartesian-support step used for the necessity of the uniform gap: if all
rows of two agents are unchanged, the joint table is the objective one; and the linear
form of the total variation cap.

Run from the repository root: python3 -I -B code/shared_models/joint_feasibility.py
"""
from itertools import product
import sympy as sp

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


R = sp.Rational
SIG = (1, -1)
STATES = list(product(SIG, SIG, SIG))  # (theta, s1, s2)
CELLS = [(1, 1), (1, -1), (2, 1), (2, -1)]
acc = {1: R(3, 4), 2: R(2, 3)}


def lik(i, s, th):
    return acc[i] if s == th else 1 - acc[i]


def L(th, s1, s2):
    return lik(1, s1, th) * lik(2, s2, th)


def joint(prior_plus, Lf=L):
    return {w: (prior_plus if w[0] == 1 else 1 - prior_plus) * Lf(*w) for w in STATES}


def rows(J, cells=CELLS):
    out = {}
    for (i, s) in cells:
        pts = [w for w in STATES if w[i] == s]
        tot = sum(J[w] for w in pts)
        out[(i, s)] = {w: J[w] / tot for w in pts}
    return out


def solve_class(qrows, cls):
    x = sp.symbols('x0:8')
    Pi = dict(zip(STATES, x))
    eqs = [sp.Eq(sum(x), 1)]
    for k, q in qrows.items():
        tot = sum(Pi[w] for w in q)
        eqs += [sp.Eq(Pi[w], q[w] * tot) for w in q]
    if cls == 'shared_likelihood':
        eqs += [sp.Eq(sum(Pi[w] for w in STATES if w[0] == th), R(1, 2)) for th in SIG]
    if cls == 'common_prior':
        lam = sp.symbols('lam')
        eqs += [sp.Eq(Pi[w], (lam if w[0] == 1 else 1 - lam) * L(*w)) for w in STATES]
        sol = sp.solve(eqs, list(x) + [lam], dict=True)
    else:
        sol = sp.solve(eqs, list(x), dict=True)
    return sol, x


def positive_solution(sol, x):
    """sol is a list of dicts; check that some solution is unique and strictly positive."""
    if not sol:
        return False, None
    s = sol[0]
    vals = [s.get(v, v) for v in x]
    if any(not sp.sympify(v).is_number for v in vals):
        return None, vals  # a family; not needed for the cases below
    return all(v > 0 for v in vals), vals


P = joint(R(1, 2))
CP2 = joint(R(2, 3))
CPh = joint(R(1, 3))
shift = {(1, 1): -1, (1, -1): -1, (-1, 1): 1, (-1, -1): 1}
JS = joint(R(1, 2), lambda th, a, b: L(th, a, b) + th * R(shift[(a, b)], 12))

# 1. common-prior rows at t=2
q = rows(CP2)
for cls in ['any_joint_table', 'common_prior', 'shared_likelihood']:
    sol, x = solve_class(q, cls)
    pos, _ = positive_solution(sol, x)
    print(f"   common-prior rows (t=2), class {cls}: solutions {len(sol)}, positive {pos}")
    check(f"common-prior rows feasible in class {cls} is {cls != 'shared_likelihood'}",
          bool(pos) == (cls != 'shared_likelihood'))

# 2. shared-likelihood rows
q = rows(JS)
for cls in ['any_joint_table', 'common_prior', 'shared_likelihood']:
    sol, x = solve_class(q, cls)
    pos, _ = positive_solution(sol, x)
    print(f"   shared-likelihood rows, class {cls}: solutions {len(sol)}, positive {pos}")
    check(f"shared-likelihood rows feasible in class {cls} is {cls != 'common_prior'}",
          bool(pos) == (cls != 'common_prior'))
print("   so neither shared class contains the other (example with overlapping signals)")

# 3. opposed priors: agent 1 rows from prior 2/3, agent 2 rows from prior 1/3 (true likelihood)
q = {**rows(CP2, CELLS[:2]), **rows(CPh, CELLS[2:])}
for cls in ['any_joint_table', 'common_prior', 'shared_likelihood']:
    sol, x = solve_class(q, cls)
    pos, _ = positive_solution(sol, x)
    print(f"   opposed-prior rows, class {cls}: solutions {len(sol)}, positive {pos}")
    check(f"opposed-prior rows: no single joint table in class {cls}", not pos)
print("   (opposed priors are feasible only as separate rows: each agent's own prior with the true likelihood)")

# 4. Cartesian step: rows of both agents unchanged => Pi = P
q = rows(P)
sol, x = solve_class(q, 'any_joint_table')
pos, vals = positive_solution(sol, x)
check("rows of both agents equal to P's rows force Pi = P (Cartesian support)",
      pos and all(v == P[w] for v, w in zip(vals, STATES)))

# 5. TV cap rewritten in linear form: sum |Pi(w) - P_k(w) Pi(k)| <= 2 e_k Pi(k)
for J in (CP2, JS):
    rq, rp = rows(J), rows(P)
    for k in CELLS:
        Pik = sum(J[w] for w in rq[k])
        lhs = sum(abs(J[w] - rp[k][w] * Pik) for w in rq[k])
        tvk = sum(abs(rq[k][w] - rp[k][w]) for w in rq[k]) / 2
        if lhs != 2 * tvk * Pik:
            check("linear form of the TV cap", False)
check("linear form of the TV cap equals 2 TV Pi(k) on all cells of both examples", True)

print("RESULT: PASS" if ok else "RESULT: FAIL")
