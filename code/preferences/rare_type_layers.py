"""Proposition 16 (sharpness with unique equilibria): the layered rare-type economy,
in exact rational arithmetic.

Primitives with linear L(a) = lam a and U(a) = mu a (so B is linear and every
reply is rational), lower endpoints l >= 0, and a linear capped peer modulus J.
For n = 1, 2, 3 agents, depth M = 1, 2, 4, 8 and eta = 1/10, 1/1000, 10^-6 the program
  * builds the joint objective law on (type profile, label) states (weight one and
    marginal -L(a) on the profiles that do not designate the type),
  * derives each type's conditional law from it and checks the designated-profile
    probability c_k and the conditional total variation cost c_k e,
  * computes the objective and subjective equilibria by iterating all best replies
    from the lower and from the upper corner (the two limits coincide, so each law
    has exactly one equilibrium),
  * checks that the objective equilibrium is the lower profile,
  * checks that the displacement is at most ||r|| (the upper bound of Theorem 14) and
    that the top layer tends to l + D_e^M(0) as eta tends to zero, with D_e^M(0)
    increasing to r as M grows. The distance is the maximum over types.
The least fixed point r itself is computed in double precision.

Run from the repository root: python3 -I -B code/preferences/rare_type_layers.py
"""
from fractions import Fraction as F
import itertools


class CheckFailed(Exception):
    """Raised when a check fails."""


def require(cond, msg="check"):
    if not cond:
        raise CheckFailed(str(msg))


def run_part(name, fn):
    """Run one part of the program and print PASS or FAIL with its name."""
    try:
        fn()
    except CheckFailed as exc:
        print("FAIL " + name + ": " + str(exc))
        return False
    print("PASS " + name)
    return True

CASES = [
    # n, kappa, e, lam, mu, ell, u, Gamma (J_i(v) = min(U(1), Gamma * sum_{j != i} v_j))
    (1, F(2), F(1, 5), F(1), F(2), F(1, 10), F(9, 10), F(0)),
    (2, F(1), F(1, 10), F(1), F(1), F(0), F(1), F(1, 2)),
    (2, F(3), F(1, 20), F(1), F(3), F(1, 5), F(4, 5), F(3, 4)),
    (3, F(2), F(1, 10), F(3, 2), F(2), F(1, 4), F(1), F(2, 5)),
]


def run_case(n, kappa, e, lam, mu, ell, u, Gam, M, eta):
    s = u - ell
    b = kappa * e / (1 - e + kappa * e)
    U1 = mu
    L1 = lam

    def J(v_others):
        return min(U1, Gam * sum(v_others))

    def Bf(x):
        return ((1 - b) * lam + b * mu) * x

    def g(z_others):
        return min(L1, Bf(ell) / (1 - b) + J([z - ell for z in z_others]))

    # ---- joint law on type profiles ----
    profiles = {tuple([0] * n): F(1)}
    for i in range(n):
        for k in range(1, M + 1):
            prof = tuple(k if j == i else k - 1 for j in range(n))
            require(prof not in profiles, 'check')
            profiles[prof] = eta ** k
    tot = sum(profiles.values())
    profiles = {p: m / tot for p, m in profiles.items()}

    def designated(prof):
        """owner (i,k) of a designated profile, or None for the all-zero profile"""
        if all(t == 0 for t in prof):
            return None
        k = max(prof)
        owners = [i for i in range(n) if prof[i] == k]
        require(len(owners) == 1 or n == 1, 'check')
        return owners[0], k

    # states: (profile, label of the profile's owner); objective labels (1-e, e, 0)
    def label_law(subjective):
        return {"c": 1 - e, "o": F(0) if subjective else e, "s": e if subjective else F(0)}

    def conditional(i, k, subjective):
        """conditional law of type (i,k) on states; subjective only for k >= 1"""
        law = {}
        for prof, pm in profiles.items():
            if prof[i] != k:
                continue
            d = designated(prof)
            if d == (i, k):
                for lab, q in label_law(subjective).items():
                    if q:
                        law[(prof, lab)] = law.get((prof, lab), 0) + pm * q
            else:
                for lab, q in label_law(False).items():      # labels irrelevant here
                    if q:
                        law[(prof, lab)] = law.get((prof, lab), 0) + pm * q
        tot = sum(law.values())
        return {st: m / tot for st, m in law.items()}

    # check c_k and TV
    for i in range(n):
        for k in range(1, M + 1):
            P = conditional(i, k, False)
            Q = conditional(i, k, True)
            dprof = tuple(k if j == i else k - 1 for j in range(n))
            ck = sum(m for (prof, lab), m in P.items() if prof == dprof)
            expect = F(1) if k == M else 1 / (1 + (n - 1) * eta)
            require(ck == expect, ("c_k", i, k, ck, expect))
            keys = set(P) | set(Q)
            tv = sum(abs(P.get(x, 0) - Q.get(x, 0)) for x in keys) / 2
            require(tv == ck * e and tv <= e, "conditional TV")

    def reply(i, k, law, x):
        """maximizer on [ell,u] of the tilted expected utility of type (i,k), given profile x"""
        # expected marginal = c0 - c1 * a (linear in a), times positive constants
        c0 = c1 = F(0)
        for (prof, lab), pm in law.items():
            d = designated(prof)
            if k >= 1 and d == (i, k):
                peers = [x[(j, prof[j])] for j in range(n) if j != i]
                if lab == "c":
                    w = 1 / kappa
                    c0 += pm * w * g(peers); c1 += pm * w * lam
                elif lab == "o":
                    c1 += pm * mu
                else:
                    c0 += pm * mu; c1 += pm * mu
            else:
                c1 += pm * lam                 # marginal -L(a), weight one
        a = c0 / c1
        return min(u, max(ell, a))

    laws = {}
    for i in range(n):
        for k in range(M + 1):
            laws[(i, k, False)] = conditional(i, k, False)
            laws[(i, k, True)] = conditional(i, k, True) if k >= 1 else laws[(i, k, False)]

    def equilibrium(subjective, start):
        x = {(i, k): start for i in range(n) for k in range(M + 1)}
        for _ in range(M + 3):
            x = {(i, k): reply(i, k, laws[(i, k, subjective)], x) for i in range(n) for k in range(M + 1)}
        x2 = {(i, k): reply(i, k, laws[(i, k, subjective)], x) for i in range(n) for k in range(M + 1)}
        require(x2 == x, "fixed point reached")
        return x

    eqs = {}
    for subj in (False, True):
        lo = equilibrium(subj, ell)
        hi = equilibrium(subj, u)
        require(lo == hi, "least = greatest: unique equilibrium")
        eqs[subj] = lo
    require(all(v == ell for v in eqs[False].values()), "objective equilibrium is the lower profile")
    disp = [max(eqs[True][(i, k)] - ell for k in range(M + 1)) for i in range(n)]

    # D_e iteration ((16)) for linear B
    def D(v, i):
        others = [v[j] for j in range(n) if j != i]
        val = ((1 - b) * J(others) + b * mu) / ((1 - b) * lam + b * mu)
        return min(s, val)
    v = [F(0)] * n
    for _ in range(M):
        v = [D(v, i) for i in range(n)]
    return disp, v


def r_limit(n, kappa, e, lam, mu, ell, u, Gam):
    """least fixed point of D_e in floating point (iteration from zero)"""
    b = float(kappa * e / (1 - e + kappa * e))
    s, lam, mu, Gam = float(u - ell), float(lam), float(mu), float(Gam)
    v = [0.0] * n
    for _ in range(100000):
        vn = [min(s, ((1 - b) * min(mu, Gam * (sum(v) - v[i])) + b * mu) / ((1 - b) * lam + b * mu))
              for i in range(n)]
        if max(abs(x - y) for x, y in zip(vn, v)) < 1e-15:
            return vn
        v = vn
    return v


def all_cases():
    for case in CASES:
        n = case[0]
        r = r_limit(*case)
        rn = max(r)
        prev_top = None
        for M in (1, 2, 4, 8):
            errs = []
            for eta in (F(1, 10), F(1, 1000), F(1, 10 ** 6)):
                disp, DM = run_case(*case, M, eta)
                require(max(disp) <= rn + 1e-12, "upper bound of Theorem 14")
                err = max(abs(d - x) for d, x in zip(disp, DM))
                errs.append(err)
            require(errs[2] <= errs[1] <= errs[0] and float(errs[2]) < 1e-5, "top layer -> l + D_e^M(0)")
            top = max(DM)
            if prev_top is not None:
                require(top >= prev_top, "D_e^M(0) nondecreasing in M")
            prev_top = top
            print(f"n={n} M={M}: displacement at eta=1e-6 {float(max(disp)):.10f}, "
                  f"||D_e^M(0)|| {float(top):.10f}, ||r|| {rn:.10f}, errors {[float(x) for x in errs]}")
        require(rn - float(prev_top) < 0.02 or n == 1, "D_e^M(0) approaches r")


if __name__ == "__main__":
    ok = run_part("layered economies: c_k, conditional costs, unique equilibria, displacement at most ||r||, "
                  "top layer tends to l + D_e^M(0)", all_cases)
    print("RESULT: PASS" if ok else "RESULT: FAIL")
