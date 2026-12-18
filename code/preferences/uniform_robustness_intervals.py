"""Theorem 15 (uniform robustness on intervals): the steps of the proof, tested.

Part A (sympy, exact): (18) is (16) before clipping divided by 1-b, with
         odds t = e/(1-e), so that t kappa = b/(1-b).
Part B (exact rational arithmetic): for random convex U with 1 <= U' <= K the
         bracket U(1) - U(l+d) + U(l) lies in [1-d, K].
Part C (40-digit floating point, random classes with quadratic L, U and a linear
         capped peer modulus J):
   C1  0 <= r_i - H_i(r) <= min(s_i, t kappa_i K)        (H = D_0)
   C2  t kappa_i >= 1  implies  r_i >= min(s_i, 1/(2K))
   C3  p the root at odds t, p_i < s_i  implies  p_i - H_i(p) >= t(1 - p_i)/K
   C4  the two-scale split of the proof: H_j(v) <= H_j(p) + k H_j(w) and
       v_j - H_j(v) > m/2 for random test vectors v with ||v||_inf >= a.
Part D (exact): three families showing that each of the two tests in (17)
         matters: unbounded kappa with fixed widths (fails), kappa_n = n with
         widths 1/n (passes), and the chain of Section 7 (fails the gap test).

Run from the repository root: python3 -I -B code/preferences/uniform_robustness_intervals.py
"""
import math
import random
from fractions import Fraction as F
import sympy as sp
import mpmath as mp

mp.mp.dps = 40
rng = random.Random(5)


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


def part_a():
    Ll, Lld, Ul, Uld, U1, J, e, k = sp.symbols('Ll Lld Ul Uld U1 J e k', positive=True)
    b = k * e / (1 - e + k * e)
    t = e / (1 - e)
    six = ((1 - b) * Lld + b * Uld) - ((1 - b) * Ll + b * Ul) - ((1 - b) * J + b * U1)
    eight = (Lld - Ll) - J - t * k * (U1 - Uld + Ul)
    require(sp.simplify(six - (1 - b) * eight) == 0, 'check')
    print("Part A: (16) before clipping equals (1-b) times (18); t kappa = b/(1-b)")


def part_b(trials=3000):
    for _ in range(trials):
        K = F(rng.randint(1, 6))
        u1 = 1 + (K - 1) * F(rng.randint(0, 20), 20)
        u2 = (K - u1) / 2 * F(rng.randint(0, 20), 20)       # U' = u1 + 2 u2 a in [1,K]
        U = lambda x: u1 * x + u2 * x * x
        ell = F(rng.randint(0, 20), 20)
        d = (1 - ell) * F(rng.randint(0, 20), 20)
        br = U(1) - U(ell + d) + U(ell)
        require(1 - d <= br <= K, "bracket")
    print(f"Part B: bracket bounds 1-d <= U(1)-U(l+d)+U(l) <= K on {trials} exact cases")


def cv(x):
    if isinstance(x, mp.mpf):
        return x
    x = F(x)
    return mp.mpf(x.numerator) / x.denominator


class Klass:
    def __init__(self, n, K):
        self.n, self.K = n, K
        self.L, self.U, self.ell, self.s, self.kap = [], [], [], [], []
        for i in range(n):
            l1 = 1 + (K - 1) * F(rng.randint(0, 10), 20)
            l2 = (K - l1) / 2 * F(rng.randint(0, 10), 20)
            u1 = l1 + (K - l1) * F(rng.randint(0, 10), 20)
            u2max = (K - u1) / 2
            u2 = max(l2 + (l1 - u1) / 2, F(0))
            u2 = u2 + (u2max - u2) * F(rng.randint(0, 10), 10)
            require(l1 <= u1 and l1 + 2 * l2 <= u1 + 2 * u2 <= K and u2 >= 0, 'check')
            ell = F(rng.randint(0, 8), 10)
            s = (1 - ell) * F(rng.randint(0, 10), 10)
            self.L.append((l1, l2)); self.U.append((u1, u2))
            self.ell.append(ell); self.s.append(s)
            self.kap.append(F(rng.choice([1, 2, 3, 10, 40])))
        self.A = [[F(0) if i == j else F(rng.randint(0, 6), 10) for j in range(n)] for i in range(n)]

    def J(self, i, v):
        U1 = self.U[i][0] + self.U[i][1]
        return min(cv(U1), mp.fsum(cv(self.A[i][j]) * v[j] for j in range(self.n)))

    def D(self, i, v, t):
        """D_e in (16) at odds t = e/(1-e); t = 0 gives H = D_0."""
        k = cv(self.kap[i])
        b = t * k / (1 + t * k)
        L, U = self.L[i], self.U[i]
        B1 = (1 - b) * cv(L[0]) + b * cv(U[0])
        B2 = (1 - b) * cv(L[1]) + b * cv(U[1])
        Bf = lambda x: B1 * x + B2 * x * x
        ell, u = cv(self.ell[i]), cv(self.ell[i] + self.s[i])
        y = min(Bf(u), Bf(ell) + (1 - b) * self.J(i, v) + b * cv(U[0] + U[1]))
        x = y / B1 if B2 == 0 else (-B1 + mp.sqrt(B1 * B1 + 4 * B2 * y)) / (2 * B2)
        return max(mp.mpf(0), x - ell)

    def root(self, t):
        r = [mp.mpf(0)] * self.n
        for _ in range(20000):
            rn = [self.D(i, r, t) for i in range(self.n)]
            if max(abs(x - y) for x, y in zip(rn, r)) < mp.mpf(10) ** -34:
                return rn
            r = rn
        raise RuntimeError("no convergence")

    def H(self, v):
        return [self.D(i, v, mp.mpf(0)) for i in range(self.n)]


def part_c(nclasses=40):
    tol = mp.mpf(10) ** -25
    c1 = c2 = c3 = c4 = skipped = 0
    for _ in range(nclasses):
        K = F(rng.choice([1, 2, 4]))
        kl = Klass(rng.randint(1, 4), K)
        for t in [mp.mpf(1) / 1000, mp.mpf(1) / 50, mp.mpf(1) / 5, mp.mpf(1), mp.mpf(3)]:
            r = kl.root(t)
            Hr = kl.H(r)
            for i in range(kl.n):
                gap = r[i] - Hr[i]
                require(-tol <= gap <= min(cv(kl.s[i]), t * cv(kl.kap[i]) * cv(K)) + tol, "C1")
                c1 += 1
                if t * cv(kl.kap[i]) >= 1:
                    require(r[i] >= min(cv(kl.s[i]), 1 / (2 * cv(K))) - tol, "C2")
                    c2 += 1
                if r[i] < cv(kl.s[i]) - tol:
                    require(gap >= t * (1 - r[i]) / cv(K) - tol, "C3")
                    c3 += 1
        # C4: two-scale argument with the class's own roots
        if max(kl.s) == 0:
            continue
        a = max(cv(x) for x in kl.s) * rng.choice([mp.mpf(1), mp.mpf(1) / 2])
        t = mp.mpf(1)
        halv = 0
        while max(kl.root(t)) >= a / 2 and halv < 40:
            t /= 2
            halv += 1
        if halv == 40:
            skipped += 1      # roots do not vanish: the class fails the gap test
            continue
        p = kl.root(t)
        m = t * (1 - a / 2) / cv(K)
        t2 = t
        while max(kl.root(t2)) >= m / 2:
            t2 /= 2
        w = kl.root(t2)
        Hp, Hw = kl.H(p), kl.H(w)
        for i in range(kl.n):
            if p[i] < cv(kl.s[i]) - tol:
                require(Hp[i] <= p[i] - m + tol, 'check')
            require(Hw[i] <= w[i] + tol, 'check')
        for _ in range(60):
            v = [cv(x) * mp.mpf(rng.random()) for x in kl.s]
            jmax = max(range(kl.n), key=lambda i: cv(kl.s[i]))
            v[jmax] = max(v[jmax], a)               # ||v||_inf >= a
            if v[jmax] > cv(kl.s[jmax]):
                v[jmax] = cv(kl.s[jmax])
            if max(v) < a:
                continue
            rows = [i for i in range(kl.n) if kl.s[i] > 0]
            ratio = {i: max(v[i] - p[i], 0) / w[i] for i in rows}
            j = max(rows, key=lambda i: ratio[i])
            require(ratio[j] > 0 and p[j] < cv(kl.s[j]), 'check')
            k = int(mp.ceil(ratio[j]))
            vp = [min(v[i], p[i]) for i in range(kl.n)]
            piece = [max(v[i] - p[i], 0) / k for i in range(kl.n)]
            require(all(piece[i] <= w[i] + tol for i in rows), 'check')
            Hv = kl.H(v)
            Hvp = kl.H(vp)
            Hpiece = kl.H(piece)
            require(Hv[j] <= Hvp[j] + k * Hpiece[j] + tol, "subadditive split")
            require(Hvp[j] <= Hp[j] + tol and Hpiece[j] <= Hw[j] + tol, "monotone")
            require(v[j] - Hv[j] > m / 2 - tol, "uniform gap m/2")
            c4 += 1
    print(f"Part C: C1 {c1}, C2 {c2}, C3 {c3}, C4 {c4} checks on random classes "
          f"({skipped} classes with a nonzero v <= H(v) skipped in C4)")


def part_d():
    # D1: kappa_n = n, width 1, J = 0, L = U = a: r = b_n -> sup 1 at every e (test 2 fails).
    for e in [F(1, 10), F(1, 1000), F(1, 10 ** 6)]:
        n = 10 ** 9
        b = n * e / (1 - e + n * e)
        require(b > F(99, 100), 'check')
    # D2: kappa_n = n, width 1/n, J = 0: sup_n min(1/n, b_n) -> 0 (both tests pass).
    prev = None
    for e in [F(1, 10 ** k) for k in range(1, 8)]:
        sup = max(min(F(1, n), n * e / (1 - e + n * e)) for n in range(1, 20000))
        require(float(sup) <= 2 * math.sqrt(e), 'check')
        if prev is not None:
            require(sup < prev, 'check')
        prev = sup
    require(prev < F(1, 1000), 'check')
    # D3: chain H_1 = 0, H_i(v) = v_{i-1}, kappa = 1, L = U = a, width 1 (test 1 fails):
    # r_i = 1 - (1-e)^i; with n = ceil(1/e) the last entry exceeds 1 - exp(-1) - small.
    for e in [F(1, 10), F(1, 100), F(1, 1000)]:
        n = math.ceil(1 / e)
        r = [F(0)] * (n + 1)
        for i in range(1, n + 1):
            r[i] = e + (1 - e) * r[i - 1]
            require(r[i] == 1 - (1 - e) ** i, 'check')
        require(float(r[n]) > 1 - math.exp(-1) - 0.02, 'check')
    print("Part D: kappa unbounded with fixed width fails; kappa_n=n with width 1/n passes "
          "(sup decreasing to 0); the chain fails the gap test (last entry ~ 1 - 1/exp(1))")


if __name__ == "__main__":
    ok = run_part("Part A: identity between (18) and (16)", part_a)
    ok = run_part("Part B: bracket bounds", part_b) and ok
    ok = run_part("Part C: inequalities C1 to C4 of the proof on random classes", part_c) and ok
    ok = run_part("Part D: the three families", part_d) and ok
    print("RESULT: PASS" if ok else "RESULT: FAIL")
