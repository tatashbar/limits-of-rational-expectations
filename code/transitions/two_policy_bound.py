"""Proposition 12 (Section 18): exact checks by enumeration of paths.

D_j = sum_t omega_t [1 - prod_{k<t} (1 - eta_jk)].
Claims: (i) |V_Q(j) - V_P(j)| <= D_j for each policy;
        (ii) the worst regret over the class is min(1, D_(1) + D_(2)),
             attained by the absorbing construction of the proof.

Part 1 (1,089 value pairs): one transition, omega = (0, 1), so D_j = eta_j0;
  (D_A, D_B) on the grid {0, 1/32, ..., 1}^2.
Part 2 (625 pairs of two-transition paths): dates 0, 1, 2 with omega =
  (1/5, 2/5, 2/5); (eta_A0, eta_A1, eta_B0, eta_B1) in {0, 1/4, 1/2, 3/4, 1}^4.
In both parts the construction of the proof is built literally: states
U (unabsorbed), D1, D2 (absorbing); from U at date t the chain is absorbed
with probability eta_jt; the share min(x, eta_jt) goes to D2 and the rest
to D1, where x is the private action of a binary-target game with H = 0
(x = 0 under correct beliefs, x = eta_jt under subjective beliefs).
Rewards: policy A pays 0 on U, 1 on D1, 0 on D2; policy B pays
v = min(1, D_A/(1 - D_B)) on U (v = 1 if D_B = 1), 0 on D1, 1 on D2; a third
policy pays 0 everywhere.
Part 3: random history-dependent processes on three states with three
transitions and arbitrary history-dependent rewards in [0, 1]; at every
history the two regimes' next-state laws differ by at most eta_t in total
variation. Checks (i) and the regret upper bound for menus of three policies.
"""
import random
from fractions import Fraction as F
from itertools import product

rng = random.Random(14)
ok = True


def Dval(omega, etas):
    tot, surv = F(0), F(1)
    for t, w in enumerate(omega):
        tot += w * (1 - surv)
        if t < len(etas):
            surv *= 1 - etas[t]
    return tot


def chain_value(omega, etas, rewards, x_of_eta):
    """Exact value of the absorbing chain: rewards = dict state -> reward."""
    dist = {"U": F(1), "D1": F(0), "D2": F(0)}
    val = F(0)
    for t, w in enumerate(omega):
        val += w * sum(dist[s] * rewards[s] for s in dist)
        if t < len(etas):
            eta = etas[t]
            x = x_of_eta(eta)
            to2 = min(x, eta)
            to1 = eta - to2
            u = dist["U"]
            dist = {"U": u * (1 - eta), "D1": dist["D1"] + u * to1, "D2": dist["D2"] + u * to2}
    return val


def kernel_tv(eta):
    # TV between the two regimes' next-state laws (U, D1, D2) from U:
    # action x = 0 (correct beliefs) versus x = eta (subjective beliefs)
    def law(x):
        to2 = min(x, eta)
        return (1 - eta, eta - to2, to2)
    pP, pQ = law(F(0)), law(eta)
    return sum(abs(a - b) for a, b in zip(pP, pQ)) / 2


def run_construction(omega, etaA, etaB):
    DA, DB = Dval(omega, etaA), Dval(omega, etaB)
    v = F(1) if DB == 1 else min(F(1), DA / (1 - DB))
    rA = {"U": F(0), "D1": F(1), "D2": F(0)}
    rB = {"U": v, "D1": F(0), "D2": F(1)}
    P = lambda eta: F(0)
    Q = lambda eta: eta
    VPA, VQA = chain_value(omega, etaA, rA, P), chain_value(omega, etaA, rA, Q)
    VPB, VQB = chain_value(omega, etaB, rB, P), chain_value(omega, etaB, rB, Q)
    VP0 = VQ0 = F(0)
    good = True
    good &= all(kernel_tv(e) <= e for e in list(etaA) + list(etaB))
    good &= abs(VQA - VPA) == DA and abs(VQB - VPB) == DB          # (i) attained
    good &= VPA >= VPB and VPA >= VP0                               # A is a baseline optimum
    regret = max(VQA, VQB, VQ0) - VQA
    good &= regret == min(F(1), DA + DB)                            # (ii) attained
    good &= (VPA, VPB) == (DA, (1 - DB) * v) and (VQA, VQB) == (0, DB + (1 - DB) * v)
    return good


# Part 1
grid = [F(k, 32) for k in range(33)]
n1 = f1 = 0
for DA, DB in product(grid, grid):
    n1 += 1
    if not run_construction((F(0), F(1)), (DA,), (DB,)):
        f1 += 1
print(f"Part 1: value pairs {n1}, failures {f1}")

# Part 2
g5 = [F(k, 4) for k in range(5)]
omega = (F(1, 5), F(2, 5), F(2, 5))
n2 = f2 = 0
for a0, a1, b0, b1 in product(g5, g5, g5, g5):
    n2 += 1
    if not run_construction(omega, (a0, a1), (b0, b1)):
        f2 += 1
print(f"Part 2: pairs of two-transition paths {n2}, failures {f2}")
ok = ok and n1 == 1089 and n2 == 625 and f1 == 0 and f2 == 0

# Part 3: upper bounds on random history-dependent processes
S = 3
T = 3


def rand_law(k, den=12):
    w = [rng.randint(0, den) for _ in range(k)]
    if sum(w) == 0:
        w[0] = 1
    t = sum(w)
    return [F(x, t) for x in w]


def perturb(p, eta):
    """A law within TV eta of p: move up to eta of mass between states."""
    q = list(p)
    for _ in range(3):
        i, j = rng.randrange(S), rng.randrange(S)
        room = eta - sum(abs(a - b) for a, b in zip(p, q)) / 2
        mv = min(q[i], room) * F(rng.randint(0, 4), 4)
        q[i] -= mv
        q[j] += mv
    assert sum(abs(a - b) for a, b in zip(p, q)) / 2 <= eta
    return q


def random_policy(etas):
    kP, kQ, rew = {}, {}, {}
    for t in range(T + 1):
        for h in product(range(S), repeat=t + 1):
            if h[0] != 0:
                continue
            rew[h] = F(rng.randint(0, 10), 10)
            if t < T:
                p = rand_law(S)
                kP[h] = p
                kQ[h] = perturb(p, etas[t])
    return kP, kQ, rew


def value(kernel, rew, omega):
    val = F(0)
    frontier = {(0,): F(1)}
    for t in range(T + 1):
        val += omega[t] * sum(pr * rew[h] for h, pr in frontier.items())
        if t < T:
            nxt = {}
            for h, pr in frontier.items():
                for s_, q in enumerate(kernel[h]):
                    if q:
                        nxt[h + (s_,)] = nxt.get(h + (s_,), F(0)) + pr * q
            frontier = nxt
    return val


n3 = f3 = 0
for trial in range(300):
    omega = rand_law(T + 1, 8)
    pols = []
    for j in range(3):
        etas = [F(rng.randint(0, 8), 8) for _ in range(T)]
        kP, kQ, rew = random_policy(etas)
        VP, VQ = value(kP, rew, omega), value(kQ, rew, omega)
        D = Dval(omega, etas)
        n3 += 1
        if abs(VP - VQ) > D:
            f3 += 1
            print("FAIL (i)", VP, VQ, D)
        pols.append((VP, VQ, D))
    # regret with every baseline optimum (ties included)
    best = max(p[0] for p in pols)
    Ds = sorted((p[2] for p in pols), reverse=True)
    for jP, p in enumerate(pols):
        if p[0] == best:
            reg = max(q[1] for q in pols) - p[1]
            if reg > min(F(1), Ds[0] + Ds[1]):
                f3 += 1
                print("FAIL (ii)", reg, Ds)
print(f"Part 3: random history-dependent policies {n3}, failures {f3}")
ok = ok and f3 == 0

print("RESULT: PASS" if ok else "RESULT: FAIL")
