"""Exact checks of the attaining economies of Sections 15 and 17 (Theorems 9 and 11).

Linear peer response h(v) = gamma v (gamma < 1), common error e, common
stake ratio kappa. Two mutually linked sources (the Section 4 construction:
on bit 0 the target is h(other source) with weight 1/kappa, on bit 1 the
target is 1 with weight 1) and N followers who respond to source 1 only.
Each agent's own state is independent of the others; a subjective law
changes only the agent's own marginal. Equilibria are computed exactly
(they are unique because gamma < 1) and verified as fixed points; all
targets are checked against the modulus |g(x) - g(y)| <= h(max_{j != i}
|x_j - y_j|) on random profile pairs.

(A) Section 15, reverse excess (objective sources at 0, subjective sources
    raise their bits to e) and forward excess (the swap): the average
    welfare change is [2 * source change + N * q L(e/q, s)] / (N + 2), never
    above (10), and tends to (10) as N grows.
(B) Theorem 11 attaining pair of policies (kappa = 1): baseline tie, regret
    N/(N+2) * (13), and a strict baseline choice for m slightly larger.
(C) Section 17 common bound example: regret 2 L ||r|| - eta when
    L ||r|| <= 1/2, and the supremum min(1, 2 L ||r||).
"""
import random
from fractions import Fraction as F

rng = random.Random(7)
ok = True


def check(name, cond):
    global ok
    if not cond:
        print("FAIL", name)
    ok = ok and cond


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


# ------------------------------------------------------------------ agents
# An agent is (atoms, target) where atoms = list of (P mass, Q mass, weight,
# label) and target(profile, label) -> value in [0, 1]. The profile is a
# tuple (v1, v2, x_3, ..., x_{N+2}); followers read v1 only.

def best_response(atoms, target, prof, law):
    idx = 0 if law == "P" else 1
    num = sum(a[idx] * a[2] * target(prof, a[3]) for a in atoms)
    den = sum(a[idx] * a[2] for a in atoms)
    return num / den


def obj_loss(atoms, target, prof, own):
    return sum(a[0] * a[2] * (own - target(prof, a[3])) ** 2 for a in atoms)


def source_agent(other, pi_P, pi_Q, kappa, gamma):
    atoms = [(1 - pi_P, 1 - pi_Q, 1 / kappa, 0), (pi_P, pi_Q, F(1), 1)]

    def target(prof, lab):
        return gamma * prof[other] if lab == 0 else F(1)
    return atoms, target


def follower_s12(e, kappa, q, s, gamma, forward):
    beta = e / q
    p = pb(beta)
    t = min(s, F(1, 2))
    atoms = [(e, F(0), F(1), 0), (F(0), e, F(1), 1)]
    if e < 1:
        ws = (q - e) / (1 - e)
        f1 = p / (1 - beta)
        atoms += [((1 - e) * f1, (1 - e) * f1, ws, 1),
                  ((1 - e) * (1 - f1), (1 - e) * (1 - f1), ws, 0)]

    def target(prof, th):
        hv = gamma * prof[0]
        br = min(t, hv) if forward else t - min(t, hv)
        return F(th) + (1 - 2 * F(th)) * br
    return atoms, target


def check_modulus(agents, gamma, n_agents, trials=40):
    for _ in range(trials):
        x = [F(rng.randint(0, 50), 50) for _ in range(n_agents)]
        y = [F(rng.randint(0, 50), 50) for _ in range(n_agents)]
        for i, (atoms, target) in enumerate(agents):
            mod = gamma * max(abs(x[j] - y[j]) for j in range(n_agents) if j != i)
            for a in atoms:
                gx, gy = target(tuple(x), a[3]), target(tuple(y), a[3])
                if not (0 <= gx <= 1 and abs(gx - gy) <= mod):
                    return False
    return True


def equilibrium(agents, law, src_val):
    """Sources at src_val (verified), followers best respond."""
    prof = [src_val, src_val] + [F(0)] * (len(agents) - 2)
    for i in range(2, len(agents)):
        prof[i] = best_response(*agents[i], tuple(prof), law)
    for i, ag in enumerate(agents):
        if best_response(*ag, tuple(prof), law) != prof[i]:
            return None
    return tuple(prof)


def avg_loss(agents, prof):
    return sum(obj_loss(*ag, prof, prof[i]) for i, ag in enumerate(agents)) / len(agents)


# --------------------------------------------------------------- (A)
countA = 0
for gamma in (F(1, 2), F(9, 10), F(99, 100)):
    for kappa in (F(1), F(2), F(5)):
        for e in (F(1, 100), F(1, 10), F(1, 3), F(3, 5), F(9, 10)):
            b = kappa * e / (1 - e + kappa * e)
            z = b / (1 - (1 - b) * gamma)
            s = gamma * z
            q0 = e + (1 - e) / kappa
            qstar = q0 if q0 * L(e / q0, s) >= L(e, s) else F(1)
            target10 = val10(e, kappa, s)
            check("q* attains (10)", qstar * L(e / qstar, s) == target10)
            for forward in (False, True):
                prev = None
                for N in (1, 4, 16, 64):
                    # reverse: P bits 0, Q bits e; forward: swapped
                    piP, piQ = (e, F(0)) if forward else (F(0), e)
                    agents = [source_agent(1, piP, piQ, kappa, gamma),
                              source_agent(0, piP, piQ, kappa, gamma)]
                    agents += [follower_s12(e, kappa, qstar, s, gamma, forward) for _ in range(N)]
                    zP = z if forward else F(0)
                    zQ = F(0) if forward else z
                    yP = equilibrium(agents, "P", zP)
                    xQ = equilibrium(agents, "Q", zQ)
                    check("equilibria verified", yP is not None and xQ is not None)
                    if N == 1:
                        check("targets admissible", check_modulus(agents, gamma, N + 2))
                    dW = avg_loss(agents, xQ) - avg_loss(agents, yP)
                    # follower change must be exactly q L(e/q, s)
                    fol = obj_loss(*agents[2], xQ, xQ[2]) - obj_loss(*agents[2], yP, yP[2])
                    check("follower change = q L(e/q, s)", fol == target10)
                    check("average change <= (10)", abs(dW) <= target10)
                    if prev is not None:
                        check("approaches (10) monotonically in N",
                              abs(target10 - dW) <= abs(target10 - prev))
                    prev = dW
                    countA += 1
                check("gap to (10) at N = 64 is O(1/N)", abs(target10 - prev) <= F(2, 66))
print(f"(A) Section 15 networks checked: {countA}")

# --------------------------------------------------------------- (B)
countB = 0
for gamma in (F(1, 2), F(4, 5), F(99, 100)):
    for e in (F(1, 100), F(1, 4), F(1, 2), F(16, 25), F(4, 5), F(1)):
        kappa = F(1)
        z = e / (1 - (1 - e) * gamma)
        s = gamma * z
        a = pos(1 - 2 * s)
        p = pb(e)
        U = p * (1 - p)
        sqU = {F(1, 4): F(1, 2), F(16 * 9, 625): F(12, 25), F(4, 25): F(2, 5), F(0): F(0)}[U]
        R13 = e * e + U - pos(a * sqU - s) ** 2
        for bump in (F(0), F(1, 1000)):
            m = a * sqU + (bump if a * sqU + bump <= F(1, 2) else 0)

            def follower_B(m=m):
                atoms = [(F(1, 2), F(1, 2), F(1), -1), (F(1, 2), F(1, 2), F(1), 1)]

                def target(prof, sg):
                    return F(1, 2) + sg * (m - min(m, gamma * prof[0]))
                return atoms, target
            for N in (2, 50):
                src = [source_agent(1, F(0), e, kappa, gamma), source_agent(0, F(0), e, kappa, gamma)]
                polA = src + [follower_s12(e, kappa, F(1), s, gamma, False) for _ in range(N)]
                polB = src + [follower_B() for _ in range(N)]
                if N == 2:
                    check("policy targets admissible",
                          check_modulus(polA, gamma, N + 2) and check_modulus(polB, gamma, N + 2))
                VPA = -avg_loss(polA, equilibrium(polA, "P", F(0)))
                VPB = -avg_loss(polB, equilibrium(polB, "P", F(0)))
                VQA = -avg_loss(polA, equilibrium(polA, "Q", z))
                VQB = -avg_loss(polB, equilibrium(polB, "Q", z))
                if bump == 0:
                    check("baseline tie", VPA == VPB)
                    check("regret = N/(N+2) * (13)", VQB - VQA == F(N, N + 2) * R13)
                else:
                    check("strict baseline choice of A", VPA > VPB or m == a * sqU)
                    check("regret close to (13)", abs(VQB - VQA - F(N, N + 2) * R13) <= F(2, 1000))
                countB += 1
print(f"(B) Theorem 11 policy pairs checked: {countB}")

# --------------------------------------------------------------- (C)
countC = 0
for Lr in [F(k, 20) for k in range(0, 30)]:      # L * ||r||
    for eta in (F(1, 1000), F(1, 100)):
        clip = lambda u: min(F(1), max(F(0), u))
        W1P, W2P = clip(F(1, 2) + eta), clip(F(1, 2))
        W1Q, W2Q = clip(F(1, 2) + eta - Lr), clip(F(1, 2) + Lr)
        check("first policy strictly best at baseline", W1P > W2P)
        reg = W2Q - W1Q
        check("regret <= min(1, 2 L||r||)", reg <= min(F(1), 2 * Lr))
        check("regret >= min(1, 2 L||r||) - eta", reg >= min(F(1), 2 * Lr) - eta)
        countC += 1
print(f"(C) Section 17 common-bound examples checked: {countC}")

print("RESULT: PASS" if ok else "RESULT: FAIL")
