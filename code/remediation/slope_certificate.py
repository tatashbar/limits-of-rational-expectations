"""The certified slope of the example with a linear test (beta = 1/2, mu = 2/3, h(a) = a),
in exact rational arithmetic.

D(0) = C_mu(0,1) - C_mu(0,0) = C_mu(0,1), the value of the informed good-state problem
  C(S,1) = -mu S^2/2 + max_a { beta a - a^2/2 + beta C(min(1,S+a),1) }.
Lower bound: V_20(0), 20 grid actions (grid 1/n, n = 1024) then zero investment, exact
  integers N_j = 6 n^2 2^j V_j.
Upper bound: V_20(0) + beta/(n(1-beta)) + beta^20 beta^2/(2(1-beta)).
Checks the printed numbers 626045/6291456, 6917501/8388608, 13847293/16777216 and the
decimal enclosure (0.82463, 0.82537) of the slope (3/4)(1 + D(0)) of Theorem 28.
Also prints the value 3/32 of the same problem without the cap at one (path
S_t = (3/4)(1-(2/3)^t)) and the optimal 20-step grid path, which fills the stock to its
cap: the capped informed optimum is strictly above the uncapped one.

Run from the repository root: python3 -I -B code/remediation/slope_certificate.py
"""
from fractions import Fraction as F


class CheckFailed(Exception):
    """Raised when a check fails."""


def require(cond, msg="check"):
    if not cond:
        raise CheckFailed(str(msg))

n = 1024
beta = F(1, 2); mu = F(2, 3)
N = [-4 * i * i for i in range(n + 1)]            # V_0 = -mu S^2/(2(1-beta)) = -(2/3) S^2
policies = []
for j in range(20):
    scale = 2 ** (j + 1)
    new = []; pol = []
    for i in range(n + 1):
        best = None; bk = None
        for k in range(0, n // 2 + 1):
            val = scale * (-2 * i * i + 3 * k * n - 3 * k * k) + N[min(n, i + k)]
            if best is None or val > best:
                best = val; bk = k
        new.append(best); pol.append(bk)
    N = new; policies.append(pol)
V20 = F(N[0], 6 * n * n * 2 ** 20)
ok = True
print("V_20(0) =", V20, "=", float(V20))
good = V20 == F(626045, 6291456)
print(("PASS" if good else "FAIL") + " V_20(0) = 626045/6291456")
ok &= good
err = beta / (n * (1 - beta)) + beta ** 20 * beta ** 2 / (2 * (1 - beta))
lo = F(3, 4) * (1 + V20)
hi = F(3, 4) * (1 + V20 + err)
print("no-test slope (1-beta)/mu =", (1 - beta) / mu)
ok &= ((1 - beta) / mu == F(3, 4))
print("lower 3/4(1+V20) =", lo, float(lo))
print("upper           =", hi, float(hi))
good = (lo == F(6917501, 8388608)) and (hi == F(13847293, 16777216))
print(("PASS" if good else "FAIL") + " bounds 6917501/8388608 and 13847293/16777216")
ok &= good
good = (F(82463, 100000) < lo) and (hi < F(82537, 100000))
print(("PASS" if good else "FAIL") + " enclosure (0.82463, 0.82537)")
ok &= good

# grid path of the 20-step problem from S=0
i = 0; path = []
for step in range(20):
    k = policies[19 - step][i]
    path.append((F(i, n), F(k, n)))
    i = min(n, i + k)
print("20-step grid optimum: first actions", [str(a) for (_, a) in path[:5]], "... final stock", F(i, n))

# uncapped linear-quadratic value: r = 2/3, S* = 3/4, a_t = (1/4)(2/3)^t
r = F(2, 3); Sstar = (1 - beta) / mu
require((1 - r) * (1 - beta * r) == beta * mu * r, 'check')
# sum_t beta^t [beta a_t - a_t^2/2 - mu S_t^2/2] in closed form
g = lambda x: 1 / (1 - x)                       # sum_t x^t
c = Sstar * (1 - r)
term1 = beta * c * g(beta * r)
term2 = c * c / 2 * g(beta * r * r)
term3 = mu / 2 * Sstar ** 2 * (g(beta) - 2 * g(beta * r) + g(beta * r * r))
uncapped = term1 - term2 - term3
print("uncapped informed value (no cap at one) =", uncapped, "=", float(uncapped))
good = (uncapped == F(3, 32)) and (V20 > uncapped)
print(("PASS" if good else "FAIL") + " uncapped value 3/32, below the capped lower bound V_20(0)")
ok &= good
print("RESULT: PASS" if ok else "RESULT: FAIL")
