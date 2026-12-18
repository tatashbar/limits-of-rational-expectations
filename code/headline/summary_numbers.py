"""The numbers quoted in the abstract, the introduction and the closing section of
version 2.0, recomputed in one place.

Exact rational arithmetic where the number is rational; 30-digit arithmetic for exp(-1).
  * F(e) = e/(1 - gamma + gamma e) of Corollary 3 at e = 1%: 2/101 (1.98%) at gamma = 1/2
    and 100/199 (50.25%) at gamma = 0.99;
  * the welfare value of Theorem 9 at e = 0.01, gamma = 0.99, kappa = 1:
    10^-4 + 9900/39601 = 0.25009..., against the agents' own bound e^2 = 0.0001;
  * the example with overlapping signals: the common-prior frontier 1448/5437 (0.2663)
    below the free-row bound 2/7 (0.2857);
  * the central example after Theorem 23: 1 - exp(-1) = 0.6321...;
  * the investment of 1% of capacity: mean permanent stock (1 - (1-h)^100)/(100 h) equal to
    0.6340 at h = a, 0.9951 at h = a^2 and about 0.1000 at h = sqrt(a).

Run from the repository root: python3 -I -B code/headline/summary_numbers.py
"""
from fractions import Fraction as Fr
import mpmath as mp

mp.mp.dps = 30
ok = True


def check(name, cond, detail):
    global ok
    ok = ok and bool(cond)
    print(("PASS " if cond else "FAIL ") + name + ": " + detail)


def F(e, g):
    """e/(1-g+g e)."""
    return e / (1 - g + g * e)


e = Fr(1, 100)
v1 = F(e, Fr(1, 2))
v2 = F(e, Fr(99, 100))
check("F(1%, 0.5) = 2/101, 1.98%", v1 == Fr(2, 101) and round(float(v1) * 100, 2) == 1.98, f"{v1} = {float(v1):.6f}")
check("F(1%, 0.99) = 100/199, 50.25%", v2 == Fr(100, 199) and round(float(v2) * 100, 2) == 50.25,
      f"{v2} = {float(v2):.6f}")

# welfare value with kappa = 1, e <= 1/2: e^2 + t(1-t), t = min(s, 1/2), s = gamma z, z = F
z = v2
s = Fr(99, 100) * z
t = min(s, Fr(1, 2))
W = e * e + t * (1 - t)
check("welfare value 10^-4 + 9900/39601 = 0.25009", W == Fr(1, 10000) + Fr(9900, 39601)
      and Fr(25009, 100000) < W < Fr(25010, 100000), f"{W} = {float(W):.7f}; own bound e^2 = {e * e}")

check("overlapping signals: 1448/5437 = 0.2663 < 2/7 = 0.2857",
      Fr(1448, 5437) < Fr(2, 7) and round(1448 / 5437, 4) == 0.2663 and round(2 / 7, 4) == 0.2857,
      f"1448/5437 = {1448 / 5437:.6f}, 2/7 = {2 / 7:.6f}")

lim = 1 - mp.exp(-1)
check("1 - exp(-1) = 0.6321", mp.nstr(lim, 4) == "0.6321", mp.nstr(lim, 12))


def stock(h):
    """E min(1, tau/100) with tau geometric of parameter h."""
    return (1 - (1 - h) ** 100) / (100 * h)


s1 = stock(Fr(1, 100))
s2 = stock(Fr(1, 10000))
s3 = stock(Fr(1, 10))
check("h = a = 1/100: 0.6340", round(float(s1), 4) == 0.6340, f"{float(s1):.6f}")
check("h = a^2: 0.9951", round(float(s2), 4) == 0.9951, f"{float(s2):.6f}")
check("h = sqrt(a) = 1/10: about 0.1000", abs(s3 - Fr(1, 10)) < Fr(5, 100000), f"{float(s3):.6f}")

print("RESULT: PASS" if ok else "RESULT: FAIL")
