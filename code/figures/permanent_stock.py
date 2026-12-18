"""Figure 2: expected permanent stock against the optimal investment before learning.

For a constant investment a before revelation, a permanent stock (gamma = 1) and a test
that reveals quality with probability h(a) after each investment, the stock is
min(1, a tau) with tau geometric of parameter h, so that (n = floor(1/a))
    E min(1, a tau) = a sum_{j<n} (1-h)^j + (1 - n a)(1-h)^n
                    = a (1 - (1-h)^n)/h + (1 - n a)(1-h)^n.
Four test technologies: h = a^2, a, sqrt(a) and 0.25, on a logarithmic grid of 451
points from a = 10^-5 to a = 0.1. The dashed line marks 1 - exp(-1), the limit of the
curve for h = a as a tends to zero (Theorem 23).
The closed form is compared with the series of its definition in exact rational
arithmetic at rational points; the plotted values are computed in floating point.

Run from the repository root:  python3 -I -B code/figures/permanent_stock.py
Writes paper/permanent_stock.pdf (or the path given as argument).
"""
import math
import os
import sys
from fractions import Fraction as Fr

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt

ok = True


def check(name, cond):
    global ok
    print(("PASS " if cond else "FAIL ") + name)
    ok = ok and bool(cond)


def mean_stock(a, h):
    """E min(1, a tau) in floating point (closed form)."""
    n = math.floor(1.0 / a)
    r = 1.0 - h
    return a * (1.0 - r ** n) / h + (1.0 - n * a) * r ** n


def mean_stock_exact(a, h):
    """The same in exact rational arithmetic (closed form with the finite sum)."""
    n = a.denominator // a.numerator
    return a * sum(((1 - h) ** j for j in range(n)), Fr(0)) + (1 - n * a) * (1 - h) ** n


def mean_stock_series(a, h):
    """E min(1, a tau) from the law of tau: sum_k h (1-h)^(k-1) min(1, a k)."""
    kmax = a.denominator // a.numerator + 1
    tot = sum((h * (1 - h) ** (k - 1) * min(Fr(1), a * k) for k in range(1, kmax + 1)), Fr(0))
    return tot + (1 - h) ** kmax


TECH = [
    (r"$h=a^2$", lambda a: a * a, "black", "-"),
    (r"$h=a$", lambda a: a, "0.45", "-"),
    (r"$h=\sqrt{a}$", lambda a: math.sqrt(a), "black", "-."),
    (r"$h=0.25$", lambda a: 0.25, "0.35", ":"),
]
NAMES = ["h=a^2", "h=a", "h=sqrt(a)", "h=0.25"]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join("paper", "permanent_stock.pdf")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    # exact comparison of the closed form with the series at rational points
    good = True
    for a in [Fr(1, 10), Fr(1, 7), Fr(3, 100), Fr(1, 100), Fr(1, 1000)]:
        for h in [a * a, a, Fr(1, 4), Fr(1, 10)]:
            if mean_stock_exact(a, h) != mean_stock_series(a, h):
                good = False
    check("closed form equals the series of its definition (exact, 20 rational cases)", good)
    good = True
    for a in [Fr(1, 10), Fr(1, 7), Fr(3, 100)]:
        for h in [a * a, a, Fr(1, 4)]:
            if abs(mean_stock(float(a), float(h)) - float(mean_stock_exact(a, h))) > 1e-12:
                good = False
    check("floating-point closed form agrees with the exact value to 1e-12", good)

    a_grid = np.logspace(-5, -1, 451)
    curves = [np.array([mean_stock(a, f(a)) for a in a_grid]) for _, f, _, _ in TECH]
    ends = [c[-1] for c in curves]
    print("values at a = 0.1:  " + ", ".join(f"{lab} {v:.6f}" for lab, v in zip(NAMES, ends)))
    print("values at a = 1e-5: " + ", ".join(f"{lab} {c[0]:.6f}" for lab, c in zip(NAMES, curves)))
    check("values at a = 0.1 are 0.956, 0.651, 0.309, 0.377 (three decimals)",
          [round(v, 3) for v in ends] == [0.956, 0.651, 0.309, 0.377])
    lim = 1.0 - math.exp(-1.0)
    check("at a = 1e-5: h = a^2 near 1, h = a near 1 - exp(-1), h = sqrt(a) and h = 0.25 near 0",
          abs(curves[0][0] - 1) < 1e-4 and abs(curves[1][0] - lim) < 1e-5
          and curves[2][0] < 0.004 and curves[3][0] < 1e-4)
    cross = sum(1 for i in range(1, len(a_grid))
                if (curves[2][i] > curves[3][i]) != (curves[2][i - 1] > curves[3][i - 1]))
    check("the curves for h = sqrt(a) and h = 0.25 cross once on the plotted range", cross == 1)
    check("every value lies in [0, 1]", all(0.0 <= v <= 1.0 for c in curves for v in c))

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for c, (label, _, color, ls) in zip(curves, TECH):
        ax.plot(a_grid, c, color=color, linestyle=ls, linewidth=1.8)
    ax.axhline(lim, color="black", linestyle=(0, (4, 3)), linewidth=0.8, zorder=5)
    offsets = {r"$h=\sqrt{a}$": -6, r"$h=0.25$": 6}
    for c, (label, _, _, _) in zip(curves, TECH):
        ax.annotate(label, xy=(a_grid[-1], c[-1]), xytext=(6, offsets.get(label, 0)), textcoords="offset points",
                    va="center", ha="left", fontsize=10, color="black")
    ax.set_xscale("log")
    ax.set_xlim(1e-5, 1e-1)
    ax.set_ylim(0.0, 1.02)
    ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
    ax.set_xticklabels(["0.00001", "0.0001", "0.001", "0.01", "0.1"])
    ax.minorticks_off()
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("Optimal investment before learning (log scale)")
    ax.set_ylabel("Expected permanent stock")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.subplots_adjust(left=0.12, right=0.82, bottom=0.15, top=0.95)
    fig.savefig(out, metadata={"CreationDate": None})
    print("wrote", out)
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
