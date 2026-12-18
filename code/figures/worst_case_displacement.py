"""Figure 1: exact worst-case displacements with a common error and equal stakes.

Curves, all with unit stakes (kappa = 1, so b = e):
  linear peer response h(s) = gamma * s:  F(e) = e / (1 - gamma + gamma * e)
      for gamma = 0.99 and gamma = 0.50 (Corollary 3);
  critical nonlinear peer response h(s) = s - s^2/2 (the power example of
      Section 8 with p = 2, c = 1/2; critical: h'(0) = 1): z is the least root of
      z = e + (1 - e) h(z), that is z = (-e + sqrt(e^2 + 2 e (1 - e))) / (1 - e).
The closed forms are compared with upward iteration of z -> e + (1 - e) h(z)
from zero. Floating point only.

Run from the repository root:  python3 -I -B code/figures/worst_case_displacement.py
Writes paper/worst_case_displacement.pdf (or the path given as argument).
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42
import matplotlib.pyplot as plt


def linear(e, gamma):
    return e / (1.0 - gamma + gamma * e)


def nonlinear_closed(e):
    return (-e + np.sqrt(e * e + 2.0 * e * (1.0 - e))) / (1.0 - e)


def least_root(e, h, steps=200000):
    z = 0.0
    for _ in range(steps):
        z_new = e + (1.0 - e) * h(z)
        if abs(z_new - z) < 1e-15:
            break
        z = z_new
    return z


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join("paper", "worst_case_displacement.pdf")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    ok = True
    for e in (0.001, 0.01, 0.03, 0.05):
        for g in (0.5, 0.99):
            it = least_root(e, lambda s: g * s)
            if abs(it - linear(e, g)) > 1e-9:
                ok = False
            print(f"linear gamma={g}: e={e}: closed {linear(e, g):.6f} iteration {it:.6f}")
        it = least_root(e, lambda s: s - s * s / 2.0)
        if abs(it - nonlinear_closed(e)) > 1e-6:
            ok = False
        print(f"nonlinear s-s^2/2: e={e}: closed {nonlinear_closed(e):.6f} iteration {it:.6f}")
    print(f"at e = 1%: gamma=0.5 {linear(0.01, 0.5):.4%}, gamma=0.99 {linear(0.01, 0.99):.4%}, "
          f"nonlinear {nonlinear_closed(0.01):.4%}")

    e = np.linspace(0.0, 0.05, 501)
    e_pos = e.copy()
    e_pos[0] = 1e-12
    curves = [
        (linear(e, 0.99), r"$\gamma=0.99$", "black", "-"),
        (nonlinear_closed(e_pos), "Nonlinear", "0.35", "--"),
        (linear(e, 0.5), r"$\gamma=0.50$", "0.55", "-."),
    ]
    curves[1][0][0] = 0.0

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.axvline(0.01, color="0.6", linestyle=":", linewidth=1.0)
    for y, label, color, ls in curves:
        ax.plot(e, y, color=color, linestyle=ls, linewidth=1.8)
        ax.plot([0.01], [np.interp(0.01, e, y)], marker="o", color=color, markersize=4)
        ax.annotate(label, xy=(0.05, y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=10, color="black")
    ax.set_xlim(0.0, 0.05)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(np.linspace(0, 0.05, 6))
    ax.set_xticklabels([f"{k}%" for k in range(6)])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Conditional probability error")
    ax.set_ylabel("Displacement")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.subplots_adjust(left=0.12, right=0.82, bottom=0.15, top=0.95)
    fig.savefig(out, metadata={"CreationDate": None})
    print("wrote", out)
    print("RESULT: PASS" if ok else "RESULT: FAIL")


if __name__ == "__main__":
    main()
