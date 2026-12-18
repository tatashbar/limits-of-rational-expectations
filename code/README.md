# Programs

Each program runs from the repository root with `python3 -I -B code/<folder>/<name>.py`, prints what it checks and ends with `RESULT: PASS`. Its saved output is `code/outputs/<name>.txt`. Section and statement numbers are those of version 1.0 of the paper. Packages: see `requirements.txt` (sympy, mpmath, numpy, scipy, matplotlib); the rest is the Python standard library. Run times were measured on one laptop.

## headline: Numbers of the abstract and the introduction

- `headline/headline_numbers.py`. Recomputes in exact rationals (and sympy) every number of the abstract and the introduction: F(e) = e/(1 - gamma + gamma e) at e = 1% (2/101 and 100/199), the case gamma = 1, the points of Figure 1 at e = 1% and 5%, the welfare value 10^-4 + 9900/39601 of Theorem 9, and the two-agent examples of Section 6 (displacements, inverse row sums, limits 0 and 1/2). Command: `python3 -I -B code/headline/headline_numbers.py`. Run time: about 6 seconds. Output: `code/outputs/headline_numbers.txt`.

## frontier: Theorem 1 and Theorem 2

- `frontier/exact_error_bound.py`. Theorem 1. Part A: inequality (3) in exact rational arithmetic on random multi-type, multi-state games with weights in [1/kappa, 1] and random and adversarial subjective laws, and tightness of Step 1. Part B: the attaining construction of Section 4, exactly, in random clipped linear classes. Part C (floating point): matching with several equilibria in two-agent games, both excesses, least-to-least, greatest-to-greatest and unrestricted pairs. Command: `python3 -I -B code/frontier/exact_error_bound.py`. Run time: about 3 minutes. Output: `code/outputs/exact_error_bound.txt`.

- `frontier/uniform_test.py`. Theorem 2. The sufficiency identity exactly; every inequality of the splitting argument (floating point) for critical nonlinear and clipped linear H; the equivalence on two families (gamma <= 0.9; the chain) and for a single H with a nonzero fixed point. Command: `python3 -I -B code/frontier/uniform_test.py`. Run time: about 5 seconds. Output: `code/outputs/uniform_test.txt`.

## rates: Sections 7 to 9: costs, rates and Theorem 4

- `rates/cost_function_and_linear_networks.py`. Section 7: the cost function c(v) and the equivalence v <= G_b(v) iff c(v) <= e (exact rational cases and boundary equality); clipped linear networks (rho(A) < 1, the bounds on r, r/e tends to (I - A)^{-1} kappa) on random networks; the chain example and its limits. Command: `python3 -I -B code/rates/cost_function_and_linear_networks.py`. Run time: about 5 seconds. Output: `code/outputs/cost_function_and_linear_networks.txt`.

- `rates/nonlinear_examples.py`. Section 8 and Corollary 3: the power and logarithmic rates (high-precision arithmetic), the multiple-root example (fixed points 0.32, 8/15, 0.64), the cycle, the star (unit weights), the marginal effects and the variance formula of the cancellation experiment. Command: `python3 -I -B code/rates/nonlinear_examples.py`. Run time: about 3 seconds. Output: `code/outputs/nonlinear_examples.txt`.

- `rates/network_exponents.py`. Theorem 4 on an 8-node network with two critical blocks in series, a tie of exponents and a subcritical block: 80-digit roots against the predicted exponents and constants. Command: `python3 -I -B code/rates/network_exponents.py`. Run time: about 3 seconds. Output: `code/outputs/network_exponents.txt`.

## dynamics: Sections 10 to 13: paths, learning and tests

- `dynamics/path_bound.py`. Theorem 5: exact comparisons in random games, joint attainment by the construction, the time-first and error-first limits, the copying example and the discounted costs. Command: `python3 -I -B code/dynamics/path_bound.py`. Run time: about 10 seconds. Output: `code/outputs/path_bound.txt`.

- `dynamics/feedback_threshold.py`. Theorem 6 on random irreducible networks (double precision; subcritical paths vanish, supercritical paths reach one positive root of (7) from three seeds), the two-agent numbers 2/3 and 1/3 and the two-step cycle exactly, and the three contamination limits of Section 12. Command: `python3 -I -B code/dynamics/feedback_threshold.py`. Run time: about 9 minutes. Output: `code/outputs/feedback_threshold.txt`.

- `dynamics/endogenous_tests.py`. Proposition 7: exact pathwise comparisons of the actions with the random bound (8), attainment by the construction, and the persistence example (path 0, 1/8, 11/32, 93/128, 1; probability 85527/524288). Command: `python3 -I -B code/dynamics/endogenous_tests.py`. Run time: about 3 seconds. Output: `code/outputs/endogenous_tests.txt`.

## welfare: Sections 14 to 17: welfare and policy

- `welfare/downstream_loss_binary_grid.py`. Theorem 8 on all binary laws of the grid P(1), Q(1), A(0), A(1) in {0, 1/14, ..., 1} with every s of the grid (exact), and attainment by the follower construction of Section 15 at every grid pair (e, s). Command: `python3 -I -B code/welfare/downstream_loss_binary_grid.py`. Run time: about 2 minutes. Output: `code/outputs/downstream_loss_binary_grid.txt`.

- `welfare/aggregate_welfare_weighted.py`. Theorem 9 with unequal stakes on the grid e in {k/12}, kappa in {1, 5/4, 3/2, 2, 3, 5}, s in {k/77}: the piecewise formula, endpoints, admissibility and exact value of the attaining follower, monotonicity; symbolic check of the matching derivatives. Command: `python3 -I -B code/welfare/aggregate_welfare_weighted.py`. Run time: about 29 seconds. Output: `code/outputs/aggregate_welfare_weighted.txt`.

- `welfare/welfare_numbers.py`. Exact welfare numbers: (10) at e = 0.01, gamma = 0.99, the supremum 1/4 + e^2 and e without a common margin, (13) at the same parameters, the geometric D of Section 18, and the numbers of the worked example of Section 18. Command: `python3 -I -B code/welfare/welfare_numbers.py`. Run time: about 1 second. Output: `code/outputs/welfare_numbers.txt`.

- `welfare/welfare_random_tests.py`. Exact random tests of Theorem 8, of the weighted bound of Theorem 9 and of the upper bound of Theorem 11 on finite state spaces. Command: `python3 -I -B code/welfare/welfare_random_tests.py`. Run time: about 2 minutes. Output: `code/outputs/welfare_random_tests.txt`.

- `welfare/attaining_networks.py`. The attaining finite networks of Theorem 9 (reverse and forward excess, gamma in {1/2, 9/10, 99/100}, kappa in {1, 2, 5}) and of Theorem 11, and the common-bound example of Section 17, built and checked exactly. Command: `python3 -I -B code/welfare/attaining_networks.py`. Run time: about 15 seconds. Output: `code/outputs/attaining_networks.txt`.

- `welfare/finite_program.py`. Proposition 10: exact random converse constructions (values at x and y, equilibrium equations, modulus, objective) and the reduction of the number of atoms by linear programming (floating point). Command: `python3 -I -B code/welfare/finite_program.py`. Run time: about 2 minutes. Output: `code/outputs/finite_program.txt`.

- `welfare/policy_loss_search.py`. Theorem 11: an adversarial floating-point search for a violation of (13); supplementary. Command: `python3 -I -B code/welfare/policy_loss_search.py`. Run time: about 5 minutes. Output: `code/outputs/policy_loss_search.txt`.

## transitions: Section 18: transition risks

- `transitions/two_policy_bound.py`. Proposition 12 by exact enumeration of paths: one transition on the grid (D_A, D_B) in {k/32}^2, two transitions with errors in {0, 1/4, 1/2, 3/4, 1}^4, and random history-dependent processes. Command: `python3 -I -B code/transitions/two_policy_bound.py`. Run time: about 6 seconds. Output: `code/outputs/two_policy_bound.txt`.

- `transitions/worked_example.py`. The worked example at the end of Section 18, exactly: V(1) - V(0) = 10^6/3997, the optimal actions, the normalized loss 9986003/39970000 > 0.2498, and D = 999/1999 at eta = 1/1000, beta = 999/1000. Command: `python3 -I -B code/transitions/worked_example.py`. Run time: about 4 seconds. Output: `code/outputs/worked_example.txt`.

## figures: Figure 1

- `figures/worst_case_displacement.py`. Draws Figure 1 (paper/worst_case_displacement.pdf) from the closed forms, in floating point, and compares them with upward iteration. Command: `python3 -I -B code/figures/worst_case_displacement.py`. Run time: about 5 seconds. Output: `code/outputs/worst_case_displacement.txt`.
