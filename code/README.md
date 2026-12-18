# Programs

Each program runs from the repository root with `python3 -I -B code/<folder>/<name>.py`, prints what it checks and ends with `RESULT: PASS`. Its saved output is `code/outputs/<name>.txt`. Statement, equation, figure and section numbers in this list are those of version 2.0 of the paper. The nineteen programs marked "(version 1.0)" come from version 1.0; eighteen are unchanged, and `transitions/worked_example.py` adds Part 2 (the comparison with Ghosh, 2025, in Section 23). Their comments and printed lines use the numbering of version 1.0, except Part 2 of `transitions/worked_example.py`, which uses that of version 2.0; statement and equation numbers of version 1.0 are the same in version 2.0, and the sections numbered 19 to 21 in version 1.0 are Sections 23 to 25 in version 2.0 (the README of the repository gives the full map). Packages: see `requirements.txt` (sympy, mpmath, numpy, scipy, matplotlib); the rest is the Python standard library. Run times were measured on one laptop.

## headline: Numbers of the abstract, the introduction and the closing section

- `headline/headline_numbers.py`. (version 1.0) Recomputes in exact rationals (and sympy) the numbers of the abstract and the introduction of version 1.0: F(e) = e/(1 - gamma + gamma e) at e = 1% (2/101 and 100/199), the case gamma = 1, the points of Figure 1 at e = 1% and 5%, the welfare value 10^-4 + 9900/39601 of Theorem 9, and the two-agent examples of Section 6 (displacements, inverse row sums, limits 0 and 1/2). Command: `python3 -I -B code/headline/headline_numbers.py`. Run time: about 6 seconds. Output: `code/outputs/headline_numbers.txt`.

- `headline/summary_numbers.py`. The numbers quoted in the abstract, the introduction and the closing section of version 2.0, in one place: 2/101 and 100/199 (Corollary 3), the welfare value 10^-4 + 9900/39601 = 0.25009 (Theorem 9), 1448/5437 below 2/7 (the example with overlapping signals), 1 - exp(-1) (Theorem 23) and the stocks 0.6340, 0.9951 and about 0.1000 of the investment of 1% of capacity. Exact rational arithmetic; 30 digits for exp(-1). Command: `python3 -I -B code/headline/summary_numbers.py`. Run time: about 1 second. Output: `code/outputs/summary_numbers.txt`.

## frontier: The exact frontier and the uniform test

- `frontier/exact_error_bound.py`. (version 1.0) Theorem 1. Part A: inequality (3) in exact rational arithmetic on random multi-type, multi-state games with weights in [1/kappa, 1] and random and adversarial subjective laws, and tightness of Step 1. Part B: the attaining construction of Section 4, exactly, in random clipped linear classes. Part C (floating point): matching with several equilibria in two-agent games, both excesses, least-to-least, greatest-to-greatest and unrestricted pairs. Command: `python3 -I -B code/frontier/exact_error_bound.py`. Run time: about 3 minutes. Output: `code/outputs/exact_error_bound.txt`.

- `frontier/uniform_test.py`. (version 1.0) Theorem 2. The sufficiency identity exactly; every inequality of the splitting argument (floating point) for critical nonlinear and clipped linear H; the equivalence on two families (gamma <= 0.9; the chain) and for a single H with a nonzero fixed point. Command: `python3 -I -B code/frontier/uniform_test.py`. Run time: about 5 seconds. Output: `code/outputs/uniform_test.txt`.

## rates: Costs, rates and network exponents

- `rates/cost_function_and_linear_networks.py`. (version 1.0) Section 7: the cost function c(v) and the equivalence v <= G_b(v) iff c(v) <= e (exact rational cases and boundary equality); clipped linear networks (rho(A) < 1, the bounds on r, r/e tends to (I - A)^{-1} kappa) on random networks; the chain example and its limits. Command: `python3 -I -B code/rates/cost_function_and_linear_networks.py`. Run time: about 4 seconds. Output: `code/outputs/cost_function_and_linear_networks.txt`.

- `rates/nonlinear_examples.py`. (version 1.0) Section 8 and Corollary 3: the power and logarithmic rates (high-precision arithmetic), the multiple-root example (fixed points 0.32, 8/15, 0.64), the cycle, the star (unit weights), the marginal effects and the variance formula of the cancellation experiment. Command: `python3 -I -B code/rates/nonlinear_examples.py`. Run time: about 3 seconds. Output: `code/outputs/nonlinear_examples.txt`.

- `rates/network_exponents.py`. (version 1.0) Theorem 4 on an 8-node network with two critical blocks in series, a tie of exponents and a subcritical block: 80-digit roots against the predicted exponents and constants. Command: `python3 -I -B code/rates/network_exponents.py`. Run time: about 2 seconds. Output: `code/outputs/network_exponents.txt`.

## preferences: General preferences with curvature bounds

- `preferences/coupling_upper_bound.py`. Upper bound of Theorem 14. Part A (exact rational arithmetic): the coupling inequality of the proof and its consequence on random instances from 40 settings (curvature that depends on peers, non-monotone peer effects, unequal weights). Part B (40-digit floating point): all equilibria of 80 random two-agent economies under both laws; both excesses, the Hausdorff distance and every pair of equilibria against the least and the greatest fixed points of (16). Command: `python3 -I -B code/preferences/coupling_upper_bound.py`. Run time: about 3 minutes. Output: `code/outputs/coupling_upper_bound.txt`.

- `preferences/three_label_attainment.py`. Attainment in Theorem 14 by the three-label economy, for six primitive sets: the tilted marginals (sympy, exact), the peer modulus and the lower equilibrium (exact), and the subjective reply iteration against l + D_e^k(0) (40-digit floating point); reproduces e/(1 - gamma + gamma e) and (sqrt(3) - 1)/2. Command: `python3 -I -B code/preferences/three_label_attainment.py`. Run time: about 19 seconds. Output: `code/outputs/three_label_attainment.txt`.

- `preferences/uniform_robustness_intervals.py`. Theorem 15: the identity between (18) and (16) (sympy), the bracket bounds (exact), every inequality of the proof including the two-scale split on random classes (40-digit floating point), and three families showing that each test of (17) matters (exact). Command: `python3 -I -B code/preferences/uniform_robustness_intervals.py`. Run time: about 68 seconds. Output: `code/outputs/uniform_robustness_intervals.txt`.

- `preferences/rare_type_layers.py`. Proposition 16: the layered rare-type economy for n = 1, 2, 3 agents and depth up to 8, in exact rational arithmetic: the designated-profile probabilities, the conditional costs, unique equilibria under both laws, the displacement at most ||r|| and the convergence of the top layer to l + D_e^M(0). Command: `python3 -I -B code/preferences/rare_type_layers.py`. Run time: about 3 seconds. Output: `code/outputs/rare_type_layers.txt`.

- `preferences/preference_examples.py`. The class (15) and its examples, exact (sympy): bounds on marginals and the utility range on 300 random marginals; the special cases of (16) ((sqrt(3) - 1)/2 and 1/2); the borrowing example (-29/125, -1/5, the limit -11/50, the table, membership in the class with K = 4); the risk comparison. Command: `python3 -I -B code/preferences/preference_examples.py`. Run time: about 48 seconds. Output: `code/outputs/preference_examples.txt`.

## shared_models: Shared statistical models

- `shared_models/joint_feasibility.py`. Proposition 17 on the model with overlapping signals, exact (sympy): which proposed rows have a positive joint table in each class; neither shared class contains the other; opposed priors have no single joint table; the Cartesian-support step; the linear form of the cap. Command: `python3 -I -B code/shared_models/joint_feasibility.py`. Run time: about 5 seconds. Output: `code/outputs/joint_feasibility.txt`.

- `shared_models/shared_class_frontier.py`. Theorem 18 and Theorem 19 on random finite models: the reply bound (20) (exact, 750 pairs), the lower-estimate construction (floating point, 120 models), the construction (21) under both shape conditions and the limit lambda to one (floating point, 152 models), and the bounds of Theorem 19 for linear moduli (exact, 143 models). Command: `python3 -I -B code/shared_models/shared_class_frontier.py`. Run time: about 15 seconds. Output: `code/outputs/shared_class_frontier.txt`.

- `shared_models/cartesian_support_examples.py`. The three examples on the limits of the common-mass argument, exact: the frontier e, the overlap root 1 with every excess at most 0.999 (all numbers of the proof), and V(e) = sqrt(e) with unit stakes (8/15 > 1/2 with kappa = 2). Command: `python3 -I -B code/shared_models/cartesian_support_examples.py`. Run time: about 9 seconds. Output: `code/outputs/cartesian_support_examples.txt`.

- `shared_models/overlapping_signals.py`. The example with overlapping signals, exact: posteriors, the odds interval [1/2, 2], the errors (3/28, 3/20, 2/15, 1/6), the blocks of M, (I - M)^{-1} delta = (2361, 2797, 2542, 2896)/10874, the frontier 1448/5437, attainment by (21), the shared likelihood with root 2/7, and the fixed-game movements 5563/33176 and 320/4147. Command: `python3 -I -B code/shared_models/overlapping_signals.py`. Run time: about 1 second. Output: `code/outputs/overlapping_signals.txt`.

- `shared_models/fixed_prior_correlated_errors.py`. A fixed prior and correlated errors, exact: b = 6/13 and 12/19, the largest tilted distance 1/3 and the displacement 1/2; the covariance family, the movements in the fixed game, the law of the largest displacement and the quantile rule. Command: `python3 -I -B code/shared_models/fixed_prior_correlated_errors.py`. Run time: about 4 seconds. Output: `code/outputs/fixed_prior_correlated_errors.txt`.

## welfare: Welfare and policy

- `welfare/downstream_loss_binary_grid.py`. (version 1.0) Theorem 8 on all binary laws of the grid P(1), Q(1), A(0), A(1) in {0, 1/14, ..., 1} with every s of the grid (exact), and attainment by the follower construction of Section 15 at every grid pair (e, s). Command: `python3 -I -B code/welfare/downstream_loss_binary_grid.py`. Run time: about 2 minutes. Output: `code/outputs/downstream_loss_binary_grid.txt`.

- `welfare/aggregate_welfare_weighted.py`. (version 1.0) Theorem 9 with unequal stakes on the grid e in {k/12}, kappa in {1, 5/4, 3/2, 2, 3, 5}, s in {k/77}: the piecewise formula, endpoints, admissibility and exact value of the attaining follower, monotonicity; symbolic check of the matching derivatives. Command: `python3 -I -B code/welfare/aggregate_welfare_weighted.py`. Run time: about 28 seconds. Output: `code/outputs/aggregate_welfare_weighted.txt`.

- `welfare/welfare_numbers.py`. (version 1.0) Exact welfare numbers: (10) at e = 0.01, gamma = 0.99, the supremum 1/4 + e^2 and e without a common margin, (13) at the same parameters, the geometric D of Section 18, and the numbers of the worked example. Command: `python3 -I -B code/welfare/welfare_numbers.py`. Run time: about 1 second. Output: `code/outputs/welfare_numbers.txt`.

- `welfare/welfare_random_tests.py`. (version 1.0) Exact random tests of Theorem 8, of the weighted bound of Theorem 9 and of the upper bound of Theorem 11 on finite state spaces. Command: `python3 -I -B code/welfare/welfare_random_tests.py`. Run time: about 2 minutes. Output: `code/outputs/welfare_random_tests.txt`.

- `welfare/attaining_networks.py`. (version 1.0) The attaining finite networks of Theorem 9 (reverse and forward excess, gamma in {1/2, 9/10, 99/100}, kappa in {1, 2, 5}) and of Theorem 11, and the common-bound example of Section 17, built and checked exactly. Command: `python3 -I -B code/welfare/attaining_networks.py`. Run time: about 14 seconds. Output: `code/outputs/attaining_networks.txt`.

- `welfare/finite_program.py`. (version 1.0) Proposition 10: exact random converse constructions (values at x and y, equilibrium equations, modulus, objective) and the reduction of the number of atoms by linear programming (floating point). Command: `python3 -I -B code/welfare/finite_program.py`. Run time: about 2 minutes. Output: `code/outputs/finite_program.txt`.

- `welfare/policy_loss_search.py`. (version 1.0) Theorem 11: an adversarial floating-point search for a violation of (13); supplementary. Command: `python3 -I -B code/welfare/policy_loss_search.py`. Run time: about 5 minutes. Output: `code/outputs/policy_loss_search.txt`.

- `welfare/private_regret_bound.py`. Private regret for a fixed pair of priors, exact: equation (14) (primal and dual) and attainment by a two-commitment menu on 3000 random pairs of priors, the bound min(1, 2 TV) attained on the binary example, and the point-mass value min(1, e/(1-e)). Command: `python3 -I -B code/welfare/private_regret_bound.py`. Run time: about 3 seconds. Output: `code/outputs/private_regret_bound.txt`.

## transitions: Transition risks and the worked example

- `transitions/two_policy_bound.py`. (version 1.0) Proposition 12 by exact enumeration of paths: one transition on the grid (D_A, D_B) in {k/32}^2, two transitions with errors in {0, 1/4, 1/2, 3/4, 1}^4, and random history-dependent processes. Command: `python3 -I -B code/transitions/two_policy_bound.py`. Run time: about 5 seconds. Output: `code/outputs/two_policy_bound.txt`.

- `transitions/worked_example.py`. (version 1.0) The worked example of the dynamic welfare bound, exactly: Delta = V(1) - V(0) = 10^6/3997, the optimal actions, the normalized loss 9986003/39970000 > 0.2498, and D = 999/1999 at eta = 1/1000, beta = 999/1000. Part 2 recomputes every number of the comparison with the welfare bound of Ghosh (2025, Theorem 5): the hypotheses used there (probabilities in [0.001, 0.999], joint strict concavity, m0 = 1, m1 = 0.0002, c = 1), the Bernoulli divergence bound and k* = 1/999 in both directions (exact), the supremum over states of the one-step divergence in both directions (50-digit arithmetic on a grid), the right side of his bound times 1 - beta with and without the square root (0.002198..., 0.063398...; 50 digits, with exact rational upper bounds 0.0022 and 0.06342), the divergences between the laws of the state t periods ahead (exact closed form, checked against the recursion) and their limit (1/3) ln 2, and the right side at that limit (about 0.41 and 0.91). Command: `python3 -I -B code/transitions/worked_example.py`. Run time: about 8 seconds. Output: `code/outputs/worked_example.txt`.

- `transitions/repeated_transition_bound.py`. The bound that accounts for repeated transitions, in exact rational arithmetic on 3000 random finite problems, with equality on a two-state instance; its value 9991/9995 (about 0.9996) in the worked example; the example with two models (the probabilities in [0.0005, 0.9975], the density ratios 2 and 4, positive divergence of the second model). Command: `python3 -I -B code/transitions/repeated_transition_bound.py`. Run time: about 5 seconds. Output: `code/outputs/repeated_transition_bound.txt`.

## dynamics: Paths, learning and tests

- `dynamics/path_bound.py`. (version 1.0) Theorem 5: exact comparisons in random games, joint attainment by the construction, the time-first and error-first limits, the copying example and the discounted costs. Command: `python3 -I -B code/dynamics/path_bound.py`. Run time: about 10 seconds. Output: `code/outputs/path_bound.txt`.

- `dynamics/feedback_threshold.py`. (version 1.0) Theorem 6 on random irreducible networks (double precision; subcritical paths vanish, supercritical paths reach one positive root of (7) from three seeds), the two-agent numbers 2/3 and 1/3 and the two-step cycle exactly, and the three contamination limits of Section 12. Command: `python3 -I -B code/dynamics/feedback_threshold.py`. Run time: about 10 minutes. Output: `code/outputs/feedback_threshold.txt`.

- `dynamics/endogenous_tests.py`. (version 1.0) Proposition 7: exact pathwise comparisons of the actions with the random bound (8), attainment by the construction, and the persistence example (path 0, 1/8, 11/32, 93/128, 1; probability 85527/524288). Command: `python3 -I -B code/dynamics/endogenous_tests.py`. Run time: about 3 seconds. Output: `code/outputs/endogenous_tests.txt`.

## information: Investment before learning

- `information/optimal_investment.py`. The gap equation (22) against an independent Bellman iteration (double precision), the identities of the proof of Theorem 20 (sympy), Theorem 20 on 90 parameter sets times 11 priors (40-digit arithmetic), and the small-error response of the optimal action. Command: `python3 -I -B code/information/optimal_investment.py`. Run time: about 68 seconds. Output: `code/outputs/optimal_investment.txt`.

- `information/finite_date_bound.py`. Theorem 21: formula (23) against direct enumeration in 2940 exact cases (gamma from 0 to 2), saturation, the expected action and its date-t maximizer (30-digit grid). Command: `python3 -I -B code/information/finite_date_bound.py`. Run time: about 33 seconds. Output: `code/outputs/finite_date_bound.txt`.

- `information/finite_planning_horizon.py`. The finite planning horizon (double precision): the gap recursion against backward Bellman, one sign change of the first-order expression, beta q <= A_j <= A with A_j increasing to A, the path weights (exact, 200 cases), and convergence to the stationary value in one case. Command: `python3 -I -B code/information/finite_planning_horizon.py`. Run time: about 46 seconds. Output: `code/outputs/finite_planning_horizon.txt`.

- `information/uniform_price_stability.py`. Theorem 22: the bounds min(1, a/u) and min(1, a/u)/8 behind (24) (exact, 300 cases), the bounds on A(e) (40 digits, 400 random members), and the limits for depreciation, accumulation and growth. Command: `python3 -I -B code/information/uniform_price_stability.py`. Run time: about 45 seconds. Output: `code/outputs/uniform_price_stability.txt`.

- `information/long_run_price.py`. Theorem 23 and its table: the closed forms of (25) (sympy), the tail-sum formulas (exact), the small-action limits including an oscillating hazard (40 digits), 1 - exp(-1), the investment of 1% of capacity (0.6340, 0.9951, about 0.1000; waits 100, 10,000, 10) and the curves of Figure 2. Command: `python3 -I -B code/information/long_run_price.py`. Run time: about 7 seconds. Output: `code/outputs/long_run_price.txt`.

- `information/two_state_tests.py`. Tests when both states are possible: the two-sided gap equation and its root (sympy and an independent Bellman iteration), the slope 8/7, the long-run moments, the exact finite-date formula against enumeration, the passive test (E tau^2 = 6) and the dead-zone test (300 random cases). Command: `python3 -I -B code/information/two_state_tests.py`. Run time: about 21 seconds. Output: `code/outputs/two_state_tests.txt`.

- `information/welfare_and_regret.py`. Equation (26): both expressions against direct enumeration in 120 exact cases; the uniform vanishing of the private cost; the regrets of the passive and active experiments with full support (exact). Command: `python3 -I -B code/information/welfare_and_regret.py`. Run time: about 1 second. Output: `code/outputs/welfare_and_regret.txt`.

- `information/worst_prior.py`. The mean permanent price M(a) (exact; derivative and continuity in sympy), Theorem 25 (closed form, second derivative, continuity, the inequalities of the proof, brute force over 200 budgets) and the example: (sqrt(21) - 4)/4, f(B) < 0.54545, the prior 12/49, f(1/7) = 3147787/5764801 > 0.54603, the regret 57190939/230592040 = 0.248018. Command: `python3 -I -B code/information/worst_prior.py`. Run time: about 57 seconds. Output: `code/outputs/worst_prior.txt`.

## remediation: Who pays for remediation

- `remediation/cost_share_bound.py`. Theorem 26, tested with grid dynamic programs (floating point, stock and action grid 1/2000): sup_t S_t <= B e/(beta mu) in six cases at the largest admissible cap and at half of it, and the rise of the long-run stock as the share falls to zero. Command: `python3 -I -B code/remediation/cost_share_bound.py`. Run time: about 73 seconds. Output: `code/outputs/cost_share_bound.txt`.

- `remediation/no_test_exact_path.py`. The exact path without testing: the root r, the first-order conditions and the exact shortfall identity (exact rational arithmetic, four parameter sets), and a capped grid program (floating point) that follows the path inside the smallness region and fills the stock to one at q = 0.9 outside it, where the formula would give 0.675 (computed exactly). Command: `python3 -I -B code/remediation/no_test_exact_path.py`. Run time: about 5 seconds. Output: `code/outputs/no_test_exact_path.txt`.

- `remediation/slope_certificate.py`. The certified slope of the example with a linear test, exact: V_20(0) = 626045/6291456, the bounds 6917501/8388608 and 13847293/16777216, the enclosure (0.82463, 0.82537), and the value 3/32 of the problem without the cap. Command: `python3 -I -B code/remediation/slope_certificate.py`. Run time: about 16 seconds. Output: `code/outputs/slope_certificate.txt`.

- `remediation/linear_test_slope.py`. Theorem 28, tested with grid dynamic programs (floating point) for h(a) = a, a(1+a)/2, a/(1+5a) at q down to 10^-4: the slope of the long-run stock and of the probability of revelation against (1-beta)/mu [1 + lambda D(0)]. Command: `python3 -I -B code/remediation/linear_test_slope.py`. Run time: about 46 seconds. Output: `code/outputs/linear_test_slope.txt`.

- `remediation/rayleigh_limit.py`. Theorem 30, tested with grid dynamic programs (floating point) for (p, eta) = (1/2, 1) and (1/3, 1) at q down to 10^-5: the moments against the Rayleigh limits, the tail probabilities, the hazard relation (29) and the second-moment bound. Command: `python3 -I -B code/remediation/rayleigh_limit.py`. Run time: about 86 seconds. Output: `code/outputs/rayleigh_limit.txt`.

## figures: Figures

- `figures/worst_case_displacement.py`. (version 1.0) Draws Figure 1 (paper/worst_case_displacement.pdf) from the closed forms, in floating point, and compares them with upward iteration. Command: `python3 -I -B code/figures/worst_case_displacement.py`. Run time: about 5 seconds. Output: `code/outputs/worst_case_displacement.txt`.

- `figures/permanent_stock.py`. Draws Figure 2 (paper/permanent_stock.pdf) from the closed form of the expected permanent stock (floating point), after an exact comparison of the closed form with its series at rational points; checks the values at the ends of the plotted range and the single crossing. Command: `python3 -I -B code/figures/permanent_stock.py`. Run time: about 8 seconds. Output: `code/outputs/permanent_stock.txt`.
