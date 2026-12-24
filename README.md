# The Limits of Rational Expectations: Belief Misspecification, Equilibrium Robustness, Learning, and Welfare

**Work in progress.** This text is still being revised. The latest version is always in this repository: check here for updates.

The Limits of Economic Policy — Research Series, Paper II. The series has eleven papers, all work in progress; for the most recent version of each, check its GitHub repository:

- Paper I: [The Limits of Economic Reform: Political Implementability, Private Information, and Credible Compensation](https://github.com/tatashbar/limits-of-economic-reform), DOI https://doi.org/10.5281/zenodo.25374272 (all versions).
- Paper II (this repository): [The Limits of Rational Expectations: Belief Misspecification, Equilibrium Robustness, Learning, and Welfare](https://github.com/tatashbar/limits-of-rational-expectations), DOI https://doi.org/10.5281/zenodo.25374124 (all versions).
- Paper III: [The Limits of Policy Counterfactuals: Partial Identification, Strategic Interaction, and Optimal Experimentation](https://github.com/tatashbar/limits-of-policy-counterfactuals), DOI https://doi.org/10.5281/zenodo.25372833 (all versions).
- Paper IV: [The Limits of Economic Aggregation: Heterogeneous Agents, Policy Switching, and Sharp Approximation Bounds](https://github.com/tatashbar/limits-of-economic-aggregation), DOI https://doi.org/10.5281/zenodo.25400047 (all versions).
- Paper V: [The Predictive Limits of Nash Equilibrium: Learning, Information, and Equilibrium Selection](https://github.com/tatashbar/predictive-limits-of-nash-equilibrium), DOI https://doi.org/10.5281/zenodo.25400049 (all versions).
- Paper VI: [The Limits of Market Stability: General Equilibrium and Optimal Price Adjustment under Information Delays](https://github.com/tatashbar/limits-of-market-stability), DOI https://doi.org/10.5281/zenodo.25400051 (all versions).
- Paper VII: [The Limits of Mechanism Design: Communication Constraints, Payment Caps, and Welfare in Multi-Item Auctions](https://github.com/tatashbar/limits-of-mechanism-design), DOI https://doi.org/10.5281/zenodo.25400054 (all versions).
- Paper VIII: [The Limits of AI and the Value of Human Judgment in Economic Policy](https://github.com/tatashbar/limits-of-ai-and-the-value-of-human-judgment), DOI https://doi.org/10.5281/zenodo.25435012 (all versions).
- Paper IX: [The Unobservable Foundations and Limits of Macroeconomic Policy: Joint Identification of Natural Interest Rates, Potential Output, Fiscal Capacity, and Optimal Stabilization](https://github.com/tatashbar/unobservable-foundations-and-limits-of-macroeconomic-policy), DOI https://doi.org/10.5281/zenodo.25574584 (all versions).
- Paper X: [The Distributional Foundations and Limits of Macroeconomic Policy: Household Heterogeneity, Wealth–Earnings Dependence, and Optimal Monetary and Fiscal Policy](https://github.com/tatashbar/distributional-foundations-and-limits-of-macroeconomic-policy), DOI https://doi.org/10.5281/zenodo.25574816 (all versions).
- Paper XI: [The Limits of Monetary Diagnosis: When the Gaps Are Unknown but the Policy Is Clear. Natural Interest Rates, Potential Output, and Fiscal Capacity under Debt-Service Feedback](https://github.com/tatashbar/limits-of-monetary-diagnosis), DOI https://doi.org/10.5281/zenodo.25577768 (all versions).

Tohid Atashbar. Version 2.3, 23 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25374124 (all versions). Version 2.3: https://doi.org/10.5281/zenodo.25614690

## What this is

A paper (`paper/limits_of_rational_expectations.pdf`, with its LaTeX source `paper/limits_of_rational_expectations.tex`, one file with the reference list inside, and the figures `paper/worst_case_displacement.pdf` and `paper/permanent_stock.pdf` that it includes), forty-six programs that recompute the numbers of the paper and test its theorems on examples (`code/`), and their saved outputs (`code/outputs/`).

## Changes in version 2.3

The series footnote and the series paragraph list Papers IX, X and XI.

Version 2.2 remains available under the DOI https://doi.org/10.5281/zenodo.25435560.

## Changes in version 2.2

Paper VIII of the series is named in the first-page footnote and in the paragraph on the series, and the abstract now counts eight papers; the paragraph on the series also gives the DOIs of Papers IV to VIII. No result changed.

Version 2.1 remains available under the DOI https://doi.org/10.5281/zenodo.25427768.

## Changes in version 2.1

Version 2.1 changes only the comparison with the welfare bound of Ghosh (2025, Theorem 5) in Section 23; no statement, number, equation, figure or program changed, and the paper still has 65 pages.

- **The reading of the bound.** The author of that bound has confirmed that k* in his Theorem 5 is meant as the supremum over dates of the Kullback-Leibler divergences between the distributions of the state under the two policies, as in his proof, and that the square root of the Bretagnolle-Huber step is missing from his display (17) by a slip in transcription. Section 23 now says that the statement can also be read with a one-step divergence at the same state, that under that reading the worked example lies above the right side, and that under the author's reading there is no conflict; the point is one of reading, and what the example shows is that repeated transitions matter.
- **After Proposition 31.** One sentence says that Proposition 31 works with a one-step total variation bound while the bound of Ghosh (2025) works with a supremum over dates of Kullback-Leibler divergences, and a short passage relates the term from the gap between two policies to the Euler-residual bounds of Santos (2000), which use the optimality of one of the policies. Santos (2000) is added to the references.
- **Programs.** Unchanged; `transitions/worked_example.py` already recomputes every number of the comparison.

Version 2.0 remains available under the DOI https://doi.org/10.5281/zenodo.25399946.

## Changes in version 2.0

- **New subtitle.** "Belief Misspecification, Equilibrium Robustness, Learning, and Welfare" (version 1.0: "Belief Misspecification, Equilibrium Robustness, and Welfare").
- **New material (Sections 19 to 22, and additions to Sections 10, 18 and 23).** Constrained scalar choices with bounded curvature: the exact two-way frontier (Theorem 14), a uniform test with borrowing limits (Theorem 15) and sharpness on games with unique equilibria (Proposition 16). Beliefs from one shared statistical model: a linear feasibility test (Proposition 17), a factor-two bracket that is exact for two response shapes (Theorem 18) and an expected-visits test for linear peer effects (Theorem 19). The private regret of one decision maker who optimizes under a wrong prior (Proposition 13). Investment that buys a chance of a conclusive public test: the optimal investment (Theorem 20), the exact price bound at each date (Theorem 21), a uniform stability test (Theorem 22), the time-first limits (Theorem 23, Corollary 24, the limit 1 - exp(-1)) and the prior that maximizes the squared damage (Theorem 25). Sharing future cleanup costs: a bound of order e (Theorem 26), the exact path without tests (Proposition 27), the small-error coefficient (Theorem 28), a bound for any continuous test probability (Proposition 29) and the square-root order with a Rayleigh limit (Theorem 30). In Section 23, a second subjective model for the worked example and a coupling bound for two policies (Proposition 31). Figure 2 is new.
- **Changes to the material of version 1.0.** Section 23 now compares, by the worked example of Section 18, with the welfare bound of Ghosh (2025, Theorem 5, in version 2 of the preprint): the example shows that a bound on the one-step divergence at the same state does not suffice for that inequality, and it does not contradict a bound stated with the divergences t periods ahead; the example states the hypotheses that the comparison uses (this comparison was prepared as version 1.1, which was not released separately). Short framing paragraphs were added (what makes a belief mistaken, the forward and reverse comparison, the inverse question of Section 7, the critical blocks of Section 9, the cohort benchmark of Section 10, the robust-policy contrast of Section 17); two definitions were made precise (nonempty compact sets in Section 3, a finite menu of at least two policies in Section 17), one sentence of Section 6 was reworded (each perturbed solution lies on a continuous equilibrium branch), and pointers to the new sections were added in Sections 8, 13 and 14. No statement of version 1.0 was changed in substance and none was weakened.
- **Front and closing pages.** New abstract, JEL codes (C72, D83, D84, D62) and keywords; introduction, "Relation to earlier work" (new credits: Chaudhuri, Monteleoni and Sarwate 2011; Rachev and Roemisch 2002; Pratt 1964; Carroll, Holm and Kimball 2021; Samet 1998; Feinberg 2000; Rodrigues-Neto 2012; Kamenica and Gentzkow 2011; Arieli, Babichenko, Sandomirskiy and Tamuz 2021; Golub and Morris 2020 for the matrix of the expected-visits test; Grossman, Kihlstrom and Mirman 1977; Easley and Kiefer 1988; Moscarini and Smith 2001; Keller, Rady and Cripps 2005; Fajgelbaum, Schaal and Taschereau-Dumouchel 2017; Kara and Yuksel 2019; Simchowitz et al. 2021), "What is proved and what remains open" and "How this work was carried out" rewritten for the whole text. The paper gives the DOIs of Papers I and III.
- **The series.** The series now has seven papers; a footnote on page 1 and the paragraph "The series" of Section 23 list all seven with their repositories.
- **Programs.** Twenty-seven new programs (forty-six in all); eighteen of the nineteen programs of version 1.0 are unchanged and give the same outputs; `transitions/worked_example.py` keeps its first part and adds Part 2, which recomputes the comparison with Ghosh (2025) of Section 23.

Version 1.0 remains available under the DOI https://doi.org/10.5281/zenodo.25374125.

## Statement numbers: version 1.0 to version 2.0

No statement of version 1.0 changed its number: the numbered statements of version 1.0 come first in version 2.0, in the same order, and the new statements continue after them. Equations (1) to (13), Figure 1, Table 1 and Sections 1 to 18 also keep their numbers. The sections numbered 19, 20 and 21 in version 1.0 ("Relation to earlier work", "What is proved and what remains open", "How this work was carried out") are Sections 23, 24 and 25 in version 2.0; the programs of version 1.0 refer to them by their old numbers. The last column gives the number in the author's revised text from which version 2.0 was built.

| Statement | Version 1.0 | Version 2.0 | Revised text of the author |
|---|---|---|---|
| Exact error bound | Theorem 1 | Theorem 1 | Theorem 1 |
| Uniform test | Theorem 2 | Theorem 2 | Theorem 2 |
| Common peer response | Corollary 3 | Corollary 3 | running text of Section 2.2 |
| Network exponents | Theorem 4 | Theorem 4 | Theorem 3 |
| Exact path bound | Theorem 5 | Theorem 5 | Theorem 14 |
| Feedback threshold | Theorem 6 | Theorem 6 | Theorem 15 |
| Exact bound under endogenous tests | Proposition 7 | Proposition 7 | bound (21), running text of Section 6.4 |
| Sharp loss for a downstream agent | Theorem 8 | Theorem 8 | Theorem 10 |
| Exact aggregate welfare loss | Theorem 9 | Theorem 9 | formula (13), running text of Section 5.2 |
| Exact finite program | Proposition 10 | Proposition 10 | Proposition 11 |
| Exact policy loss | Theorem 11 | Theorem 11 | Theorem 12 |
| Two-policy bound | Proposition 12 | Proposition 12 | Proposition 13 |

New statements of version 2.0:

| Statement | Version 2.0 | Revised text of the author |
|---|---|---|
| Private regret for a fixed pair of priors | Proposition 13 | equation (17), running text of Section 5.6 |
| The curvature bound | Theorem 14 | Theorem 4 |
| Uniform robustness on intervals | Theorem 15 | Theorem 5 |
| Sharpness with unique equilibria | Proposition 16 | Proposition 6 |
| Joint feasibility | Proposition 17 | Proposition 7 |
| Equilibrium displacement under coherent beliefs | Theorem 18 | Theorem 8 |
| A test based on expected visits | Theorem 19 | Theorem 9 |
| Optimal investment before revelation | Theorem 20 | Theorem 16 |
| The exact price bound at date T | Theorem 21 | Theorem 17 |
| Uniform stability across technologies | Theorem 22 | Theorem 18 |
| The price left after learning | Theorem 23 | Theorem 19 |
| The central example (limit 1 - exp(-1)) | Corollary 24 | running text of Section 7.5 |
| The maximum second moment | Theorem 25 | Theorem 20 |
| A positive cost share | Theorem 26 | Theorem 21 |
| Exact path without a test | Proposition 27 | running text and the box "Sharp rate" of Section 8.2 |
| The small-error coefficient | Theorem 28 | Theorem 22 |
| A bound for any continuous test probability | Proposition 29 | running text of Section 8.4 |
| The limiting distribution | Theorem 30 | Theorem 23 |
| A coupling bound for two policies | Proposition 31 | running text of Section 5.8 |

The new equations are (14) to (29) of version 2.0: (14) is (17) of the revised text, (15) to (21) are its (5) to (11), and (22) to (29) have the same numbers in both.

## The question

How far can small errors in agents' conditional probabilities move the equilibria of an economy in which agents respond to one another, and what is left after the agents learn? The paper answers this for statewise bounded target games: each agent, for each of its private types, chooses an action in [0,1] to minimize an expected weighted squared distance to a target that depends on the other agents' actions; stake weights differ by at most a factor kappa; each target moves by at most a peer-response bound H of the change in the peers' actions; and at every type the subjective conditional probabilities differ from the objective ones by at most e in total variation. It then extends the calculation to constrained scalar choices with bounded curvature and to beliefs drawn from one shared statistical model, and studies one investor whose investment buys a chance of a conclusive test while others pay for the cleanup of the stock it creates.

## Results and their status

1. **Theorem 1 (exact error bound).** The least fixed point r of the map that sends z to b + (1 - b)H(z), with b = kappa e/(1 - e + kappa e), bounds the distance from every equilibrium under one law to a matched equilibrium under the other, coordinate by coordinate, also with multiple equilibria; its norm is the exact supremum over the class of each excess and of the Hausdorff distance and is attained. *Proved; tested in exact rational arithmetic (matching with several equilibria in floating point).*
2. **Corollary 3 (common peer response).** With at least two agents, a common cap e, equal stakes and targets that move by at most gamma times the largest change among peers, the worst displacement is e/(1 - gamma + gamma e): 1.98% at gamma = 0.5 and 50.25% at gamma = 0.99 when e = 1%, and one at gamma = 1. *Proved; numbers recomputed exactly.*
3. **Theorem 2 (uniform test).** For families of such classes, including networks of growing size, the worst displacement tends to zero with the error if and only if the stake ratios are bounded and the peer-response bounds satisfy a uniform gap condition. *Proved; tested in floating point.*
4. **Rates and Theorem 4 (network exponents).** Cost function and optimal constants, clipped linear networks, power and logarithmic rates, jumps at multiple roots; exact leading exponents and constants for networks with critical components. *Proved; examples recomputed exactly or in high precision; Theorem 4 tested in 80-digit floating point.*
5. **Theorem 5, Theorem 6, Proposition 7 (dynamics).** Exact bounds along adjustment paths; a threshold for the feedback between actions and reported data under a specified adaptive rule; an exact pathwise bound under endogenous Bayesian tests. *Proved; Theorem 5 and Proposition 7 tested exactly, Theorem 6 in floating point (the two-agent numbers exactly).*
6. **Theorems 8, 9, 11, Propositions 10, 12, 13, 31 (welfare and policy).** Sharp loss for a downstream agent; the exact supremum over network size of the average welfare loss (with equal stakes, e = 1% and gamma = 0.99 it approaches about 0.2501, while each agent's own regret at fixed peer actions is at most 0.0001); a finite program for fixed networks; the exact regret of keeping a policy chosen under correct beliefs (equal stakes and h(v) < v); the exact worst regret when actions change transition risks; the exact private regret of one decision maker under a wrong prior, at most min(1, 2 TV); a coupling bound for two policies. *Proved; tested exactly (Proposition 10's atom reduction and an extra search for Theorem 11 in floating point).*
7. **Theorems 14, 15, Proposition 16 (constrained choices).** The least fixed point of an explicit map is the exact worst case over the class for constrained scalar choices whose marginal utility has curvature between two convex bounds; a uniform test that allows large stakes where feasible intervals are narrow; sharpness on games with unique equilibria (a supremum, approached with many rare types). *Proved; tested partly exactly, partly in 40-digit floating point; Proposition 16 exactly, with the root r computed in floating point.*
8. **Proposition 17, Theorems 18, 19 (shared models).** A linear feasibility test for joint posteriors; with a common prior or a shared likelihood the worst displacement lies between half of a fixed-point bound and the bound, with equality for two response shapes; for linear peer effects an expected number of visits decides uniform robustness. *Proved; Proposition 17 and Theorem 19 tested exactly, the constructions of Theorem 18 in double precision.*
9. **Theorems 20 to 23, Corollary 24, Theorem 25 (investment that buys information).** For one investor whose investment buys a chance of a conclusive test, with others paying for the cleanup of the stock: the optimal investment, the exact price bound at each date, a uniform stability test, and the limits of the worst price moments. When the project is worthless, with a permanent stock and a test probability equal to the investment, the worst expected price tends to 1 - exp(-1), about 0.6321, when the date is taken to infinity before the error goes to zero, and to zero in the other order. *Proved; tested exactly or in sympy, with limits and Bellman checks in floating point.*
10. **Theorems 26, 28, 30, Propositions 27, 29 (sharing cleanup costs).** A fixed positive cost share bounds the stock by a multiple of e for errors below an explicit cap; without tests the path is exact; as the error tends to zero the long-run gap is of order e when the test probability equals the investment and of order sqrt(e), with a Rayleigh limit, when it is the square root of the investment. *Proved; Proposition 27's identities tested exactly and the slope interval of Section 22 certified in exact arithmetic; Theorems 26, 28, 30 and Proposition 29 tested only numerically, by dynamic programs on grids.*

## What is known and is used as such

Maximal coupling for total variation, Brouwer's fixed-point theorem, the least fixed point of a monotone map, the Perron-Frobenius theorem, Caratheodory's theorem, the implicit function theorem, finite linear programming duality, Pinsker's inequality and Jensen's inequality. Closeness of conditional beliefs type by type appears qualitatively in the characterization of strategically close priors by Kajii and Morris (1998); for a single H, the condition that no nonzero v satisfies v <= H(v) is a small-gain condition of the type used by Dashkovskiy, Rueffer and Wirth (2007); the sufficiency half of Theorem 2 follows from Mironchenko, Kawan and Glueck (2021, Proposition 7.1); the curvature bound uses the familiar division of a change of marginal utility by a curvature bound (Chaudhuri, Monteleoni and Sarwate 2011); whether posteriors admit a common prior is a linear question (Samet 1998; Feinberg 2000; Rodrigues-Neto 2012); the matrix of the expected-visits test has the form of the interaction structure of Golub and Morris (2020); distorting a productive action to buy information is the active-learning motive of Grossman, Kihlstrom and Mirman (1977) and Easley and Kiefer (1988); uniqueness arguments of the kind used in Theorem 6 for monotone maps are in Kennan (2001) and Krause (1986); the tight fixed-policy value bound behind Proposition 12 is Lobel and Parr (2024). Section 23 of the paper gives all comparisons.

## Limits

The bounds are worst cases over a class; a given economy can be much less sensitive, and the attaining economies use rich state spaces or many rare types. The classes are far narrower than the rational-expectations models used in policy work; the question for unrestricted models remains open. Theorem 6 concerns a deterministic rule on reported shares, not Bayesian updating; Section 13 is exact only for its test technology. The welfare formula of Theorem 9 is a supremum over network size; Theorem 11 assumes equal stakes and h(v) < v. Theorems 14 and 15 cover scalar actions only. Theorem 18 is a factor-two bracket in general. Sections 21 and 22 concern one investor, a conclusive test whose probability does not depend on the quality, and a wrong initial prior as the only misspecification; the limit 1 - exp(-1) is for the expected price, with time taken to infinity first, a permanent stock, objective quality zero and an investor who pays none of the cleanup. Theorem 26 holds for errors below an explicit cap and Proposition 27 for e <= min(1/(4 beta), mu/2); Theorems 28 and 30 are leading terms as the error tends to zero, and for small p the limiting constants describe only very small errors.

## How to check

From the repository root, with Python 3 and the packages of `requirements.txt` (sympy, mpmath, numpy, scipy, matplotlib):

    python3 -I -B code/headline/summary_numbers.py

Each program prints what it checks and ends with `RESULT: PASS`; `code/README.md` describes each one and its run time (all together about forty minutes; `code/dynamics/feedback_threshold.py` alone about ten). The saved outputs are in `code/outputs/`. `MANIFEST.sha256` lists the SHA-256 of every file (text files read with LF line ends).

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI) and Claude Fable 5.2 (Anthropic), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of verification. Under that direction the results, their proofs and the first version of the text were obtained with Astra; separate checks, made with Claude Fable 5.2, went through the proofs, recomputed the examples and the numbers in exact arithmetic and compared the cited results with their sources, and led to corrections (some statements were restricted to the cases their proofs cover, some summary claims were narrowed to what the theorems show, results stated in running text were made numbered statements, several proofs were written out in full, symbols with two meanings were renamed, credits to earlier work were added and the description of several cited results was corrected). The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments in separate readings and corrected them where needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

See the section of that name in the paper.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive Board, or IMF management.

## Licence

Text, data and saved outputs: CC BY 4.0. Programs: MIT. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *The Limits of Rational Expectations: Belief Misspecification, Equilibrium Robustness, Learning, and Welfare.* Version 2.3, 23 December 2026. https://doi.org/10.5281/zenodo.25374124 (all versions); https://github.com/tatashbar/limits-of-rational-expectations. See `CITATION.cff`.

> This repository is part of the **experiments** I run in [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio) using different AI models. I choose each problem, propose an approach, and guide the work step by step. I follow the main reasoning and decide whether to accept it, reject it, or suggest an alternative. I generally review the text and code at a high level, looking more closely when needed. So if you ask me about a specific detail later, I'll probably need to revisit it to refresh my memory. Any errors are mine. The results have not yet been peer reviewed.
