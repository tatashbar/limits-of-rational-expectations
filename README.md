# The Limits of Rational Expectations: Belief Misspecification, Equilibrium Robustness, and Welfare

**Work in progress.** This text is still being revised. The latest version is always in this repository: check here for updates.

The Limits of Economic Policy — Research Series, Paper II. Paper I: [The Limits of Economic Reform: Political Implementability, Private Information, and Credible Compensation](https://github.com/tatashbar/limits-of-economic-reform). Paper III: [The Limits of Policy Counterfactuals: Partial Identification, Strategic Interaction, and Optimal Experimentation](https://github.com/tatashbar/limits-of-policy-counterfactuals).

Tohid Atashbar. Version 1.0, 18 December 2026. Not yet peer reviewed.
DOI: https://doi.org/10.5281/zenodo.25374124 (all versions). Version 1.0: https://doi.org/10.5281/zenodo.25374125

## What this is

A paper (`paper/limits_of_rational_expectations.pdf`, with its LaTeX source `paper/limits_of_rational_expectations.tex`, one file with the reference list inside, and the figure `paper/worst_case_displacement.pdf` that it includes), nineteen programs that recompute the numbers of the paper and test its theorems on examples (`code/`), and their saved outputs (`code/outputs/`).

## The question

How far can small errors in agents' conditional probabilities move the equilibria of an economy in which agents respond to one another? The paper answers this for statewise bounded target games: each agent, for each of its private types, chooses an action in [0,1] to minimize an expected weighted squared distance to a target that depends on the other agents' actions; stake weights differ by at most a factor kappa; each target moves by at most a peer-response bound H of the change in the peers' actions; and at every type the subjective conditional probabilities differ from the objective ones by at most e in total variation.

## Results and their status

Statement numbers are those of version 1.0.

1. **Theorem 1 (exact error bound).** The least fixed point r of the map that sends z to b + (1 - b)H(z), with b = kappa e/(1 - e + kappa e), bounds the distance from every equilibrium under one law to a matched equilibrium under the other, coordinate by coordinate, also with multiple equilibria; its norm is the exact supremum over the class of each excess and of the Hausdorff distance and is attained. *Proved; tested in exact rational arithmetic (matching with several equilibria in floating point).*
2. **Corollary 3 (common peer response).** With at least two agents, a common cap e, equal stakes and targets that move by at most gamma times the largest change among peers, the worst displacement is e/(1 - gamma + gamma e): 1.98% at gamma = 0.5 and 50.25% at gamma = 0.99 when e = 1%, and one at gamma = 1. *Proved; numbers recomputed exactly.*
3. **Theorem 2 (uniform test).** For families of such classes, including networks of growing size, the worst displacement tends to zero with the error if and only if the stake ratios are bounded and the peer-response bounds satisfy a uniform gap condition. *Proved; tested in floating point.*
4. **Rates and Theorem 4 (network exponents).** Cost function and optimal constants, clipped linear networks, power and logarithmic rates, jumps at multiple roots; exact leading exponents and constants for networks with critical components. *Proved; Section 7 and 8 examples recomputed exactly or in high precision; Theorem 4 tested in 80-digit floating point.*
5. **Theorem 5 (exact path bound).** Exact bounds along adjustment paths, attained at all dates at once. *Proved; tested exactly.*
6. **Theorem 6 (feedback threshold).** For the adaptive rule on reported shares, errors vanish if the spectral radius of A + C is at most one and converge to a unique positive pair above one. *Proved; tested in floating point; the two-agent numbers exactly.*
7. **Proposition 7 (exact bound under endogenous tests).** An exact pathwise bound under endogenous Bayesian tests. *Proved; tested exactly.*
8. **Theorem 8, Theorem 9, Proposition 10, Theorem 11, Proposition 12 (welfare and policy).** Sharp loss for a downstream agent; the exact supremum over network size of the average welfare loss (with equal stakes, e = 1% and gamma = 0.99 it approaches about 0.2501, while each agent's own regret at fixed peer actions is at most 0.0001); a finite program for fixed networks; the exact regret of keeping a policy chosen under correct beliefs (equal stakes and h(v) < v); and the exact worst regret when actions change transition risks. *Proved; tested exactly (Proposition 10's atom reduction and an extra search for Theorem 11 in floating point).*

## What is known and is used as such

Maximal coupling for total variation, Brouwer's fixed-point theorem, the least fixed point of a monotone map, the Perron-Frobenius theorem, Caratheodory's theorem and the implicit function theorem. Closeness of conditional beliefs type by type appears qualitatively in the characterization of strategically close priors by Kajii and Morris (1998); for a single H, the condition that no nonzero v satisfies v <= H(v) is a small-gain condition of the type used by Dashkovskiy, Rueffer and Wirth (2007); the sufficiency half of Theorem 2 follows from Mironchenko, Kawan and Glueck (2021, Proposition 7.1); uniqueness arguments of the kind used in Theorem 6 for monotone maps are in Kennan (2001) and Krause (1986), while the threshold and the application are ours; the tight fixed-policy value bound behind Proposition 12 is Lobel and Parr (2024). Section 19 of the paper gives all comparisons.

## Limits

The bounds are worst cases over a class; a given economy can be much less sensitive, and the attaining economies use rich state spaces. The class (quadratic targets, actions in [0,1], a per-type total-variation cap on conditional probabilities) is far narrower than the rational-expectations models used in policy work; the question for unrestricted models remains open. Theorem 6 concerns a deterministic rule on reported shares, not Bayesian updating; Section 13 is exact only for its test technology. The welfare formula of Theorem 9 is a supremum over network size; Theorem 11 assumes equal stakes and h(v) < v.

## How to check

From the repository root, with Python 3 and the packages of `requirements.txt` (sympy, mpmath, numpy, scipy, matplotlib):

    python3 -I -B code/headline/headline_numbers.py

Each program prints what it checks and ends with `RESULT: PASS`; `code/README.md` describes each one and its run time (all together about twenty-three minutes; `code/dynamics/feedback_threshold.py` alone about nine). The saved outputs are in `code/outputs/`. `MANIFEST.sha256` lists the SHA-256 of every file (text files read with LF line ends).

## How this work was carried out

The modeling work in this paper was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI) and Claude Fable 5.2 (Anthropic), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of verification. Under that direction the results, their proofs and the first version of the text were obtained with Astra; separate checks, made with Claude Fable 5.2, went through the proofs, recomputed the examples and the numbers in exact arithmetic and compared the cited results with their sources, and led to corrections (two statements were restricted to the cases their proofs cover, three summary claims were narrowed to what the theorems show, results stated in running text were made numbered statements, several proofs were written out in full, symbols with two meanings were renamed, credits to earlier work were added and the description of several cited results was corrected). The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments in separate readings and corrected them where needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

See the section of that name in the paper.

The views expressed are those of the author and do not necessarily represent the views of the IMF, its Executive Board, or IMF management.

## Licence

Text, data and saved outputs: CC BY 4.0. Programs: MIT. See `LICENSE`.

> This repository is part of my **experiments** with [my AI Studio](https://github.com/tatashbar/Economic-Modeling-Studio), using different AI models ([summary of all repositories](https://github.com/tatashbar/tatashbar/blob/main/REPOSITORIES.md)). I choose each problem, suggest how to attack it, and guide the work step by step. I follow the main reasoning, and accept it, reject it, or suggest another way. I usually do not read every line of the texts or the code, except in specific cases. So if you ask me later about a specific line, I will most probably need to go back and read it to refresh my memory. Any errors are mine. The results are not yet peer reviewed.
