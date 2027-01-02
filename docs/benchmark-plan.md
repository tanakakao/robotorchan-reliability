# Benchmark and validation plan

## Reference cases
1. Linear normal: g=beta-u1, beta=1,2,3,4,5; exact Pf=Phi(-beta). Correlated linear normal g=b-a^T X, exact Phi((a^T mu-b)/sqrt(a^T Sigma a)).
2. Nonlinear quadratic: g=r^2-||U||^2; chi-square survival reference, multiple design points. Four-branch system: independent high-budget reference or verified quadrature; publish exact function definition.
3. Rare event: beta=4–6, compare MC/QMC/IS/subset/line; report zero-failure rates, relative error and cost. Do not use low-budget MC as truth.
4. GP/AL: smooth boundary, disconnected failure regions, narrow failure region, heteroscedastic noise and model misspecification. Compare random, Sobol, U, EFF, SUR and fixed surrogate with identical initial designs and true evaluation budgets.
5. System: independent and dependent series/parallel events with analytic or high-accuracy reference.
6. Temporal: Brownian motion crossing constant barrier (reflection principle for zero drift), discretization refinement; distinguish continuous truth.
7. Lifetime: synthetic Weibull/lognormal with independent right censoring, parameter recovery and coverage; compare survival estimates to external implementation.
8. Functional: f(t)=A+B t with jointly Gaussian coefficients, finite-grid joint event against high-accuracy integration; nonlinear target curve and localized violation. Compare independent-output, scalarized and functional GP models where applicable.
9. Multi-fidelity: biased cheap model with known high-fidelity truth; compare equal cost budgets.
10. RBDO: minimize d subject to P(X>d)<=p_target, X standard normal, exact optimum Phi^{-1}(1-p_target); nonlinear case with independent verification.

## Protocol
Use paired seeds and identical initial designs; default 20 independent replicates for research runs, increase if confidence intervals are unstable. CI uses small deterministic cases, not stochastic superiority assertions. Reference estimates include their own uncertainty. Record environment, commit, dtype, hardware, seeds, n_true, n_surrogate, cost, fit/optimization time, failures and all hyperparameters. Separate training, tuning and test data. Save raw machine-readable results and scripts, not only plots.

Metrics: absolute/relative Pf error, log10 error where defined, RMSE, interval coverage and width, coefficient of variation, ESS, convergence rate, true calls to target accuracy, wall time, regret, independently verified feasibility, false-safe rate. GP additionally NLPD/coverage and boundary classification; functional curves integrated error and simultaneous coverage. Report median/IQR and paired uncertainty intervals; do not omit failed runs. Handle zero estimates explicitly.

## Acceptance gates
Deterministic linear FORM reference: target absolute beta error <=1e-5 in float64, with residual tolerance scaled to problem. Probability arithmetic and transforms: compare to analytic references with documented tolerances. Stochastic estimators: assess bias/coverage over independent runs, not a single seed; predefine thresholds and sample sizes before final evaluation. AL advantage is an empirical question: report where it wins, ties or loses; do not require universal superiority. For RBDO report independent feasibility uncertainty; no passing based solely on surrogate prediction. Phase 1 may revise numerical thresholds with justification before experiments. Full benchmarks are separate from CI smoke tests.

## Phase 4 fixed design (specified before running the comparison)

Use 256 paired outer seeds 4000–4255 per problem, float64 CPU, one thread,
4096 evaluations per method and run. IID MC uses 4096 points. Randomized
Sobol uses 8 independent scrambles of 512 points. Both use 95% intervals
and a maximum model batch size of 512. No fitting, optimization or surrogates.

- Linear g = 2 − u₁ and quadratic g = 6 − u₁² − u₂² have known probabilities
  Φ(−2) and exp(−3). For each method require absolute mean bias within
  4 √(p(1−p)/(4096 × 256)), a common MC-scale regression threshold.
  Require at least 90% observed coverage for Wilson and at least 95% for
  conservative replicate Hoeffding intervals. These are smoke checks, not
  a guarantee of calibration. Report widths too.
- Rare linear g = 5 − u₁ uses Φ(−5). Report zero rates, bias and coverage
  descriptively. Require positive upper bounds on every zero count and
  correct accounting on every run. Do not require rare hits or use a zero
  point estimate as evidence of safety.
- Record per-run counts, estimates, uncertainty, timing and status alongside
  the script. Report failures explicitly. Any unsuccessful run fails the gate.
  Keep this comparison separate from deterministic CI.

## Phase 5 deterministic checks

Use both HLRF variants on the linear references and require the float64
β error below 1e−5. Check scaled residual and stationarity separately.
For g = 3 − u₁ + k u₂²/2, k in {0, 0.4, −0.1}, verify the theoretical
design point (3,0), curvature to 1e−12 and Breitung probability to 1e−14.
Compare with OpenTURNS 1.28 to absolute tolerance 1e−12. Separately
integrate the conditional normal tail on [−10,10] using composite Simpson
with 8192 and 16384 panels. Require a change below 1e−14. Tabulate signed
relative approximation errors without imposing a ranking. No random
sampling, fitting, tuning, surrogate evaluations or GPUs are involved.

## Phase 6 fixed design

Use paired seeds 6000–6127, one CPU thread and float64. Allow 4096 true
evaluations per run with unit cost, batch size 1024, no fitting or surrogate.
Use MC (4096), Sobol (8 × 512), ordinary IS (4096) and line sampling
(64 lines, radius 8, 15 cells, 48 bisections per transition for one-sided
cases and 24 for two tails). No unspent budget is recycled. All problems
have two independent standard normal inputs. Lines run along the first
axis. IS centers are the known design points, equally weighted.

- Use 4 − 0.96u₁ − 0.28u₂, 5 − u₁ and 6 − u₁ with truth Φ(−β).
  Include 5 − |u₁| with truth 2Φ(−5) and the Phase 5 quadratic
  3 − u₁ + 0.2u₂² with the same independently integrated reference.
- Require success, valid accounting and positive upper endpoints throughout.
  Require mean IS bias within four empirical standard errors of the mean
  across seeds and at least 85% coverage of nominal 95% normal intervals.
  For nonconstant line integrals use the same bias gate and at least 95%
  Hoeffding coverage. For constant integrals require every relative error
  below 1e−6. For IS and varying line integrals require the RMS reported SE
  within a factor of two of the across-seed standard deviation.
- MC/QMC are descriptive baselines, with no required hits. Report zero rates,
  cost, bias, RMSE, coverage, interval width, quartiles and paired differences
  in absolute error. These checks flag regressions on the specified examples.
  They cannot establish general coverage or rule out missed modes.

## Phase 7 fixed design

Reuse all five Phase 6 reference problems, including both tails and the
independently integrated quadratic. No known centers or preferred directions
enter subset simulation. Use 32 outer seeds 7000–7031 per case, 8 independently
seeded complete products per run, 2000 points per population, minimum 200
chains, pCN innovation scale 0.5, 20 levels maximum and batch size 1024.
Use one CPU thread and float64, no fitting or surrogate. Cap true evaluations
at 8 × (2000 + 19 × 1800) = 289600 per run. Count every proposed point
including rejections. Actual costs depend on threshold progression and ties.
Do not rank these results against Phase 6 at a different budget.

- Require completion, strictly decreasing positive intermediate thresholds,
  final threshold zero, correct accounting, positive probabilities and
  agreement with products reconstructed from counts on every run.
- Require mean absolute relative bias |mean(P̂)/P − 1| ≤ 15% per problem
  and RMS reported SE within a factor of two of the empirical standard
  deviation across the 32 runs. These are regression thresholds for a
  potentially biased adaptive algorithm. Report signed bias, RMSE, zero
  rate, quartiles, 95% replicate bound widths, observed reference inclusion
  and mixing. No nominal coverage claim for the true failure probability.
- Separately compare OpenTURNS 1.28 SubsetSampling on β = 5 with 32 seeds,
  2000 points per level, probability target 0.1 and proposal range 2.
  Report dispersion and actual counts descriptively. Kernels and random
  streams differ. The analytic value remains the reference.

### Post-hoc sensitivity check

After the primary run, repeat the β = 6 problem (largest observed absolute
relative bias) with 8000 points and at least 800 chains per level, four times
the maximum budget. Keep the same outer seeds and every other setting. Report
the paired change relative to truth and its across-pair standard error.
This exploratory comparison does not change the original acceptance gates.

## Phase 8 fixed design

For uniform X on [0,1], use four latent scalar margins. The smooth linear
case is 0.73 − X, the two tails use (X − 0.1)(0.9 − X), the noisy case
uses the same linear function with independent Gaussian training noise
of known SD 0.02 + 0.1X, and the narrow case uses
0.5 − 1/(1 + ((X − 0.43)/0.01)²). True Pf is 0.27, 0.20, 0.27 and 0.02.
Use seeds 8000–8019, one CPU thread, float64, and paired input designs.

- Fit robotorchan SingleTaskGP by its native fit() on 16 scrambled Sobol
  sites. Use fixed training variance 1e−6 on noiseless problems. Use seed
  offsets +100 for noise and +200 for fitting. No tuning on validation data.
- Use 256 IID integration points (+300), 1024 joint paths (+400) and
  512 separate IID physical validation points (+500) with noiseless margins.
  Check latent 95% pointwise coverage, NLPD, RMSE, Brier score and boundary
  errors. Compare the integrated GP mean and plug-in fractions with truth.
  Re-evaluate the GP on a separate midpoint grid of 4096 points to diagnose
  surrogate error separately from input sampling. This is a numerical
  reference for the fitted model, not an exact integral.
- Require all runs to complete, 528 true and 4864 surrogate points per
  trial including the grid, and absolute mean integration discrepancy from
  the grid below 0.03 for each case. Require absolute mean joint path
  discrepancy from the marginal integral on the same sites below 0.01.
  Require mean absolute grid error below 0.025 for the linear and two-tail
  cases. Treat noise and misspecification descriptively. Report calibration
  even if it is poor. No guarantee of true Pf interval coverage.

## Phase 9 fixed design

Reuse the four Phase 8 problems, uniform input, paired seeds 8000–8019,
training noise (+100), fit seed (+200), integration seed (+300), independent
physical validation seed (+500), upstream GP fit() and one CPU float64
thread. Use the same 16 scrambled Sobol training points and eight additional
true evaluations for each of six policies. Hold hyperparameters of the
procedure fixed across runs. Refit GP parameters on all available data.

- Random uses the first eight of 128 IID uniform pool points (+600).
  Sobol continues the initial sequence by eight. Fixed adds the eight
  evenly spaced cell midpoints. These three nonadaptive surrogate
  baselines fit once on all 24 points. The Phase 8 initial-only comparison
  used fewer training points and is excluded from equal-budget rankings.
- U, EFF (bandwidth 2) and SUR use the same 128 candidates. Select four
  batches of two with minimum physical separation 0.002 and refit after
  each batch. SUR uses the known variance of a new observation at each
  site. The noisy scenario pairs standard normal errors by acquisition
  order, keeping previous observations unchanged on every refit.
- Integrate with 4096 IID inputs in batches of 256. Score the final GP on
  512 independent noiseless validation points. Each run must charge 536
  true evaluations and 4608 surrogate points plus 512 for active methods.
  Count unit costs, time all fits and save selected sites and seeds.
- Require all trials to complete within these totals, with no duplicate
  training sites or validation leakage and correct active batch separation.
  Require mean absolute Pf error below 0.04 on each noiseless smooth linear
  and two-tail problem. Report errors, false-safe fractions, calibration
  and paired 95% bootstrap intervals for mean absolute error differences
  against random (2000 seed resamples, seed 19). Report narrow failure
  regions missed by every training site. No superiority gate, and no
  calibration or accuracy guarantee under misspecification or noise.

## Phase 10 fixed design

Use the [Phase 9 design](#phase-9-fixed-design) for the four known
probabilities, 20 paired seeds, 16 initial points, U acquisitions in
batches of two up to eight additions, pool, noise, fit and 512 held-out
validation points. Compare fixed-budget U against monitored U. Freeze
the settings before the comparison. Use one CPU float64 thread.

- Each monitored fit (including the initial fit) uses the same 256 IID
  inputs (+700), 1024 joint paths (+800) and level 0.90. Require two
  consecutive resolved checks with outer epistemic radius ≤ 0.01,
  integration SE ≤ 0.03 and absolute mean change ≤ 0.005. No tuning
  against validation or truth. At the cap retain a diagnostic for
  nonconverged runs. No successful estimate on nonconvergence.
- Both policies use independent final integration (+300) with 512 IID
  sites and 1024 paths (+400), level 0.90. Record the empirical credible
  interval and the integration interval separately. Afterward charge a
  separate 512 true evaluations for the actual failure fraction on those
  same sites, and 4096 surrogate evaluations on the Phase 8 midpoint
  grid for a lower-noise model comparison. Neither enters the decision.
- A false stop means a convergence declaration with absolute midpoint
  GP probability error above 0.01 against the exact physical Pf. Count
  errors of the reported IID estimate above 0.01 separately. Report
  denominators, early stops, missed regions, validation, empirical
  finite-grid coverage, paired error differences and saved training points.
  There is no required stop rate or guarantee of physical calibration.
- Require the same selected prefix, correct accounting, no runtime
  failures, no convergence at unresolved tails, and absolute case-average
  path mean minus marginal mean below 0.005. Include capped runs in the
  comparisons. For R acquired batches require 16 + 2R + 512 true points
  and 128R + 1024 surrogate points plus 256(R+1) if monitored, before
  post-run diagnostics. Fixed runs must use all four batches.

## Phase 11 fixed design

Use the Phase 4 CPU float64 protocol with 256 paired seeds 11000–11255
per case. Use 4096 points per method and seed, IID MC or eight independent
512-point scrambled Sobol nets. Set batch size 512, level 0.95, unit true
cost, no fitting or surrogates. Record system and component counts. For
each case and estimator require all runs to succeed with eight calls,
4096 true points and zero surrogate points. Require absolute mean bias
within 4√(p(1−p)/(4096 × 256)) and interval coverage of at least 90% for
MC and 95% for QMC. Report RMSE, zero rates, interval widths and paired
bootstrap differences as in Phase 4.

- Independent standard normal inputs with margins 0.5 − Xᵢ. Test series
  and parallel with three components, two required working out of four,
  and F₁ OR (F₂ AND F₃) with three. Use exact independent event algebra.
- Standard Gaussian pair with correlation 0.5 and margins −Xᵢ. Test
  series and parallel against the Gaussian quadrant formula.
- Four-branch series with independent standard normals. Let U and V be
  the sum and difference divided by √2. Use both signs in 3 + 0.2V² ± U
  and √2(3 ± V). Integrate over V conditional on |V| < 3 and add the
  outside mass. Require composite Simpson integration on 2048 and 4096
  panels and a separate 32-node Gauss–Legendre rule to agree within
  1e−13. Use the finer Simpson value as the reference.
