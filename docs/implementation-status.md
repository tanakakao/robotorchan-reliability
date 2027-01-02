# Implementation status

Phases 1–10 merged. Phase 11 is implemented on the PR branch.

| Phase | Status | Evidence |
|---|---|---|
| 1 | Merged | [PR #1](https://github.com/tanakakao/robotorchan-reliability/pull/1), [audit](upstream-audit.md), [comparisons](research-survey.md) |
| 2 | Merged | [PR #2](https://github.com/tanakakao/robotorchan-reliability/pull/2), [transforms](transforms.md) |
| 3 | Merged | [PR #3](https://github.com/tanakakao/robotorchan-reliability/pull/3), [core guide](core.md) |
| 4 | Merged | [PR #4](https://github.com/tanakakao/robotorchan-reliability/pull/4), [sampling guide](sampling.md) |
| 5 | Merged | [PR #5](https://github.com/tanakakao/robotorchan-reliability/pull/5), [design points](design-point.md) |
| 6 | Merged | [PR #6](https://github.com/tanakakao/robotorchan-reliability/pull/6), [rare events](rare-events.md) |
| 7 | Merged | [PR #7](https://github.com/tanakakao/robotorchan-reliability/pull/7), [subset simulation](subset.md) |
| 8 | Merged | [PR #8](https://github.com/tanakakao/robotorchan-reliability/pull/8), [GP guide](gp.md) |
| 9 | Merged | [PR #9](https://github.com/tanakakao/robotorchan-reliability/pull/9), [active learning guide](active-learning.md) |
| 10 | Merged | [PR #10](https://github.com/tanakakao/robotorchan-reliability/pull/10), [Bayesian stopping guide](bayesian-stopping.md) |
| 11 | Implemented, in review | [PR #11](https://github.com/tanakakao/robotorchan-reliability/pull/11), [systems guide](systems.md) |
| 12 | Not started | — |
| 13 | Not started | — |
| 14 | Not started | — |
| 15 | Not started | — |
| 16 | Not started | — |
| 17 | Not started | — |
| 18 | Not started | — |
| 19 | Not started | — |
| 20 | Not started | — |

## Update template
- Phase / date / upstream SHA / branch / commit / PR:
- Implemented public APIs and files:
- Tests and exact commands actually executed:
- Numerical evidence and benchmark artifact paths:
- CI status (verified or unknown):
- Known limitations, deferred items and blockers:
- Completion criteria met / not met:
- Next phase dependencies:

## Phase 1 — 2027-01-01 UTC

- Branch `phase-1-foundation`, initial implementation
  [c1f7719](https://github.com/tanakakao/robotorchan-reliability/commit/c1f77196d17019c111681247a8e2ae10682d9571),
  base `577838ae42d2130eef633f500ac2261440f0b8a5`,
  upstream main `047f260cd6910b70917e6398c322eb52e1f768ae`.
- Public `linear_limit_state`, `linear_normal` and `LinearNormalResult`
  in src/robotorchan_reliability. See README for derivation, installation,
  shapes and limits. Added pyproject.toml, BSD-3-Clause LICENSE, typed
  package, two test modules, two external comparison scripts and CPU CI.
- Local CPython 3.12.14, Linux CPU, torch 2.8.0+cpu, pytest 9.2.0 and
  Ruff 0.17.8. Used `uv pip install -e '.[dev,gp]'` with a local installation
  of the audited upstream checkout. `ruff check .`, `ruff format --check .`,
  `python -m pip check`, `uv build` and `python -m build` passed.
  `pytest -q` passed all 29 tests including 4 optional integration tests.
  In a fresh GP-free environment, installed the wheel built from the sdist
  and ran `python -m pytest -q tests/test_linear_normal.py` (25 passed).
  Torch warned about missing NumPy there. The core does not require NumPy.
- CPU CI on [c1f7719](https://github.com/tanakakao/robotorchan-reliability/actions/runs/53218673644)
  passed on Python 3.11, 3.12 and 3.13. See PR checks for subsequent revisions.
- Float64 β = 3 gives Pf = 0.001349898031630094. The correlated example
  (a = [2,−1], b = 7, mean = [1,−2], variances 4 and 9, covariance 1.5)
  gives 0.24564856210794653. Compared β = −2, 0, 1–5, 10 with erfc,
  checked β = 40 in log space and verified gradients by finite differences.
  See [comparison commands and results](research-survey.md) for three FORM
  solvers and two survival packages.
- Phase 1 acceptance gates met for the analytic prototype, SHA audit,
  installation, tests and PR. UQLab licensing and version remain open due
  to blocked access. No GPU, notebook, general FORM or stochastic performance
  benchmarks in this phase. Phase 2 can use the correlated reference to
  validate transformations. Preserve the inclusive event and document
  latent versus physical correlation.

## Phase 2 — 2027-01-02 UTC

- Branch `phase-2-transforms`, implementation
  [72e34af](https://github.com/tanakakao/robotorchan-reliability/commit/72e34afdedd7e578ab88a1e44e2d728f64fc0c4d),
  main `6615ba8a0920285a4979a94b2fbb66590c1069af`, upstream main
  `047f260cd6910b70917e6398c322eb52e1f768ae`. No dependency changes.
- Added `GaussianCopula`, `nataf_correlation` and `Rosenblatt` in
  src/robotorchan_reliability/distributions and exported them at package root.
  Updated README, architecture, [theory and examples](transforms.md),
  upstream audit, tests/test_transforms.py, tests/test_upstream.py and CPU CI.
- Local Python 3.12.14, torch 2.8.0+cpu. `python -m pytest -q tests/test_transforms.py`
  passed 33 tests. `python -m pytest -q` passed 63 including 5 integrations.
  `python -m build` built sdist and wheel. Installed that wheel in the GP-free
  environment and ran `python -m pytest -q tests --ignore=tests/test_upstream.py`
  (58 passed, torch warning about absent NumPy). README and transform guide
  code ran. `python -m pip check`, `ruff check .` and `ruff format --check .`
  passed after formatting the new example. See [PR checks](https://github.com/tanakakao/robotorchan-reliability/pull/2/checks)
  for hosted results, pending at the time of this entry.
- Physical r = 0.3 for Uniform and LogNormal (log standard deviation 0.6)
  requires latent ρ = 0.33797110488730736. Initial 16-node Gauss–Hermite
  validation failed six cases due to uniform second-moment error or CDF
  rounding to one. The finite-domain rule in the guide retained endpoint
  rejection and the 2e−6 moment tolerance. Across 12 checks the largest
  absolute error was 4.97e−8 or less for cross moments and below 7e−7 for
  second moments. Autograd and finite differences agreed. Inverse Jacobian
  products and log determinants matched within 1e−12. Upstream seeded
  Gaussian samples and inverse coordinates agreed within 1e−13.
- Phase 2 gates met for tested continuous laws. Pearson calibration is
  limited to Normal, LogNormal and Uniform. Rosenblatt requires caller-supplied
  conditional laws. No GPU or notebook tests. Phase 3 can compose the physical
  transform with the inclusive limit state and account for actual evaluations.

## Phase 3 — 2027-01-02 UTC

- Branch `phase-3-core`, implementation
  [0aabbe3](https://github.com/tanakakao/robotorchan-reliability/commit/0aabbe3cdb0ee4c1a494eb11eb88a05bc4b30495),
  base `12be54bd5b4d9fa1344b1cb7063396c69bd0a833`. Updated CI's upstream
  integration to `9b2ffef3100dd5e1a2cfd838872787358e16fbea` after running
  the existing 63 tests on that revision. No new package dependencies.
- Added ReliabilityProblem, failure_mask, Evaluator, EvaluationBudget,
  EvaluationStats, BudgetExceeded and ReliabilityResult in the core package
  and root exports. Updated tests/test_core.py, tests/test_upstream.py,
  README, architecture, core guide and upstream audit.
- Local Python 3.12.14, torch 2.8.0+cpu. `pytest -q tests/test_core.py tests/test_upstream.py --tb=short`
  passed 54 tests (48 core and 6 integration). `python -m pytest -q` passed
  112. `ruff check .`, `ruff format --check .`, `python -m pip check` and
  `python -m build` passed. The built wheel passed 106 tests via
  `python -m pytest -q tests --ignore=tests/test_upstream.py` without GP
  dependencies, with the existing torch warning about missing NumPy.
  Executed all Python examples in README, docs/core.md and docs/transforms.md.
  Hosted status at writing is pending on [PR checks](https://github.com/tanakakao/robotorchan-reliability/pull/3/checks).
- The exact two-state example gives Pf = 0.2, β = 0.8416212335729143
  (absolute tolerance 1e−14), two points, one call and cost 3. The
  correlated linear margin has gradient (−3.25, √8.4375) at the standard
  origin and design derivative 1. Its standardized margin agrees with
  Phase 1 within 1e−14. The optional GP test charges 5.5 for one true
  and two surrogate points and retains input gradients.
- Phase 3 gates met for signs, shapes, exceptions, gradients and counts.
  Accounting is sequential with fixed per-point prices. A dispatched
  batch is charged even on model error. No GPU or notebook checks.
  Phase 4 can use the snapshots with estimator-specific interval metadata,
  including one-sided bounds for zero observed failures. Component event
  aggregation remains in Phase 11.

## Phase 4 — 2027-01-02 UTC

- Branch `phase-4-sampling`, base `04a64dd808af818ba8828b2a45202a4b2eed0473`,
  [implementation and prespecified benchmark](https://github.com/tanakakao/robotorchan-reliability/commit/6ae7c5fa69df814549fb22231506c4f707ecb2d7),
  [results](https://github.com/tanakakao/robotorchan-reliability/commit/ccf5834).
  Upstream main `9b2ffef3100dd5e1a2cfd838872787358e16fbea` is unchanged.
- Exported MonteCarlo and SobolQMC from estimators and the package root.
  Updated README, architecture, audit, sampling guide and benchmark plan.
  No dependency changes. CPU scalar problems with explicit transforms only.
- Python 3.12.14, torch 2.8.0+cpu. `python -m pytest -q tests/test_sampling.py tests/test_upstream.py --tb=short`
  passed 43 tests. `python -m pytest -q` passed 149.
  `ruff check .`, `ruff format --check .`, `python -m pip check` and
  `python -m build` passed. Installed the wheel built from sdist without
  GP dependencies and ran `python -m pytest -q tests --ignore=tests/test_upstream.py`
  (142 passed, existing torch warning about absent NumPy). Executed the
  README, sampling, core and transform examples. See [PR checks](https://github.com/tanakakao/robotorchan-reliability/pull/4/checks)
  for hosted CI. No GPU or notebook tests.
- `python benchmarks/sampling.py` passed all six gates across 1536 runs.
  Verified [CSV](../benchmarks/sampling.csv) counts, means and coverage
  against the [JSON](../benchmarks/sampling.json). MC coverage was 95.31%
  for β = 2 and 94.53% for the quadratic reference. QMC coverage was 100%
  with wide Hoeffding intervals. At β = 5 both methods missed failures in
  255 of 256 runs. Zero failures in 4096 IID trials gives a one-sided 95%
  upper bound of 0.00073111256. This bound does not apply to QMC.
- Phase 4 gates met for binomial references, zero counts and independent
  scramble errors. Phase 5 can reuse the scalar evaluator and compare FORM
  against the exact linear reference. Keep design-point distances separate
  from generalized indices of estimated probabilities.

## Phase 5 — 2027-01-02 UTC

- Branch `phase-5-form-sorm`, base `d450295c1af0043146c20a043fb4d133486524c7`,
  [implementation](https://github.com/tanakakao/robotorchan-reliability/commit/cd2a22ac61ffed76bdfd97b98484109ddf872b7d),
  [benchmark report](../benchmarks/design_point.json). Upstream main
  `9b2ffef3100dd5e1a2cfd838872787358e16fbea` unchanged. No new dependencies.
- Added FORM and experimental SORM in estimators/design_point.py and
  package exports. Updated README, architecture, audit, benchmark plan,
  [theory and usage](design-point.md), tests/test_design_point.py and
  tests/test_upstream.py. Shared evaluation budget includes rejected trials.
- Python 3.12.14, torch 2.8.0+cpu. `python -m pytest -q tests/test_design_point.py`
  passed 53 tests. `python -m pytest -q` passed 203. After installing the
  built wheel without GP dependencies, `python -m pytest -q tests --ignore=tests/test_upstream.py`
  passed 195 (existing PyTorch warning about missing NumPy).
  `ruff check .`, `ruff format --check .`, `python -m pip check`,
  `python -m build` and Python examples in README and docs passed.
  See [PR checks](https://github.com/tanakakao/robotorchan-reliability/pull/5/checks)
  for hosted CI. No GPU or notebook tests.
- Linear β errors met 1e−12 absolute tolerance. A near-origin sign
  ambiguity in the initial implementation was fixed and tested at ±1e−9.
  On tanh(2 − u) raw HLRF reached a numerically zero gradient. Stabilized
  HLRF found β = 2 in 18 evaluations. Ambiguous equal-distance modes and
  invalid correction factors produce no probability.
- `python benchmarks/design_point.py` passed the deterministic gates.
  `python examples/compare_sorm.py` with isolated OpenTURNS 1.28 agreed
  within 2e−18 in Pf. Against conditional quadrature at k = 0.4 the
  relative errors were +53.61% (FORM) and +3.57% (Breitung).
- Phase 5 gates met for linear references, finite differences, curvature
  and explicit non-convergence. SORM remains experimental. The local
  search cannot certify a global minimum or find every failure component.
  Phase 6 may use successful standard-space points for proposals while
  checking support, multi-region sensitivity and independent estimation.

## Phase 6 — 2027-01-02 UTC

- Branch `phase-6-rare-events`, main `9f28aa5a18196a4f8db995f26f16ed5697a88487`,
  [implementation and fixed protocol](https://github.com/tanakakao/robotorchan-reliability/commit/ea7a62b0127e3232b500e0edff27ce76f51cb003),
  [report](https://github.com/tanakakao/robotorchan-reliability/commit/31a2e6c).
  Upstream main `9b2ffef3100dd5e1a2cfd838872787358e16fbea` unchanged.
- Added ImportanceSampling and LineSampling to estimators/rare_events.py
  and public exports. Shared sampling helpers with Phase 4. Updated tests,
  README, architecture, upstream audit, benchmark plan and [guide](rare-events.md).
  No dependency changes. No GPU or notebook tests.
- Python 3.12.14, torch 2.8.0+cpu. `python -m pytest -q tests/test_rare_events.py tests/test_upstream.py`
  passed 53 tests. `python -m pytest -q --tb=short` passed 248.
  `python -m build` built sdist and wheel. Installing the wheel without GP
  dependencies and running `python -m pytest -q tests --ignore=tests/test_upstream.py`
  passed 239 (existing torch warning about missing NumPy). README and docs
  examples ran. `python -m pip check`, `ruff check .` and `ruff format --check .`
  passed after formatting the new examples. See [PR checks](https://github.com/tanakakao/robotorchan-reliability/pull/6/checks)
  for hosted CI.
- `python benchmarks/rare_events.py` passed all prespecified gates.
  Verified [CSV](../benchmarks/rare_events.csv) counts, means and coverage
  against the [JSON](../benchmarks/rare_events.json). Each of 2560 runs
  used 4096 true evaluations. At β = 6 all MC and QMC trials saw zero
  failures. IS relative bias was −0.351%. For two tails a single shifted
  center missed a mode at seed 6000. The symmetric mixture achieved
  −0.0505% relative bias across seeds. The line method integrated both
  tails to relative error below 1e−6.
- Phase 6 gates met for log weights, ESS, variance, multiple design
  points, crossing integration and references. Fixed CPU float64 proposals
  only. Multiple transitions within a line cell can be missed. The known
  centers exclude search cost. Phase 7 should validate conditional chains,
  thresholds and dependence-aware errors against independent repetitions.

## Phase 7 — 2027-01-02 UTC

- Branch `phase-7-subset-simulation`, main `c6a6c901450b33021a6db60e1644ae75903451e6`,
  [implementation and protocol](https://github.com/tanakakao/robotorchan-reliability/commit/59bdc1c15118374823be5f450fa5de7f121bbb88),
  [results and guide](https://github.com/tanakakao/robotorchan-reliability/commit/dea1547).
  Upstream main `9b2ffef3100dd5e1a2cfd838872787358e16fbea` unchanged.
- Added SubsetSimulation in estimators/subset.py and public exports.
  Shared the independent-replicate uncertainty calculation with SobolQMC.
  Updated README, architecture, audit, benchmark plan, [guide](subset.md),
  tests/test_subset.py and tests/test_upstream.py. No new dependencies.
- Python 3.12.14 and torch 2.8.0+cpu. Fixed an initial scalar comparison
  in the replay test and distinguished a stalled threshold from complete
  proposal rejection with separate fixtures.
  `python -m pytest -q tests/test_subset.py tests/test_sampling.py tests/test_upstream.py --tb=short`
  passed 74 tests. `python -m pytest -q --tb=short` passed 277.
  `python -m build` built sdist and wheel. The GP-free wheel passed 267 via
  `python -m pytest -q tests --ignore=tests/test_upstream.py` (existing torch
  warning about missing NumPy). `python -m pip check`, `ruff check .`,
  `ruff format --check .` and the README and docs Python examples passed.
  See [PR checks](https://github.com/tanakakao/robotorchan-reliability/pull/7/checks)
  for hosted CI. No GPU or notebook runs.
- `python benchmarks/subset.py` passed the five reference gates with 160
  estimates from 1280 products and 15,124,624 true evaluations. Verified
  [CSV](../benchmarks/subset.csv) counts and moments against the
  [summary](../benchmarks/subset.json). RMS standard errors were 0.968–1.167
  times empirical SD. All cases showed positive mean bias. At β = 6,
  `python benchmarks/subset_sensitivity.py` gave +1.46% with 8000 points
  per level versus +8.04% with 2000, at about four times the cost.
  `python examples/compare_subset.py` with isolated OpenTURNS 1.28 gave
  mean 3.11132e−7 at β = 5 versus the analytic 2.86652e−7.
- Phase 7 gates met for conditional MCMC, thresholds, independent
  replications and dependence-aware error estimates. CPU float64 only.
  Replicate uncertainty excludes adaptive bias and cannot detect every
  missed region. Phase 8 should separate surrogate uncertainty from
  integration error and preserve joint GP draws and true evaluation counts.

## Phase 8 — 2027-01-02 UTC

- Branch `phase-8-gp-reliability`, main `8b29f13f65c83cb897324283be4d4033743b5ab9`,
  [implementation and benchmark plan](https://github.com/tanakakao/robotorchan-reliability/commit/a9aab86035af557f3a0d09d639ea46c7fa09aedf),
  [tail arithmetic](https://github.com/tanakakao/robotorchan-reliability/commit/e2b10b8b0470a98d01600eb28849dbe1301c9d00),
  [report](https://github.com/tanakakao/robotorchan-reliability/commit/60d236c).
  Updated integration and CI to upstream main `e0e9e33f916c583689b0339ec31466754d5769a4`.
  No new runtime dependencies. The initial 277 tests passed against this revision.
- Added BoTorchSurrogate and GaussianPrediction in surrogate/gaussian.py,
  GPFailureProbability in estimators/gp.py, public exports, optional CI stage,
  tests, README, architecture, audit, [theory and examples](gp.md).
  Separate model fitting from prediction and true validation from integration.
- Python 3.12.14, torch 2.8.0+cpu, BoTorch 0.18.1, GPyTorch 1.16.
  `python -m pytest -q tests/test_gaussian_prediction.py tests/test_gp.py tests/test_upstream.py`
  passed 46 tests. `python -m pytest -q --tb=short` passed 313.
  `python -m build` built sdist and wheel. With the GP-free wheel,
  `python -m pytest -q tests --ignore=tests/test_upstream.py` passed 287
  with one GP module skipped and the existing missing NumPy warning.
  Verified the optional import error, README and docs examples,
  `python -m pip check`, `ruff check .` and `ruff format --check .`.
  See [PR checks](https://github.com/tanakakao/robotorchan-reliability/pull/8/checks).
  No GPU or notebook tests.
- `python benchmarks/gp.py` passed all gates across 80 fits. Verified
  counts and means in the [CSV](../benchmarks/gp.csv) against the
  [JSON](../benchmarks/gp.json). Case-average differences of joint draws
  and marginal integration were below 2.05e−5. A nearly deterministic
  fitted GP initially failed the covariance symmetry check. The guide
  documents the revised float64 tolerance and the tests cover this case.
  A narrow-region SE initially squared tiny probabilities to zero. Scaling
  first recovered 4.95e−229 at seed 8007. Five of 20 narrow-region runs
  still produced numerical zero estimates with finite log probabilities.
- Phase 8 gates met for source accounting, joint dependence, marginal
  probability and held-out calibration. CPU float64 scalar Gaussian
  posteriors only. Input integration error excludes surrogate bias.
  Retain the narrow failure region and the fixed-design baseline for
  Phase 9 acquisition and budget comparisons.

## Phase 9 — 2027-01-02 UTC

- Branch `phase-9-active-learning`, main `25c40b34c9fd53cec9163123c15a482c667a87bd`,
  [implementation and benchmark plan](https://github.com/tanakakao/robotorchan-reliability/commit/8cb206d49d78eb2c5fa43b08e6dfd5bff07325dc),
  [log ranking](https://github.com/tanakakao/robotorchan-reliability/commit/e9d9340d150ab15d95876d5be279c25e48d393d8),
  [report and tail tests](https://github.com/tanakakao/robotorchan-reliability/commit/a532e99).
  Rechecked [upstream main](upstream-audit.md) at
  `e0e9e33f916c583689b0339ec31466754d5769a4`. No dependency changes.
- Added AKMCS, u_function, expected_feasibility and
  stepwise_uncertainty_reduction in active_learning/, root exports,
  optional latent covariance in surrogate/gaussian.py, shared input
  validation in estimators/gp.py, tests, optional BoTorch CI coverage,
  README, architecture, audit and [guide](active-learning.md).
- Python 3.12.14, torch 2.8.0+cpu, BoTorch 0.18.1, GPyTorch 1.16.
  `python -m pytest -q tests/test_ak_mcs.py tests/test_learning_functions.py tests/test_upstream.py --tb=short`
  passed 55 tests. `python -m pytest -q --tb=short` passed 356.
  `python -m build` built sdist and wheel. With the GP-free wheel,
  `python -m pytest -q tests --ignore=tests/test_upstream.py` passed 302
  with two GP modules skipped and a missing NumPy warning from torch.
  Ran the README and docs Python examples, `python -m pip check`,
  `ruff check .` and `ruff format --check .`. No GPU or notebook tests.
  See [PR checks](https://github.com/tanakakao/robotorchan-reliability/pull/9/checks)
  for hosted CI status after this commit.
- `python benchmarks/active_learning.py` passed all gates for 480 trials
  with 257280 true and 2334720 surrogate points. Verified the [CSV](../benchmarks/active_learning.csv)
  against the [JSON](../benchmarks/active_learning.json). Initial EFF and
  SUR underflow affected selection in 39 runs. Repeated with log ranking,
  verifying finite selected log scores. Narrow-region MAE was 0.02002
  for random, 0.01760 for Sobol, 0.02088 for fixed midpoints, 0.01402
  for U, 0.01448 for EFF and 0.01517 for SUR. U and EFF each missed
  the region in 6/20 training designs, SUR in 7/20.
- Phase 9 gates met for equal training budgets, nonadaptive comparisons,
  duplicate exclusion, batch separation and evaluation accounting. CPU
  float64 scalar GPs only. Dense SUR is intended for moderate pools.
  Fixed-budget completion gives no convergence guarantee. Carry narrow
  failure regions and held-out calibration into Phase 10 to check false
  stopping and separate posterior uncertainty from integration error.

## Phase 10 — 2027-01-02 UTC

- Branch `phase-10-bayesian-stopping`, main `3ea5424a1aead531b846176947fa67f2bcff2586`,
  [implementation and protocol](https://github.com/tanakakao/robotorchan-reliability/commit/49394076fe83be300016d2f8787ae9895a3d76bb),
  [report and additional checks](https://github.com/tanakakao/robotorchan-reliability/commit/0635d220420daae36171df318edf656692ddf8fe).
  [Upstream main](upstream-audit.md) remains `e0e9e33f916c583689b0339ec31466754d5769a4`.
  No dependency changes.
- Extended GPFailureProbability in estimators/gp.py with discrete
  credible intervals and path simulation diagnostics. Added a signed
  held-out discrepancy in surrogate/gaussian.py and BayesianStopping
  in active_learning/stopping.py. Updated AKMCS, exports, README,
  architecture, audit, guides, tests and benchmarks. See the
  [derivation and example](bayesian-stopping.md).
- Python 3.12.14, torch 2.8.0+cpu, BoTorch 0.18.1, GPyTorch 1.16.
  `python -m pytest -q tests/test_gp.py tests/test_gaussian_prediction.py tests/test_stopping.py tests/test_ak_mcs.py tests/test_upstream.py --tb=short`
  passed 95 tests. `python -m pytest -q --tb=short` passed 377.
  `python -m build` built sdist and wheel. With the GP-free wheel,
  `python -m pytest -q tests --ignore=tests/test_upstream.py` passed 313
  with two GP modules skipped and a missing NumPy warning from torch.
  Ran the README and docs Python examples, `python -m pip check`,
  `ruff check .` and `ruff format --check .`. See [PR checks](https://github.com/tanakakao/robotorchan-reliability/pull/10/checks)
  for hosted CI status after this commit. No GPU or notebook tests.
- `python benchmarks/stopping.py` passed all protocol gates. Verified
  [CSV](../benchmarks/stopping.csv) counts and means against the
  [JSON](../benchmarks/stopping.json) for 160 trials. Learners charged
  85508 true and 299776 surrogate points. Independent post-run checks
  used 81920 true and 655360 surrogate points. Verified the shared
  benchmark helpers against all six Phase 9 policies on noisy seed 8000.
- Of 80 monitored trials, 48 declared convergence, 45 before the cap,
  and 32 returned not_converged. The monitor saved 252 training sites
  versus fixed-budget U. All four false stops occurred on the narrow
  problem (4/8 declarations). On that case the nominal 90% credible
  interval covered the true fraction on the reporting grid in only
  2/20 runs. Model misspecification remains a material risk.
- Phase 10 gates met for uncertainty separation and false-stop evaluation.
  Intervals condition on a finite grid and fixed GP hyperparameters.
  Monitoring is optional and gives no guarantee of physical accuracy.
  Phase 11 should retain common inputs across system components and
  check the dependence of component events against known solutions.

## Phase 11 — 2027-01-02 UTC

- Branch `phase-11-system-reliability`, main `aa4c3a36ce5e250bdb541a84a8130edbded19d96`,
  [implementation and protocol](https://github.com/tanakakao/robotorchan-reliability/commit/e258bb5cd5bf3cfabb655d9c85fa2c5011a151a4),
  [report](https://github.com/tanakakao/robotorchan-reliability/commit/3f516d29fa0f9dafbbee31712775a8e005c9562b).
  [Upstream main](upstream-audit.md) remains `e0e9e33f916c583689b0339ec31466754d5769a4`.
  No dependency or CI matrix changes.
- Added SystemEvent in systems/events.py and public exports. Updated
  MonteCarlo and SobolQMC in estimators/sampling.py for shared component
  evaluations, inclusive failure logic and component counts. Added
  system and upstream tests, README, [guide](systems.md), architecture,
  core, sampling, audit and [benchmark plan](benchmark-plan.md#phase-11-fixed-design).
- Python 3.12.14, torch 2.8.0+cpu, BoTorch 0.18.1, GPyTorch 1.16.
  `python -m pytest -q tests/test_systems.py tests/test_sampling.py tests/test_core.py tests/test_upstream.py --tb=short`
  passed 138 tests. `python -m pytest -q --tb=short` passed 418.
  `python -m build` built sdist and wheel. With the GP-free wheel,
  `python -m pytest -q tests --ignore=tests/test_upstream.py` passed 353
  with two GP modules skipped and a missing NumPy warning from torch.
  Ran README and docs Python examples, `python -m pip check`,
  `ruff check .` and `ruff format --check .`. See [PR checks](https://github.com/tanakakao/robotorchan-reliability/pull/11/checks)
  for hosted CI status after this commit. No GPU or notebook tests.
- `python benchmarks/systems.py` passed all 14 case and estimator gates
  across 3584 trials and 14680064 true inputs. Checked the [CSV](../benchmarks/systems.csv)
  against the [JSON](../benchmarks/systems.json), including arithmetic,
  cost, coverage and paired component counts. Replayed all 1536 Phase 4
  trials with the shared sampling benchmark helpers. All fields except
  elapsed time matched the earlier records and all summaries matched.
- The correlated two-component Sobol means were 0.666728 for series
  and 0.333381 for parallel against 2/3 and 1/3. The four-branch
  reference was 0.00445733149 by Simpson and Gauss–Legendre integration.
  MC and Sobol means were 0.00434589 and 0.00456810.
- Phase 11 gates met for all four logic types, dependence preservation,
  budgets and reference comparisons. Custom logic must be pointwise and
  compatible with torch.vmap. The system sampling API covers deterministic
  component models. Scalar GP and design-point methods remain scalar.
  Phase 12 should preserve complete trajectories and check time-grid
  refinement when assessing first passage.
