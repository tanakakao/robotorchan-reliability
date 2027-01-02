# Architecture (Phase 1 decisions)

Dependency direction: distributions / core -> estimators -> surrogate and active learning -> design / workflows. Visualization consumes results only. Integrations depend on core, not the reverse.

```text
src/robotorchan_reliability/
  core/             # problem, limit state, evaluator, budget, results
  distributions/    # marginals, dependence, transforms
  estimators/       # MC/QMC, FORM/SORM, IS, subset, line sampling
  surrogate/        # posterior protocol, GP adapter
  active_learning/  # learning functions, stopping, candidate policies
  systems/          # system events
  temporal/         # first passage, time grids
  lifetime/         # censoring, survival, parametric fits
  degradation/      # stochastic processes
  functional/       # curve events and joint samples
  design/           # RBDO, risk, multiobjective
  integrations/     # robotorchan, optional external adapters
  workflows/        # orchestration, configuration, provenance
  visualization/    # optional plotting
```

Names are proposals, not claims about existing APIs. Add modules only when implemented. Core should accept callable g(X) and distribution/sampling protocols; do not force model subclasses. Proposed ReliabilityProblem separates random variables, deterministic design, limit-state evaluator and event definition. ReliabilityResult contains pf, uncertainty metadata, n_evaluations, convergence, diagnostics, seed/provenance. Estimators expose a consistent run interface, with method-specific typed options. Surrogate protocol exposes mean/variance and joint samples; capabilities for conditioning, gradients and observation noise are explicit. Use native BoTorch acquisitions/optimize_acqf where applicable; never silently discard constraints. A separate evaluator counts true model calls, surrogate calls and cost. Cache only when deterministic and keyed by all inputs. No implicit global RNG. Save versioned JSON metadata and safe tensor/array formats; do not deserialize untrusted pickle. API service remains external. Phase 1 must validate actual dependency versions and choose minimal package requirements, optional GP/plot extras, CI matrix and license.

## Adopted boundary

The tree above is a roadmap. The first implemented module was
`linear_normal.py`, exported at the package root. The deterministic evaluator
and closed-form reference share tensor validation. The [derivation and API](../README.md)
use Cholesky and log_ndtr directly. The specialized frozen result carries
scalar tensors and elapsed host seconds, with fixed method metadata as class
attributes. Zero true and surrogate evaluations means the formula does not
call the evaluator. Convergence is inapplicable. Invalid data or numerical
failure raises before returning. Timing excludes any explicit device synchronization.

* Core depends only on PyTorch for distributions, tensor algebra and autograd.
  Phase 2 owns dependence and transformations. Phase 3 introduces the general
  callable, result and budget types when needed. Keep deterministic design
  separate and use the inclusive event throughout.
* Estimators consume core. Phase 4 supplies inclusive counts, one-sided
  zero-failure bounds and independent QMC scrambles. Phase 6 needs explicit
  proposal diagnostics. The [audit](upstream-audit.md) records where upstream
  can be used unchanged and where its contracts diverge.
* GP integrations consume core through public interfaces only. The gp extra
  installs BoTorch with transitive GPyTorch. Install the audited robotorchan
  commit separately for integrations. The plot extra selects Matplotlib ≥3.8
  (PSF-based license), matching upstream's optional backend. No plotting API
  ships yet. Defer factories, persistence and services.
* BSD-3-Clause matches upstream's permissive distribution model. No external
  implementations are vendored. Hatchling builds src-layout wheels with a
  py.typed marker. The dev extra adds pytest, Ruff and build for checks only.
  CPU CI tests core on Python 3.11–3.13 and the wheel and integration on 3.12.

## Phase 2 input layer

`distributions/transforms.py` uses scalar PyTorch laws, with separate entry
points for fixed marginals and sequential conditional distributions.
`distributions/nataf.py` converts physical correlations into parameters for
the Gaussian copula. These modules have no sampler, estimator, GP dependency
or global RNG. They receive coordinates from callers. Phase 3 evaluators
can compose `to_physical` with a limit state. See [contracts](transforms.md).

Rechecked robotorchan main `047f260cd6910b70917e6398c322eb52e1f768ae`.
Its dependency bounds and CI matrix are unchanged. The public
`robotorchan.uq.sample_inputs` generates samples and clamps normal
quantile inputs. We need both directions, explicit tail failures and
Jacobian information. The optional test compares the new transform with
two calls to that sampler using the same 64 scrambled Sobol points (seed 72).

## Phase 3 evaluation layer

[Core](core.md) has three responsibilities. ReliabilityProblem binds physical
margins, deterministic design and an optional coordinate transform. Evaluator
dispatches true or surrogate callbacks against a fixed EvaluationBudget and
exposes EvaluationStats snapshots. ReliabilityResult carries the estimator's
probability, diagnostics and status. The public failure_mask fixes the inclusive
event across methods. Future estimators supply their own sampling, uncertainty
and convergence rules. Phase 3 adds no sampling or model dependencies.

## Phase 4 sampling estimators

[MonteCarlo and SobolQMC](sampling.md) expose the same run(problem, budget=...)
interface. Each owns its sampling stream and creates a fresh Evaluator. Both
request standard coordinates and reuse the physical mapping, failure_mask,
budget checks and ReliabilityResult. Model batches bound point storage.
The QMC implementation also retains one estimate and seed per scramble.
The default sampling contract requires a scalar true margin.
[Phase 11](#phase-11-system-events) adds explicit system reductions.

## Phase 5 design-point methods

[FORM and SORM](design-point.md) reuse the scalar evaluator in standard
coordinates. One search implementation handles full HLRF steps, merit-based
backtracking and multiple initial points. SORM consumes the selected point's
autograd graph directly. Both use the common status, timing and budget
contract. No GP, extra runtime library or numerical differentiation fallback
is required. Future importance proposals can inspect the standard-space
design point after a successful run, subject to independent validation.

## Phase 6 rare event estimators

[ImportanceSampling and LineSampling](rare-events.md) share Phase 4's
option checks, local normal stream and scalar problem contract. Both
operate in independent standard coordinates through the same Evaluator.
Only the scalar event is needed. Proposal centers and line directions are
fixed input tensors, so no optimizer, autograd graph or adaptive history
is required. FORM searches can be run and budgeted separately.

## Phase 7 subset simulation

[SubsetSimulation](subset.md) uses the same standard-coordinate stream and
scalar Evaluator as other sampling estimators. Each independent replication
owns its adaptive thresholds and Gaussian-reversible chains. All replications
share a hard budget. The standard error and Hoeffding calculation for
independent bounded estimates are shared with SobolQMC. Their interpretations
differ because adaptive subset products can be biased. No chain state crosses
a replicate boundary. There is no dependency on a GP or a design point.

## Phase 8 latent Gaussian predictions

[BoTorchSurrogate](gp.md) uses one public posterior interface for BoTorch
and robotorchan. Optional imports occur only when using the adapter.
GaussianPrediction validates moments, computes marginal event probabilities
and scores held-out margins using PyTorch. GPFailureProbability owns the
input stream, optional validation and integration. It uses the Phase 3
Evaluator to charge each predicted input once, retaining the variance and
joint samples from the same call as the scalar mean. The caller owns model
construction, training budgets and fitting. There is no duplicate optimizer,
GP implementation, model registry or runtime patch.

## Phase 9 adaptive Kriging

[AKMCS](active-learning.md) consumes physical points, a user-supplied GP
fitting callback and the Phase 8 integration design. The acquisition criteria
consume GaussianPrediction directly. Only SUR needs the full latent covariance,
requested explicitly from BoTorchSurrogate. The learner uses Evaluator for
the initial design, pool predictions and added points. It prechecks the
combined budget, delegates independent integration and held-out validation
to GPFailureProbability and merges actual counts. No second GP fitter or
optimizer is needed. The model returned by the callback owns its training
and observation noise assumptions. The default remains fixed-budget selection.

## Phase 10 Bayesian stopping

GPFailureProbability summarizes each joint path using the existing
inclusive event. It can report a finite-grid epistemic interval for a
single model independently of any learning workflow. BayesianStopping
defines thresholds and a separate monitor using that same estimator.
AKMCS owns the per-run history, budget preflight, training and termination.
Only the initial fit and completed batches trigger monitoring. Neither
the final IID design nor validation outcomes influence acquisition or
stopping. See the [derivation and benchmark](bayesian-stopping.md).

## Phase 11 system events

[SystemEvent](systems.md) maps a Boolean component axis to a single
failure indicator. It accepts `failure_mask` output, so the sign and
equality conventions stay in core. MonteCarlo and SobolQMC use the same
Evaluator and random streams for scalar and system problems. They count
component failures within each batch and reduce the simultaneous outcomes
before computing system statistics. There is no separate system sampler
or product-of-marginals approximation. Methods requiring a scalar margin,
such as FORM, retain their scalar contract.
