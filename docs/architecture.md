# Architecture (proposed)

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
