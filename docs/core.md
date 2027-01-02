# Problems, events and evaluation budgets

## Reference with probability mass at the boundary

A load X equals 0 with probability 0.8 and 1 with probability 0.2. A resistance
d = 1 gives g(X, d) = d − X. The failure probability is the mass of the second
state because equality counts. This example enumerates the complete finite
law. The weights are known exactly and there is no sampling error.

```python
from time import perf_counter

import torch
from robotorchan_reliability import (
    EvaluationBudget,
    Evaluator,
    ReliabilityProblem,
    ReliabilityResult,
    failure_mask,
)

loads = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
weights = loads.new_tensor([0.8, 0.2])
problem = ReliabilityProblem(
    dimension=1,
    limit_state=lambda x, d: d[0] - x[..., 0],
    design=loads.new_tensor([1.0]),
)
ev = Evaluator(problem, budget=EvaluationBudget(max_true=2, true_cost=1.5, max_cost=3))
start = perf_counter()
g = ev.evaluate(loads)
pf = weights @ failure_mask(g).to(weights)
result = ReliabilityResult(
    estimator="finite_enumeration",
    pf=pf,
    uncertainty="physical load only, exact sum",
    assumptions="P(X=0)=0.8, P(X=1)=0.2, fixed resistance 1",
    stats=ev.stats,
    wall_time_seconds=perf_counter() - start,
    status="success",
    converged=None,
)
assert result.pf.item() == 0.2
assert abs(result.beta.item() - 0.8416212335729143) < 1e-14
assert result.n_true == 2 and result.stats.true_calls == 1
assert result.stats.cost == 3
```

## Shape and event conventions

- Supply a callable g(X) with X shaped `[..., d]`. For fixed design use
  g(X, design) with a separate nonempty `[p]` tensor. The same design is
  shared across the batch. All inputs, transformed points and margins are
  finite nonempty float32 or float64 tensors on the same device and dtype.
- A single point `[d]` returns a scalar. A batch returns exactly `[...]`.
  Set `n_components=m` to return `[..., m]`, including an explicit component
  axis when m=1. No squeezing or broadcasting of outputs is implicit.
- `failure_mask(g)` applies g ≤ 0 elementwise. Positive margins are safe.
  It preserves component indicators for [system events](systems.md). Never
  average across components to infer a system probability. The comparison
  is discrete. Use the original margins for derivatives.
- Physical coordinates are the default. For independent standard normals
  pass `transform=copula.to_physical` or `transform=rosenblatt.to_physical`
  and evaluate with `space="standard"`. Supply an explicit identity map for
  a standard normal physical law. The transform must preserve point shape.
  [Input transforms](transforms.md) cover continuous distributions. The finite
  example above passes physical points directly.

## Evaluation and failure accounting

One evaluator tracks one sequential run. The source defaults to the true
limit state. Supply `surrogate=` with the same signature and request
`source="surrogate"` explicitly. For example a scalar GP posterior mean at
a batch of inputs can be selected with `gp.posterior(x).mean.squeeze(-1)`.
A mean-based classification alone omits posterior uncertainty. No model
fitting, caching, sampling, gradient detachment or automatic fallback occurs.

1. Validate the request and compute proposed point counts. A batch of shape
   `[b, q, d]` uses b × q evaluations and one call, independent of the number
   of returned components. Repeated points consume budget again.
2. Check `max_true`, `max_surrogate` and `max_cost` before transforming
   or dispatching. Each limit defaults to unlimited. Each source defaults
   to unit cost. Total cost is n_true × true_cost + n_surrogate × surrogate_cost.
   Comparisons use exact fractions of the decimal strings of the configured
   prices and limit, so three charges of 0.1 fit a budget of 0.3.
3. An oversized batch raises `BudgetExceeded` without dispatch or partial
   consumption. Invalid points or a failed transform also consume nothing.
4. Charge the full batch just before invoking the model. Model exceptions
   and invalid outputs increment `failed_calls` and propagate to the caller.
   Work done inside a failing batch is opaque, so all its points count as
   attempted. Failed calls do not imply a physical failure event.
5. `ev.stats` is an immutable snapshot with the budget, attempted points,
   batch calls by source, failed calls and cost. Use a new evaluator per run.
   Do not share it across threads or re-enter it from callbacks. For optional
   experiment orchestration, record the run cost once in the upstream ledger.
   Its reservation/settlement semantics are separate from these hard limits.

## Estimator results

A `ReliabilityResult` records the estimator, assumptions, uncertainty
interpretation, optional seed and diagnostics, aggregate statistics, elapsed
host time, status and convergence. Include input provenance and method-specific
diagnostics as appropriate. The caller times the entire algorithm, including
sampling or fitting. Diagnostics are shallow-copied into a read-only mapping.
Treat tensor contents as immutable to preserve autograd history.

| Status | pf | converged |
|---|---|---|
| success | finite scalar in [0,1] | True or None for a non-iterative calculation |
| not_converged | None | False |
| budget_exhausted or failed | None | False or None |

An estimator can catch `BudgetExceeded` and return a budget_exhausted record
with its current snapshot. Keep interim values in diagnostics. No estimate
is substituted for failed work. Keep sampling intervals, model uncertainty
and validation errors separately labelled. A sample with zero observed
failures requires an upper bound before interpreting the risk.

The generalized index β = −Φ⁻¹(pf) uses the represented probability without
clipping. It gives +∞ at zero and −∞ at one. This is distinct from a design
point distance. The [linear Gaussian reference](../README.md) retains its
specialized result and computes β directly even if pf underflows to zero.

Run `python -m pytest -q tests/test_core.py` for the deterministic reference,
shape, sign, gradient, exception, budget and result checks.
