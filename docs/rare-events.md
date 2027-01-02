# Importance sampling and line sampling

Both estimators take a [scalar problem](core.md) with an explicit map T
from independent standard normal coordinates U to physical inputs. Failure
means g(T(U)) ≤ 0. Use deterministic row-local margins, CPU float64 and a
32-bit unsigned seed. The local generator and normal quantiles follow
[Monte Carlo](sampling.md). The estimates are discrete in event membership.
They provide no pathwise derivatives, GP uncertainty or safety guarantee.

## Choosing centers independently

Use known physical reasoning or independent pilot work to choose fixed
centers in standard coordinates. This example searches for two design points
separately. The single-point FORM approximation is ambiguous if the two
equidistant modes are combined in one search.

```python
import torch
from robotorchan_reliability import (
    FORM,
    EvaluationBudget,
    ImportanceSampling,
    LineSampling,
    ReliabilityProblem,
)

problem = ReliabilityProblem(1, lambda x: 25 - x[..., 0].square(), transform=lambda u: u)
pilots = [
    FORM().run(
        problem,
        starts=torch.tensor([[s]], dtype=torch.double),
        budget=EvaluationBudget(max_true=32),
    )
    for s in (-4.0, 4.0)
]
assert all(run.converged for run in pilots)
centers = torch.stack([run.diagnostics["design_point"].detach() for run in pilots])
pilot_cost = sum(run.stats.cost for run in pilots)
for method in (
    ImportanceSampling(centers=centers, n_samples=4096, seed=6000),
    LineSampling(direction=centers[0], n_lines=32, seed=6000),
):
    result = method.run(problem, budget=EvaluationBudget(max_true=4096))
    if result.pf is None:
        raise RuntimeError(result.diagnostics["error"])
    print(result.estimator, result.pf.item(), pilot_cost + result.stats.cost)
    print(result.diagnostics["confidence_interval"], result.diagnostics.get("warning"))
```

Each final run has a separate budget. Account for all pilot evaluations
when comparing workflows. If a pilot uses randomness, use fresh independent
samples for the final estimate. Choose centers and direction before drawing
those samples. Inputs requiring gradients must be explicitly detached.

## Ordinary importance sampling

Supply finite centers [K,d]. Draw J uniformly on the K centers and U from
N(mⱼ,I). Each component has full support. For target density φ and mixture
density q, the likelihood ratio uses **all** components at every point.

```text
log w(u) = log K − logsumexp_j(uᵀmⱼ − ‖mⱼ‖²/2)
Yᵢ = w(Uᵢ) 1[g(T(Uᵢ)) ≤ 0]
p̂ = Σ Yᵢ/n
variance = Σ (Yᵢ − p̂)² / (n(n−1))
ESS(v) = (Σ vᵢ)² / Σ vᵢ²
```

The estimator is unbiased for a fixed proposal in exact arithmetic. We sum
the positive contributions in log space and compute the sample error
relative to their mean including zeros. No self-normalization is applied.
Inspect `effective_sample_size` for w, `event_effective_sample_size` for Y
when positive, `log_mean_weight`, the log weight range, `n_failures` and
`coefficient_of_variation` (SE/p̂). SE is the square root of the estimated
variance of the mean. Storage includes O(n) scalars and batch × K logits.

The default 95% interval intersects the asymptotic normal interval with
[0,1]. Finite-sample coverage can be poor. Constant positive contributions
return an unresolved [0,1] interval. With zero hits there is no empirical SE.
For α = 1 − confidence_level the one-sided exact bound on proposal event
mass is b = 1 − α^(1/n). To transfer it to the target, fix target mass p.
For a shift m the smallest possible proposal mass is attained on the region
with the lowest qₘ/φ, a half-space perpendicular to m. Its mass under qₘ
is Φ(Φ⁻¹(p) − ‖m‖). Thus every component and their mixture have mass at
least Φ(Φ⁻¹(p) − R), where R is the largest center norm. Return the upper
bound Φ(Φ⁻¹(b) + R). For large shifts this can be almost one.

**Missed mode example.** In the README two-tail problem, replacing the two
centers by just (5,0) gives 2.87547e−7 with SE 1.06984e−8 at seed 6000.
Event ESS is about 614, yet the reference 5.73303e−7 lies far outside the
interval. The symmetric mixture gives 5.81329e−7 on this seed. Mathematical
support alone cannot ensure useful sample coverage. Consider including the
origin for a defensive mixture and repeat with independent seeds.

## Conditional line integration

Supply a finite nonzero direction [d], normalized internally to a. For
Z ~ N(0,I), the perpendicular projection V = Z − a(aᵀZ) is independent
of the scalar standard normal coordinate along a. Conditional on each V,
integrate the failure indicator on V + ta against the standard normal
density in t. Average these conditional probabilities over IID lines.

1. Evaluate a uniform grid of grid_steps + 1 points on [−radius,radius].
   Every cell must contain at most one change of the inclusive indicator.
   This is a caller assumption. An even number of crossings in one cell
   may leave no observable sign change. Check finer grids and wider domains.
2. Bisect every detected transition for a fixed number of steps, then use
   its bracket midpoint. Default radius 8, 16 cells and 36 bisections.
   Pair entries with exits and sum normal interval probabilities, reflecting
   positive intervals for stable tail differences. Extend endpoint states
   to infinity. A constant line can contribute zero or one.
3. The mean sum of final bracket masses bounds the sample mean error due
   to bisection (`root_bound`). At most 2Φ(−radius) is unresolved outside
   the grid (`tail_bound`). Both statements assume exact arithmetic and
   the cell condition. Neither covers missed interior transitions.
4. For L lines the reported variance is the sample variance of the
   conditional estimates divided by L. Add both numerical allowances to
   the Hoeffding radius √(log(2/α)/(2L)) for independent bounded exact
   conditional probabilities. Intersect with [0,1]. This interval can be
   wide. Identical line estimates yield zero empirical SE and a warning.

Inspect `n_crossings`, `max_crossings` per line and `lines_without_crossings`.
A successful run costs L(grid_steps + 1) + n_crossings × bisections
evaluations. `batch_size` limits points per model call. IS prechecks its
fixed cost. Line sampling checks each dispatch because crossings vary.
Budget exhaustion or evaluation and arithmetic failures return no Pf.
Ordinary IS can produce a raw estimate above one, particularly for small
samples. This returns failed with log_pf in diagnostics. Retain failures
in repeated studies to avoid selection bias. Success indicates completion
of the fixed design, with converged=None.

## Reproduction and results

Run `python -m pytest -q tests/test_rare_events.py tests/test_upstream.py`
with the audited integration installed. Run
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/rare_events.py`
from the editable checkout to replace the [CSV](../benchmarks/rare_events.csv)
and [JSON](../benchmarks/rare_events.json). See the [fixed design](benchmark-plan.md#phase-6-fixed-design).
Each row summarizes 128 seeds and 4096 true evaluations per seed and method.
All 2560 trials completed. The reference for the quadratic is the Phase 5
[conditional quadrature](design-point.md). Other references are analytic.

| Case | Reference Pf | MC / QMC zero counts | IS relative bias | Line relative bias | IS / line RMSE |
|---|---:|---:|---:|---:|---:|
| Tilted β = 4 | 3.16712e−5 | 113 / 112 | +0.320% | −0.535% | 1.04e−6 / 5.89e−6 |
| β = 5 | 2.86652e−7 | 127 / 128 | −0.293% | <1e−10% | 1.10e−8 / 2.75e−21 |
| β = 6 | 9.86588e−10 | 128 / 128 | −0.351% | <1e−10% | 4.15e−11 / 7.86e−24 |
| Two tails | 5.73303e−7 | 127 / 128 | −0.050% | +0.0000165% | 2.04e−8 / 9.45e−14 |
| Quadratic | 8.78768e−4 | 3 / 2 | −0.00294% | +0.0215% | 2.84e−5 / 5.32e−5 |

IS coverage ranged from 93.75% to 96.09%. All conservative line intervals
covered. With aligned planes every line has the same conditional mass.
For the tilted and quadratic problems, IS had smaller RMSE in this design.
The comparison uses known design points and excludes search costs. The JSON
includes descriptive paired bootstrap intervals for mean absolute error
differences (2000 seed resamples, seed 19). No general ranking follows.
