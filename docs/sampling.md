# Fixed-size failure probability estimation

For a vector margin use an explicit [SystemEvent](systems.md) with
either sampler. The same uncertainty and budget rules then apply to
the single system failure indicator for each shared input.

## Run a scalar problem

Both estimators consume a [ReliabilityProblem](core.md) with a deterministic
scalar physical margin, an explicit transform from independent standard
normal coordinates and optional fixed design. Use an identity transform
for a standard normal physical law. For continuous marginals or dependent
inputs, supply a [Phase 2 transform](transforms.md). A model must evaluate
rows independently so changing batch size preserves the event.

```python
import torch
from torch.distributions import Normal
from robotorchan_reliability import (
    EvaluationBudget,
    GaussianCopula,
    MonteCarlo,
    ReliabilityProblem,
    SobolQMC,
)

d = torch.tensor([3.0], dtype=torch.float64)
law = Normal(d.new_tensor(1.0), d.new_tensor(2.0))
problem = ReliabilityProblem(
    dimension=1,
    limit_state=lambda x, design: design[0] - x[..., 0],
    design=d,
    transform=GaussianCopula([law]).to_physical,
)
budget = EvaluationBudget(max_true=4096)
for method in (
    MonteCarlo(n_samples=4096, seed=19),
    SobolQMC(points_per_scramble=256, n_scrambles=16, seed=19),
):
    result = method.run(problem, budget=budget)
    if result.status != "success":
        raise RuntimeError(result.diagnostics["error"])
    info = result.diagnostics
    print(result.estimator, result.pf.item(), info["interval_method"])
    print(info["confidence_interval"].tolist(), info.get("warning"))
    assert result.n_true == 4096 and result.n_surrogate == 0
```

The analytic answer here is Φ(−1). The budget applies independently to each
run. A fixed design exceeding the point or cost cap returns budget_exhausted
before sampling. Invalid options and unsupported problem definitions raise.
Runtime sampling, transform or model errors return failed with the exception
type and message in diagnostics. Neither unsuccessful status returns pf.
Already dispatched batches remain charged. Success means completion of the
fixed design, with converged=None. It gives no target accuracy guarantee.

## IID Monte Carlo

Let Iᵢ = 1[g(Xᵢ) ≤ 0] and k = Σ Iᵢ for n ≥ 2 independent samples.
The estimate p̂ = k/n includes ties. For 0 < k < n the reported standard
error is the sample standard deviation of I divided by √n, equal to
√(p̂(1−p̂)/(n−1)). Set α = 1 − confidence_level (default level 0.95).
With z = Φ⁻¹(1−α/2), the two-sided Wilson score endpoints are

```text
(k + z²/2 ± z √(k(1−p̂) + z²/4)) / (n + z²).
```

Coverage is approximate and discrete. At k = 0, solving (1−p)ⁿ = α gives
the exact one-sided upper bound 1−α^(1/n), evaluated with log1p and expm1.
At k = n use the symmetric lower bound α^(1/n). These are labelled
exact_upper and exact_lower. They replace the interior Wilson interval at
the endpoints. No standard error is reported there. A zero count at n = 4096
has 95% upper bound 0.0007311125564754343. The corresponding infinite plug-in
β is an endpoint of the estimate, never proof of safety.

## Scrambled Sobol QMC

R = n_scrambles ≥ 2 independent randomizations each use m = points_per_scramble
points, a power of two between 2 and 2³⁰. The dimension limit is 21201.
Each scramble starts a new PyTorch SobolEngine. Drawing successive chunks
from the same engine preserves its full m-point net. Only the R replicate
means Yᵣ = kᵣ/m are used as independent observations.

```text
p̂ = Σ Yᵣ / R
SE = √(Σ (Yᵣ − p̂)² / (R (R−1)))
radius = √(log(2/α) / (2R))
```

The interval intersects [p̂ − radius, p̂ + radius] with the probability
domain [0,1]. This is Hoeffding's two-sided bound for independent [0,1]
replicate means under unbiased randomization. It excludes discretization
and model error. It can be very wide for small R and does not shrink with
m at fixed R. The replicate SE is a separate estimate of randomization
error. If all replicate means coincide, SE is empirically zero and a warning
flags unresolved uncertainty. Never apply an IID binomial interval to Rm
dependent points. Increasing the number of independent scrambles helps
assess stability.

## Reproduction and diagnostics

- Supply a 32-bit unsigned seed. IID sampling uses a local CPU torch.Generator.
  QMC uses a local Python Random instance to select distinct 32-bit engine
  seeds. No global seed is changed. The actual seeds and Yᵣ are in
  `scramble_seeds` and `replicate_pf`. For bitwise comparisons use the same
  Python, PyTorch and default dtype. Sobol points have finite bit resolution.
- Uniform draws and the inverse normal CDF use CPU float64. A draw of 0 or 1
  fails explicitly. No endpoint replacement is applied. Model coordinates
  use the requested dtype (default float64, optional float32). The probability
  and interval tensors use float64. The hard indicator and count are discrete,
  so these estimates do not expose a pathwise probability gradient.
- `result.diagnostics` records requested_points, batch_size, input_dtype and
  confidence_level. On success it includes n_failures, interval_method,
  confidence_interval and, when available, standard_error. Check warning
  before interpreting uncertainty. The common result also records stats,
  elapsed host seconds, assumptions and seed. No GP or surrogate is used.

## Validation

Run `python -m pytest -q tests/test_sampling.py` for deterministic checks.
Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/sampling.py`
from the checkout with the editable install to regenerate
[raw trials](../benchmarks/sampling.csv) and [summary](../benchmarks/sampling.json).
The script replaces those two files and exits unsuccessfully if a gate fails.
See the [predeclared design](benchmark-plan.md#phase-4-fixed-design-specified-before-running-the-comparison).
No training, tuning or optimization is involved.

Each row below summarizes 256 seeds with 4096 evaluations per run. The
quadratic reference follows from the χ² distribution with two degrees of
freedom. Coverage is the fraction of intervals containing the analytic value.

| Case | Method | Mean Pf | Bias | RMSE | 95% coverage | Mean width |
|---|---|---:|---:|---:|---:|---:|
| β = 2, Pf ≈ 0.02275013 | MC | 0.02284145 | +9.13e−5 | 0.002312 | 95.31% | 0.00918 |
| β = 2 | QMC | 0.02273369 | −1.64e−5 | 0.000323 | 100% | 0.50290 |
| Quadratic, Pf ≈ 0.04978707 | MC | 0.04983616 | +4.91e−5 | 0.003254 | 94.53% | 0.01334 |
| Quadratic | QMC | 0.04994965 | +1.63e−4 | 0.001581 | 100% | 0.53011 |
| β = 5, Pf ≈ 2.87e−7 | MC | 9.54e−7 | +6.67e−7 | 1.52e−5 | 99.61% | 0.00073 |
| β = 5 | QMC | 9.54e−7 | +6.67e−7 | 1.52e−5 | 100% | 0.48016 |

QMC had smaller RMSE on these two non-rare examples. Its 100% coverage
reflects particularly wide bounds with only eight scrambles. For β = 5,
both methods saw zero failures in 255 of 256 runs, so neither resolved the
tail at this cost. The summary includes quartiles and paired differences in
mean absolute error with descriptive 95% percentile bootstrap intervals
(2000 resamples of seed pairs, seed 19). No general ranking follows.
