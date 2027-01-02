# System reliability

## Define the failure event

A component model evaluates all margins together at a physical input X.
For component i the Boolean failure flag Fᵢ is true when gᵢ(X) ≤ 0.
Set `n_components=m` on [ReliabilityProblem](core.md). This requires
the limit state to return exactly `[..., m]` for inputs `[..., d]`.
The number of components can differ from the input dimension.

| SystemEvent rule | System failure | Equivalent scalar event |
|---|---|---|
| `"series"` | At least one component fails | minᵢ gᵢ ≤ 0 |
| `"parallel"` | Every component fails | maxᵢ gᵢ ≤ 0 |
| `"k_out_of_n", k=k` | Fewer than k components work | Σᵢ Fᵢ ≥ m − k + 1 |
| Callable | Returns True for system failure | User-defined Boolean logic |

The k-out-of-n convention counts **required working components**.
One required working component gives parallel logic. Requiring all m
gives series logic. See the [shared load example](../README.md#system-reliability)
for a case where every component sees the same scalar input.

Direct evaluation is useful for exact discrete laws and for joint draws
already available on a grid. The following system fails if the first
component fails or both backups fail. The rows are mutually exclusive
physical scenarios with known masses.

```python
import torch
from robotorchan_reliability import SystemEvent, failure_mask

g = torch.tensor([[1, 1, 1], [0, 1, 1], [1, 0, -1], [-1, 0, 0]], dtype=torch.double)
weights = g.new_tensor([0.5, 0.25, 0.125, 0.125])
mixed = SystemEvent(lambda f: f[0] | (f[1] & f[2]))
flags = failure_mask(g)
assert mixed(flags).tolist() == [False, True, True, True]
assert weights @ mixed(flags).double() == 0.5
assert weights @ SystemEvent("parallel")(flags).double() == 0.125
```

The rule accepts a nonempty Boolean tensor `[..., m]` and returns
`[...]` on the same device, including a scalar for one vector. Each
custom function receives **one** vector of m flags and returns one
scalar Boolean tensor. Use pure deterministic tensor operations such
as `&`, `|`, `^` and `~`. The implementation uses torch.vmap to keep
points separate. Avoid Python branching on tensor values, in-place
edits, random draws and side effects. Reuse the same index wherever
a component recurs. The indicators have no pathwise derivative.

## Estimate with shared random inputs

For two standard normals with correlation ρ and failure at Xᵢ ≥ 0,
the Gaussian quadrant probability gives

```text
P(F₁ ∩ F₂) = 1/4 + asin(ρ)/(2π)
P(F₁ ∪ F₂) = 1 − P(F₁ ∩ F₂).
```

For ρ = 0.5 these are 1/3 and 2/3. Multiplying marginal failure
probabilities would give 1/4 for the parallel system. Marginals alone
do not determine the joint event. Shared loads can induce dependence
even when the primitive inputs are independent.

```python
import torch
from torch.distributions import Normal
from robotorchan_reliability import (
    EvaluationBudget,
    GaussianCopula,
    ReliabilityProblem,
    SobolQMC,
    SystemEvent,
)

corr = torch.tensor([[1, 0.5], [0.5, 1]], dtype=torch.double)
normal = Normal(corr.new_tensor(0.0), corr.new_tensor(1.0))
copula = GaussianCopula([normal, normal], latent_correlation=corr)
problem = ReliabilityProblem(2, torch.neg, transform=copula.to_physical, n_components=2)
method = SobolQMC(n_scrambles=8, points_per_scramble=512, seed=11000)
counts = {}
for rule in ("series", "parallel"):
    result = method.run(problem, system=SystemEvent(rule), budget=EvaluationBudget(max_true=4096))
    if result.pf is None:
        raise RuntimeError(result.diagnostics["error"])
    d = result.diagnostics
    counts[rule] = d["n_failures"]
    print(rule, result.pf.item(), d["standard_error"], d["component_failure_counts"].tolist())
    assert result.n_true == 4096
assert counts["series"] + counts["parallel"] == d["component_failure_counts"].sum()
```

Each run uses the same seed and therefore the same inputs. The equality
checks inclusion–exclusion on every sampled pair through its total count.
Each run has its own cost. If component evaluations are expensive and
several structures must be compared, evaluate the margins once with
[Evaluator](core.md) and apply each event to the same failure flags.

### Sampling, budgets and diagnostics

For an explicit system, [MonteCarlo and SobolQMC](sampling.md) sample
the joint input law, apply the physical transform once per batch, and
call the complete component model once per batch. Reduce the component
axis before counting failures. This gives one Bernoulli outcome per
point. MC uses the same Wilson and one-sided endpoint intervals as for
scalar problems. QMC uses the independent scramble means. Zero observed
failures cannot establish safety.

One input consumes one true evaluation regardless of m. Set true_cost
to the cost of the complete component call per input. A rejected budget
spends nothing. Missing system rules, scalar inputs with a system rule
and invalid k are rejected before sampling. A malformed component model
charges the dispatched batch and increments failed_calls. An invalid
custom rule also gives status failed and pf=None. The successful model
call remains charged and failed_calls counts only model errors.

Diagnostics include system_rule, n_components, k_required_working for
k-out-of-n, component_failure_counts and system n_failures. Component
counts are descriptive totals over all points. Uncertainty statements
refer to the system probability. For a custom rule retain its definition
along with the seed. Other estimators still require a scalar margin.
For a surrogate, use genuinely joint draws across components and inputs.
The scalar GP adapter supplies no multi-output dependence model.

## References and reproducible comparison

Run `python -m pytest -q tests/test_systems.py tests/test_sampling.py`
and `python benchmarks/systems.py`. See the [protocol](benchmark-plan.md#phase-11-fixed-design),
[per-run CSV](../benchmarks/systems.csv) and [summary JSON](../benchmarks/systems.json).
The first four cases have independent standard normals with margins
0.5 − Xᵢ, so p = Φ(−0.5). The exact probabilities are 1 − (1−p)³,
p³, 4p³(1−p) + p⁴ and p + (1−p)p² respectively. The last expression
uses the mixed rule in the first example.

### Four-branch series

For independent standard normals X₁ and X₂ define U = (X₁+X₂)/√2
and V = (X₁−X₂)/√2. They are independent standard normals by
orthogonality. The four margins are

```text
g₁ = 3 + 0.2 V² − U       g₂ = 3 + 0.2 V² + U
g₃ = √2 (3 − V)           g₄ = √2 (3 + V).
```

Failure occurs when |V| ≥ 3 or |U| ≥ 3 + 0.2 V². Conditioning on V
avoids double counting and gives

```text
Pf = 2 Φ(−3) + 4 ∫₀³ φ(v) Φ(−3 − 0.2 v²) dv.
```

Composite Simpson integration with 2048 and 4096 panels and a 32-node
Gauss–Legendre rule gave 0.004457331490626495. Agreement within 1e−13
is a numerical cross-check, without a rigorous error bound.

### Results

Each entry uses 256 seeds and 4096 true evaluations per seed. Means
and root mean squared errors (RMSE) refer to probability units.

| Case | Reference | MC mean | Sobol mean | MC RMSE | Sobol RMSE |
|---|---:|---:|---:|---:|---:|
| Independent series | 0.669398 | 0.669786 | 0.669373 | 0.007667 | 0.000829 |
| Independent parallel | 0.029371 | 0.029257 | 0.029383 | 0.002718 | 0.000668 |
| Two working out of four | 0.090299 | 0.090573 | 0.090112 | 0.004434 | 0.002394 |
| Mixed logic | 0.374362 | 0.374869 | 0.374436 | 0.007474 | 0.000743 |
| Correlated series | 0.666667 | 0.667375 | 0.666728 | 0.007520 | 0.001090 |
| Correlated parallel | 0.333333 | 0.332754 | 0.333381 | 0.007461 | 0.000988 |
| Four branches | 0.004457 | 0.004346 | 0.004568 | 0.001011 | 0.000799 |

All 3584 runs completed within budget. Empirical coverage of the nominal
95% intervals ranged from 92.58% to 96.48% for MC and was 100% for
Sobol. The Hoeffding intervals for eight scrambles are conservative and
wide. The lower Sobol RMSE on these low-dimensional cases need not
extend to other systems or rare events.
