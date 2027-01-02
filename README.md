# robotorchan-reliability

Research tools for reliability analysis. The core supplies an analytic reference
for a Gaussian half-space, continuous input transforms, budgeted limit-state
evaluation, FORM/SORM, Monte Carlo, randomized Sobol, importance sampling,
line sampling, subset simulation and system events. Classical methods work without a GP or model fitting.
Do not use this prototype for safety certification.

## Install and check

Use Python 3.11–3.13 in a fresh virtual environment. For the tested CPU setup run

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -e ".[dev]"
python -m pytest -q tests --ignore=tests/test_upstream.py
ruff check .
ruff format --check .
python -m build
```

## A Gaussian load exceeding a fixed resistance

```python
import torch
from robotorchan_reliability import linear_limit_state, linear_normal

a = torch.tensor([1.0], dtype=torch.float64)
b = a.new_tensor(3.0)
result = linear_normal(a, b, torch.zeros_like(a), torch.eye(1, dtype=a.dtype))
print(result.beta.item(), result.pf.item())  # 3.0, about 0.001349898
X = a.new_tensor([[2], [3], [4]])
print(linear_limit_state(X, a, b) <= 0)  # False, True, True
```

For a nonzero vector a and X jointly normal with mean μ and positive definite
covariance Σ, the margin g = b − aᵀX is normal with mean b − aᵀμ and variance
aᵀΣa. Standardizing at zero gives **β = (b − aᵀμ) / ‖Lᵀa‖** for Σ = LLᵀ and
**Pf = P(g ≤ 0) = Φ(−β)**. This signed generalized index can be negative.
The calculation takes no model evaluations and has no sampling error.
It is an exact reference for this family only. No iterative FORM solver is involved.

Supply finite tensors on one device, all float64 (recommended) or all float32.
Use shapes `[d]` for a and μ, `[]` for b, and `[d,d]` for exactly symmetric Σ.
The evaluator maps `[...,d]` to `[...]`. Probability and log probability
retain autograd. The Boolean event is discontinuous. At extreme β, pf may round
to 0 or 1. Use log_pf for small probabilities and beta directly for the index.
Numerically invalid inputs or intermediates raise. No jitter or clipping is applied.

## Correlated non-Gaussian inputs

Supply the physical Pearson matrix to `nataf_correlation`. Its result is the
latent Gaussian correlation used by `GaussianCopula`.

```python
import torch
from torch.distributions import LogNormal, Uniform
from robotorchan_reliability import GaussianCopula, nataf_correlation

target = torch.tensor([[1, 0.3], [0.3, 1]], dtype=torch.float64)
t = target.new_tensor
laws = [Uniform(t(-2), t(1)), LogNormal(t(0.2), t(0.6))]
latent = nataf_correlation(laws, target)
print(latent[0, 1].item())  # 0.33797110488730736
transform = GaussianCopula(laws, latent_correlation=latent)
u = t([[0, 0], [1, -0.5]])
x = transform.to_physical(u)
torch.testing.assert_close(transform.to_standard(x), u)
print(transform.log_abs_det_jacobian(u))
```

Omit `latent_correlation` for independence. For ordered conditional laws,
use [Rosenblatt and the transform guide](docs/transforms.md).

## Evaluate a limit state

```python
import torch
from robotorchan_reliability import EvaluationBudget, Evaluator, ReliabilityProblem, failure_mask

problem = ReliabilityProblem(dimension=1, limit_state=lambda x: 1 - x[..., 0])
ev = Evaluator(problem, budget=EvaluationBudget(max_true=3))
g = ev.evaluate(torch.tensor([[0], [1], [2]], dtype=torch.double))
assert failure_mask(g).tolist() == [False, True, True]
assert ev.stats.n_true == 3 and ev.stats.true_calls == 1
```

See the [core guide](docs/core.md) for deterministic designs, component
outputs, separate surrogate costs and a complete probability result.

## Estimate failure probability

```python
from robotorchan_reliability import MonteCarlo, ReliabilityProblem, SobolQMC

problem = ReliabilityProblem(1, lambda x: 2 - x[..., 0], transform=lambda u: u)
for method in (
    MonteCarlo(n_samples=4096, seed=4000),
    SobolQMC(points_per_scramble=512, n_scrambles=8, seed=4000),
):
    result = method.run(problem)
    assert result.status == "success"
    print(result.estimator, result.pf.item(), result.diagnostics["confidence_interval"])
```

Read the [sampling guide](docs/sampling.md) for uncertainty, zero-event
bounds and replicated benchmarks. A zero estimate does not establish safety.

See [architecture](docs/architecture.md), [public API audit](docs/upstream-audit.md),
[external comparisons](docs/research-survey.md) and [status](docs/implementation-status.md).

## Local reliability approximations

```python
from robotorchan_reliability import FORM, SORM, ReliabilityProblem

problem = ReliabilityProblem(2, lambda x: 3 - x[0] + 0.2 * x[1].square(), transform=lambda u: u)
for solver in (FORM(), SORM()):
    result = solver.run(problem)
    if result.converged:
        print(result.estimator, result.diagnostics["form_beta"].item(), result.pf.item())
    else:
        print(result.status, result.diagnostics["error"])
```

[FORM and experimental SORM](docs/design-point.md) require a smooth scalar
boundary. The guide covers multiple starts, signed indices, curvature
conventions, budgets, convergence diagnostics and comparisons with quadrature.

## Rare events with two failure regions

```python
import torch
from robotorchan_reliability import ImportanceSampling, LineSampling, ReliabilityProblem

problem = ReliabilityProblem(2, lambda x: 5 - x[..., 0].abs(), transform=lambda u: u)
centers = torch.tensor([[-5.0, 0.0], [5.0, 0.0]], dtype=torch.double)
for method in (
    ImportanceSampling(centers=centers, n_samples=4096, seed=6000),
    LineSampling(direction=centers[1], n_lines=32, seed=6000),
):
    result = method.run(problem)
    if result.status != "success":
        raise RuntimeError(result.diagnostics["error"])
    print(result.estimator, result.pf.item(), result.diagnostics["standard_error"])
```

The reference probability is 2Φ(−5) ≈ 5.73303 × 10⁻⁷. Inspect the
[rare event guide](docs/rare-events.md) before interpreting standard errors.
A proposal may miss a failure mode. A line grid may miss two transitions
within one cell. Both estimators currently require CPU float64.

## Subset simulation without known design points

```python
from robotorchan_reliability import EvaluationBudget, ReliabilityProblem, SubsetSimulation

problem = ReliabilityProblem(2, lambda x: 5 - x[..., 0], transform=lambda u: u)
method = SubsetSimulation(n_samples=2000, min_chains=200, n_replicates=8, seed=7000)
result = method.run(problem, budget=EvaluationBudget(max_true=289600))
if not result.converged:
    raise RuntimeError(result.diagnostics["error"])
print(result.pf.item(), result.diagnostics["standard_error"], result.n_true)
print(result.diagnostics["replicate_pf"])
```

Each replicate uses its own adaptive thresholds and conditional Markov chains.
The [subset simulation guide](docs/subset.md) explains mixing diagnostics,
evaluation costs and why the sampling error excludes finite-population bias.

## Optional Gaussian process surrogate

Install `python -m pip install -e ".[dev,gp]"` and use a scalar BoTorch GP.
The same adapter accepts the audited robotorchan SingleTaskGP.

```python
import torch
from botorch.models import SingleTaskGP
from torch.distributions import Uniform
from robotorchan_reliability import (
    BoTorchSurrogate,
    EvaluationBudget,
    Evaluator,
    GaussianCopula,
    GPFailureProbability,
    ReliabilityProblem,
)

x = torch.linspace(0, 1, 12, dtype=torch.double)[:, None]
law = Uniform(x[0, 0], x[-1, 0])
problem = ReliabilityProblem(
    1, lambda x: 0.73 - x[..., 0], transform=GaussianCopula([law]).to_physical
)
training = Evaluator(problem, budget=EvaluationBudget(max_true=12))
y = training.evaluate(x)[:, None]
gp = SingleTaskGP(x, y, train_Yvar=torch.full_like(y, 1e-6)).eval()
method = GPFailureProbability(n_samples=256, seed=8, n_paths=512, path_seed=9)
with torch.no_grad():
    result = method.run(
        problem,
        surrogate=BoTorchSurrogate(gp),
        budget=EvaluationBudget(max_true=0, max_surrogate=256),
    )
if result.pf is None:
    raise RuntimeError(result.diagnostics["error"])
print(result.pf.item(), result.diagnostics["integration_standard_error"].item())
print(training.stats.n_true, result.n_true, result.n_surrogate)  # 12, 0, 256
```

The example uses default hyperparameters. It estimates the latent GP's
integrated failure probability. The exact physical probability here is 0.27.
See the [GP guide](docs/gp.md) for fitting, joint draws and validation.

## Learn the failure boundary

With the GP extra installed, supply a physical candidate pool and a fitting
callback. This example uses U to choose four new points in two batches.
The initial design counts against the true budget. The final estimate uses
a separate input sample.

```python
import torch
from botorch.models import SingleTaskGP
from robotorchan_reliability import (
    AKMCS,
    BoTorchSurrogate,
    EvaluationBudget,
    GPFailureProbability,
    ReliabilityProblem,
)

problem = ReliabilityProblem(1, lambda x: 0.73 - x[..., 0], transform=torch.special.ndtr)
initial = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
pool = torch.rand(128, 1, generator=torch.Generator().manual_seed(91), dtype=torch.double)


def fit(x, y):
    return BoTorchSurrogate(SingleTaskGP(x, y).eval())


learner = AKMCS(
    integration=GPFailureProbability(n_samples=1024, seed=92),
    n_additions=4,
    batch_size=2,
    min_distance=0.005,
    criterion="u",
)
result = learner.run(
    problem,
    initial_points=initial,
    candidates=pool,
    fit=fit,
    budget=EvaluationBudget(max_true=12, max_surrogate=1280),
)
if result.pf is None:
    raise RuntimeError(result.diagnostics["error"])
print(result.pf.item(), result.diagnostics["selected_indices"].tolist())
assert result.n_true == 12 and result.n_surrogate == 1280
```

The GP uses default hyperparameters here. The [active learning guide](docs/active-learning.md)
covers refitting, expected feasibility, stepwise uncertainty reduction and
the equal-budget comparison.

## Bayesian failure probability and stopping

Set `n_paths` and a distinct `path_seed` in `GPFailureProbability` for
an empirical credible interval from joint latent functions. Read
`epistemic_interval` for the finite-grid posterior and
`integration_standard_error` for IID input sampling error. Both exclude
model bias. Use held-out margins to check the fit.

For optional early stopping, pass a `BayesianStopping` rule to `AKMCS`.
The [worked example and benchmark](docs/bayesian-stopping.md) explain the
separate monitoring and reporting seeds, absolute tolerances, budget
reservation and treatment of unresolved tails.

## System reliability

For a vector of component margins, set `n_components` and specify how
the system fails. This example has three components sharing one normal
load X. At least two must work. The system fails when X ≥ 1, so the
exact probability is Φ(−1) ≈ 0.158655.

```python
import torch
from robotorchan_reliability import MonteCarlo, ReliabilityProblem, SystemEvent

problem = ReliabilityProblem(
    dimension=1,
    limit_state=lambda x, d: d - x,
    design=torch.tensor([0.5, 1.0, 1.5], dtype=torch.double),
    transform=lambda u: u,
    n_components=3,
)
rule = SystemEvent("k_out_of_n", k=2)
result = MonteCarlo(n_samples=16384, seed=11).run(problem, system=rule)
if result.pf is None:
    raise RuntimeError(result.diagnostics["error"])
print(result.pf.item(), result.diagnostics["confidence_interval"].tolist())
assert result.n_true == 16384
assert result.diagnostics["component_failure_counts"][1] == result.diagnostics["n_failures"]
```

See the [systems guide](docs/systems.md) for series, parallel and custom
logic, shared inputs, scrambled Sobol integration and the four-branch example.
