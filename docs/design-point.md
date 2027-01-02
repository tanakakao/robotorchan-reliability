# FORM and experimental Breitung SORM

## Usage

Use a [scalar physical problem](core.md) with an explicit differentiable
[map](transforms.md) from independent standard normals. Each call to the
limit state receives one physical vector [d] and returns a scalar. Pass a
separate design vector when required. No GP or random seeds are needed.

```python
import torch
from robotorchan_reliability import FORM, SORM, EvaluationBudget, ReliabilityProblem

problem = ReliabilityProblem(
    dimension=2,
    limit_state=lambda x: 3 - x[0] + 0.2 * x[1].square(),
    transform=lambda u: u,
)
for method in (FORM(method="hlrf"), FORM(), SORM()):
    result = method.run(problem, budget=EvaluationBudget(max_true=50))
    if not result.converged:
        raise RuntimeError(result.diagnostics["error"])
    info = result.diagnostics
    print(result.estimator, info["design_point"].tolist(), result.pf.item())
    torch.testing.assert_close(info["design_point"], torch.tensor([3.0, 0.0], dtype=torch.double))
```

CPU float64 is the reference. Choose `FORM(dtype=torch.float32)` only with
compatible input parameters and tolerances. Use `SORM(form=FORM(...))` to
control its search. The default search is stabilized HLRF. Starts are
optional finite CPU tensors shaped [number of starts, d] of the solver dtype.
Use a new budget for each run. Each run counts its own origin evaluation,
explicit starts, accepted steps and rejected line-search trials. Accepted
values are reused. Autograd derivatives and curvature extraction reuse the
evaluation graph and add no limit-state calls.

## Search and stopping rules

Write G(u) = g(T(u)) and take G ≤ 0 as failure. The local constrained
problem minimizes ‖u‖²/2 subject to G(u) = 0. At each iterate let
s = ‖∇G‖ and n = ∇G/s. For a regular boundary, the closest point on the
tangent plane is v = (uᵀn − G/s)n. The standard Hasofer–Lind–Rackwitz–Fiessler
(HLRF) step sets u to v. A positive scaling of G leaves this step unchanged.

The stabilized variant (`method="ihlrf"`) searches along p = v − u.
Its merit function M(w) = ‖w‖²/2 + c|G(w)| uses
c = (1 + max(‖u‖, ‖v‖))/s, fixed during the search. Since ∇Gᵀp = −G,
the directional derivative is D = uᵀp − c|G|. This penalty gives descent
away from stationarity. Starting at t = 1, halve t until
M(u + tp) ≤ M(u) + 10⁻⁴ t D. A non-descent direction or exhausted search
reports non-convergence. Default limits are 80 updates per start and
20 halvings per update. Invalid evaluations stop the run.

Both tests must pass at the same evaluated point (default tolerance 10⁻⁷).

- Linearized boundary distance = |G|/s, in standard normal coordinates.
- Relative stationarity residual = ‖u − (uᵀn)n‖/(1 + ‖u‖).

A nonzero origin margin requires an update even within the distance
tolerance, to resolve the direction. The selected normal must point
consistently with the origin sign. At a regular boundary through the
origin FORM gives β = 0. A zero gradient cannot define a normal.

## Multiple starts and reliability indices

The default search starts at the origin. Providing starts replaces the
search start list. The origin is still evaluated once for its sign.
All requested searches share one budget and must converge. For example
the origin has zero gradient for the following problem.

```python
import torch
from robotorchan_reliability import FORM, ReliabilityProblem

problem = ReliabilityProblem(1, lambda x: 4 - x[0].square(), transform=lambda u: u)
starts = torch.tensor([[-1.0], [1.0]], dtype=torch.float64)
result = FORM().run(problem, starts=starts)
assert result.status == "not_converged" and result.pf is None
print(result.diagnostics["candidate_points"].tolist())
```

Select the candidate of smallest norm. For δ = tolerance × (1 + minimum
distance), points separated from the selected point by more than 10δ are
treated as distinct. If such a point is within δ of the minimum distance,
the single-point approximation is ambiguous and returns no estimate.
Distinct farther candidates produce a warning. In the example above
the two tails give 2Φ(−2), whereas a single local plane gives only Φ(−2).
No finite set of starts guarantees a global minimum or discovers all
disconnected failure regions. Stationarity alone cannot certify a minimum.

On success `design_point` is u* in standard coordinates, `distance` is
‖u*‖, and `form_beta` is sign(G(0))‖u*‖. A negative FORM index indicates
an unsafe origin. FORM uses log Φ(−β) via torch.special.log_ndtr. Inspect
`log_pf` and `form_beta` for extreme tails. The result property `beta`
uses the represented probability and can be infinite after underflow.
It also changes after a curvature correction. For a multi-start run,
iterations, backtracks, residual, stationarity and gradient describe the
selected candidate. The budget snapshot covers all starts.

## Breitung curvature correction

SORM assumes a twice differentiable boundary, a safe origin, a single
dominant regular design point and a sufficiently large positive β. The
solver checks the sign and local factors. Asymptotic accuracy and global
dominance require independent validation. This method is experimental.

Compute the full Hessian H of G at u*. A Householder reflection constructs
an orthonormal tangent basis Q perpendicular to n. The eigenvalues κᵢ of
QᵀHQ/s are principal curvatures with the sign convention that a positive
curvature in G = β − u₁ + κ u₂²/2 reduces local failure probability.
Breitung's approximation is evaluated in log space.

```text
log Pf ≈ log Φ(−β) − ½ Σᵢ log1p(β κᵢ)
```

In one dimension the product is empty. In every dimension the factors
1 + βκᵢ must be finite and exceed eight machine epsilons of the solver
dtype. Nonpositive or numerically singular factors and probabilities
above one fail explicitly. No probabilities are clipped. Diagnostics include
`hessian`, `principal_curvatures`, `breitung_factors` and `form_log_pf`.
The dense Hessian requires quadratic storage and the symmetric eigensolve
has cubic cost. The transform and callable must support the required
derivatives. Avoid kinks, discrete inputs and manually detached operations.
Autograd retains the executed path. Branch choices, early stopping and
candidate selection have no smooth sensitivity guarantee.

## Failures and verification

Invalid configuration raises. Runtime results distinguish not_converged
(search or ambiguity), budget_exhausted and failed (model, derivative or
correction error). Each returns pf=None with an error message and the
actual accounting. The returned probability on success has unquantified
local approximation error. There is no sampling confidence interval.

Run `python -m pytest -q tests/test_design_point.py` for linear β from
negative values through 40, rotated curvature and finite-difference
checks, nonlinear input maps, multiple regions, failed searches and budgets.
For G = tanh(2 − u), standard HLRF overshoots and reaches a numerically
zero gradient. Backtracking recovers β = 2 in 9 updates with 8 rejected
trials and 18 evaluations in the reference environment.

Run `python benchmarks/design_point.py` with the editable installation to
regenerate the [JSON report](../benchmarks/design_point.json). In a separate
environment install `openturns==1.28` and run `python examples/compare_sorm.py`
against that report. See the [predeclared checks](benchmark-plan.md#phase-5-deterministic-checks).

For G = 3 − u₁ + k u₂²/2, conditioning on u₂ = y gives a reference integral
of Φ(−3 − k y²/2) against the standard normal density. Truncation to
[−10,10] loses at most 2Φ(−10). Simpson estimates with 8192 and 16384
panels agree within 10⁻¹⁴. The refinement difference is a numerical
diagnostic, not a rigorous discretization error bound.

| k | Reference Pf | FORM Pf | SORM Pf | FORM relative error | SORM relative error |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.0013498980 | 0.0013498980 | 0.0013498980 | <1e−12 | <1e−12 |
| 0.4 | 0.0008787685 | 0.0013498980 | 0.0009101011 | +53.61% | +3.57% |
| −0.1 | 0.0016349423 | 0.0013498980 | 0.0016134367 | −17.43% | −1.32% |

Both HLRF variants found (3, 0) in two evaluations on these examples.
OpenTURNS Breitung probabilities agreed within 2 × 10⁻¹⁸. The table
quantifies the remaining approximation error independently. The examples
do not establish a universal advantage over FORM.
