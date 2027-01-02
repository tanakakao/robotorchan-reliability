# Continuous input transformations

## Coordinates and numerical contract

Both transforms operate pointwise on finite float32 or float64 tensors
`[..., d]` and preserve all leading dimensions. Use one dtype and device for
points, distribution parameters and correlation matrices. Float64 CPU is the
reference. `to_physical(u)` maps independent standard normal coordinates to
physical values. `to_standard(x)` returns the inverse.
`log_abs_det_jacobian(u)` returns log |det(dx/du)| with shape `[...]`.

Use continuous scalar PyTorch distributions with finite valid parameters,
a strictly increasing CDF on their support and an inverse CDF. Density
evaluation is required for log determinants. The tested families are Normal,
LogNormal, Uniform and Exponential. Other laws depend on the underlying
PyTorch implementations. Missing operations can raise NotImplementedError.
Discrete laws, vector events and batched unconditional marginals are rejected.
Gradients require differentiable distribution methods and conditional parameters.

Normal uses an affine map directly and LogNormal exponentiates that map.
Their inverses use standardization and, for LogNormal, the natural logarithm.
For other families use Φ(z) = erfc(−z/√2)/2 and torch.special.ndtri for
the inverse normal CDF. Probabilities rounding to 0 or 1, support violations
and nonfinite outputs raise. There is no epsilon clipping. Precision can
deteriorate before an endpoint, especially with bounded marginals or large
location offsets. The maps do not guarantee invertibility after rounding.

## Gaussian copula

See the [executable example](../README.md#correlated-non-gaussian-inputs).
With latent correlation R = LLᵀ, compute z = Lu and xᵢ = Fᵢ⁻¹(Φ(zᵢ)).
In reverse, recover zᵢ = Φ⁻¹(Fᵢ(xᵢ)) and solve Lu = z by triangular solve.
Omitting R uses z = u. The determinant follows from differentiating the CDF
identity, with φ the standard normal density and fᵢ the marginal density.

```text
log |det(dx/du)| = Σᵢ log Lᵢᵢ + Σᵢ [log φ(zᵢ) − log fᵢ(xᵢ)]
```

For normal and lognormal coordinates the bracket simplifies to log σ
and log σ + log x respectively. These forms avoid tail cancellation.
Use `torch.autograd.functional.jacobian(transform.to_physical, u)` for the
full matrix at one point. FORM can differentiate a composed scalar directly.

## Exact Nataf calibration

`nataf_correlation(marginals, physical_correlation)` takes Pearson correlations
on the **physical** scale. For each pair it solves the following identities
for latent correlation ρ. Here r is the physical correlation, N denotes a normal,
U a uniform and Lᵢ a lognormal with log-scale standard deviation sᵢ and
coefficient of variation cᵢ = √expm1(sᵢ²).

| Pair | Physical correlation r |
|---|---|
| N, N | ρ |
| N, U | √(3/π) ρ |
| N, Lᵢ | ρ sᵢ / cᵢ |
| U, U | (6/π) asin(ρ/2) |
| Lᵢ, Lⱼ | expm1(ρ sᵢ sⱼ) / (cᵢ cⱼ) |
| U, Lᵢ | √3 erf(ρ sᵢ/2) / cᵢ |

Affine offsets and positive scaling cancel after standardization. For a
uniform marginal use Φ(Z) with variance 1/12. The normal-uniform covariance
follows from E[ZΦ(Z)] = 1/(2√π). Two uniforms reduce to the Gaussian
quadrant probability with correlation ρ/2 by subtracting independent standard
normals. Exponential tilting by exp(sᵢZᵢ) shifts the other normal's mean to
ρsᵢ, giving E[Φ(Zⱼ)] under the tilt as Φ(ρsᵢ/√2). The other lognormal
identities follow from the bivariate Gaussian moment generating function.

The conversion is deterministic and differentiable inside the feasible set.
No model calls, iterative fitting or sampling uncertainty are involved.
Both matrices must be exactly symmetric with unit diagonal and positive
definite. Infeasible pairs, out-of-range lognormal coefficients of variation
and jointly indefinite latent matrices raise. No nearest-matrix projection
is applied. For example three uniform marginals with every physical
off-diagonal −0.49 require latent correlations below −0.5, violating
positive definiteness. Other families need a separately validated calibration
method. They may still use a known latent correlation.

## Rosenblatt with conditional laws

```python
import torch
from torch.distributions import Normal
from robotorchan_reliability import Rosenblatt

transform = Rosenblatt(
    [
        lambda prefix: Normal(prefix.new_tensor(0.0), prefix.new_tensor(1.0)),
        lambda prefix: Normal(prefix[..., 0].square(), 1 + prefix[..., 0].abs()),
    ]
)
u = torch.tensor([[0.5, -1.0], [1.0, 0.25]], dtype=torch.float64)
x = transform.to_physical(u)
torch.testing.assert_close(x, u.new_tensor([[0.5, -1.25], [1.0, 1.5]]))
torch.testing.assert_close(transform.to_standard(x), u)
```

Callback i receives only the physical prefix x[..., :i], initially empty.
It must return a scalar law with batch shape empty or exactly the leading
point shape. Supply deterministic, row-local callbacks in the intended order.
Each conditional quantile depends on earlier physical values and uᵢ.
The Jacobian is lower triangular, so only conditional density ratios on
the diagonal enter its determinant. In the formula above set L = I,
z = u and use the conditional densities. A correlation matrix alone does
not determine these laws.

## Validation

Run `python -m pytest -q tests/test_transforms.py`. Tests compare both
directions against finite differences, check inverse Jacobian products
and determinants to 1e−12, and recover the Phase 1 correlated reference.
For the six Nataf pairings at r = −0.25 and 0.30, a separate 48 × 48
Gauss–Legendre rule integrates standardized moments against the independent
normal density on [−6.25, 6.25]². Finite integration limits leave a small
tail error. Absolute tolerances are 1e−7 for cross moments and 2e−6 for
second moments. The production transform uses no quadrature.
