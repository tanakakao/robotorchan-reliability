"""Exact linear Gaussian reference, with failure defined by g(X) <= 0."""

from dataclasses import dataclass
from time import perf_counter
from typing import ClassVar

import torch
from torch import Tensor


@dataclass(frozen=True, eq=False)
class LinearNormalResult:
    """Scalar tensors for the analytic probability, its log and signed generalized beta.

    Invalid inputs and non-finite computations raise before returning a result.
    Use log_pf for rare events when pf rounds to zero.
    """

    pf: Tensor
    log_pf: Tensor
    beta: Tensor
    wall_time_seconds: float
    estimator: ClassVar[str] = "linear_normal_exact"
    assumptions: ClassVar[str] = "Nonconstant b - a^T X <= 0, X nonsingular Gaussian"
    uncertainty: ClassVar[str] = "Input variability only; no sampling or surrogate uncertainty"
    n_true: ClassVar[int] = 0
    n_surrogate: ClassVar[int] = 0
    converged: ClassVar[None] = None  # Non-iterative
    status: ClassVar[str] = "success"


def _validate(a: Tensor, b: Tensor, **others: Tensor) -> None:
    if a.ndim != 1 or not a.numel() or b.ndim != 0:
        raise ValueError("Expected nonempty coefficients a [d] and scalar b [].")
    if a.dtype not in (torch.float32, torch.float64):
        raise TypeError("Use float32 or float64 tensors.")
    for name, value in dict(a=a, b=b, **others).items():
        if value.dtype != a.dtype or value.device != a.device:
            raise ValueError(f"{name} must share dtype and device with a.")
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} must be finite.")


def linear_limit_state(X: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """Return b - X @ a with shape (...) for X (..., d), a (d,) and scalar b.

    Failure includes equality. All tensors must share dtype and device.
    """
    _validate(a, b, X=X)
    if X.ndim == 0 or X.shape[-1] != a.numel():
        raise ValueError("Expected X with shape (..., d).")
    g = b - X @ a
    if not torch.isfinite(g).all():
        raise FloatingPointError("Non-finite linear response.")
    return g


def linear_normal(a: Tensor, b: Tensor, mean: Tensor, covariance: Tensor) -> LinearNormalResult:
    """Compute P(b - a^T X <= 0) for a single Gaussian input law.

    Supply nonzero a [d], scalar b [], mean [d] and symmetric positive definite
    covariance [d, d] on one device with a common float32 or float64 dtype.
    """
    start = perf_counter()
    _validate(a, b, mean=mean, covariance=covariance)
    d = a.numel()
    if mean.shape != (d,) or covariance.shape != (d, d):
        raise ValueError("Expected mean [d] and covariance [d, d].")
    if not torch.equal(covariance, covariance.mT):
        raise ValueError("Covariance must be symmetric.")
    factor, info = torch.linalg.cholesky_ex(covariance)
    if info.item() != 0:
        raise ValueError("Covariance must be positive definite.")
    # ||L^T a|| avoids cancellation in the expanded quadratic form.
    sigma = torch.linalg.vector_norm(factor.mT @ a)
    if not torch.isfinite(sigma) or sigma <= 0:
        raise ValueError("Projected standard deviation must be finite and positive.")
    beta = (b - a @ mean) / sigma
    log_pf = torch.special.log_ndtr(-beta)
    if not torch.isfinite(beta) or not torch.isfinite(log_pf):
        raise FloatingPointError("Non-finite reliability index or log probability.")
    pf = log_pf.exp()
    return LinearNormalResult(pf, log_pf, beta, perf_counter() - start)
