"""Analytic Pearson-to-latent correlation calibration for Gaussian copulas."""

import math
from collections.abc import Sequence

import torch
from torch import Tensor
from torch.distributions import Distribution, LogNormal, Normal, Uniform

from .transforms import _cholesky, _law


def _cv(law: LogNormal) -> Tensor:
    value = torch.expm1(law.scale.square()).sqrt()
    if not torch.isfinite(value) or value <= 0:
        raise ValueError("LogNormal coefficient of variation outside numerical range.")
    return value


def _latent(left: Distribution, right: Distribution, r: Tensor) -> Tensor:
    # Each expression inverts E[(X_i - mu_i)(X_j - mu_j)] / (sd_i sd_j).
    if isinstance(right, Normal):
        left, right = right, left
    if isinstance(left, Normal):
        if isinstance(right, Normal):
            return r
        if isinstance(right, LogNormal):
            return r * (_cv(right) / right.scale)
        return r * math.sqrt(math.pi / 3)
    if isinstance(right, LogNormal):
        left, right = right, left
    if isinstance(left, LogNormal):
        if isinstance(right, LogNormal):
            return torch.log1p(r * _cv(left) * _cv(right)) / (left.scale * right.scale)
        return 2 * torch.erfinv(r * _cv(left) / math.sqrt(3)) / left.scale
    return 2 * torch.sin(math.pi * r / 6)


def nataf_correlation(marginals: Sequence[Distribution], physical_correlation: Tensor) -> Tensor:
    """Convert a physical Pearson matrix [d, d] to a latent Gaussian correlation.

    Exact for all pairings of torch Normal, LogNormal and Uniform scalar laws.
    Reject infeasible pairs and jointly invalid matrices without projection.
    """
    d = len(marginals)
    _cholesky(physical_correlation, d, "Physical")
    for law in marginals:
        if type(law) not in (Normal, LogNormal, Uniform):
            raise TypeError("Nataf calibration supports only Normal, LogNormal and Uniform.")
        _law(law, physical_correlation)
    latent = torch.eye(d, dtype=physical_correlation.dtype, device=physical_correlation.device)
    for i, left in enumerate(marginals):
        for j in range(i):
            r = (physical_correlation[i, j] + physical_correlation[j, i]) / 2
            rho = _latent(left, marginals[j], r)
            if not torch.isfinite(rho) or rho.abs() >= 1:
                raise ValueError(f"Infeasible physical correlation for pair ({i}, {j}).")
            latent[i, j] = latent[j, i] = rho
    _cholesky(latent, d, "Calibrated latent")
    return latent
