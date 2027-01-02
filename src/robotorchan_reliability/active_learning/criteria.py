"""Finite-pool criteria for the inclusive failure boundary at zero."""

import math

import torch
from torch import Tensor

from ..core.problem import _finite
from ..surrogate import GaussianPrediction


def _standardized(prediction: GaussianPrediction) -> tuple[Tensor, Tensor]:
    var = prediction.variance
    sigma = torch.where(var > 0, var, 1.0).sqrt()
    distance = prediction.mean.abs() / sigma
    _finite(distance, "Standardized distance")
    return distance, sigma


def u_function(prediction: GaussianPrediction) -> Tensor:
    """Minimize |mean|/SD. Deterministic sites have no sign uncertainty."""
    distance, _ = _standardized(prediction)
    return torch.where(prediction.variance > 0, distance, math.inf)


def expected_feasibility(prediction: GaussianPrediction, *, bandwidth: float = 2.0) -> Tensor:
    """Maximize E[(bandwidth * SD - |G|)+] in physical margin units."""
    if type(bandwidth) not in (int, float) or not math.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("bandwidth must be finite and positive.")
    a, sigma = _standardized(prediction)

    # Integrate the two linear pieces over [-bandwidth,0] and [0,bandwidth].
    def cdf(z: Tensor) -> Tensor:
        return torch.erfc(-z / math.sqrt(2)) / 2

    def pdf(z: Tensor) -> Tensor:
        return (-0.5 * z.square()).exp() / math.sqrt(2 * math.pi)

    left, right = -a - bandwidth, bandwidth - a
    center = cdf(-a)
    gain = (
        -left * (center - cdf(left))
        + right * (cdf(right) - center)
        + pdf(left)
        + pdf(right)
        - 2 * pdf(a)
    )
    _finite(gain, "Expected feasibility")
    if (gain < -32 * torch.finfo(gain.dtype).eps).any():
        raise FloatingPointError("Numerically negative expected feasibility.")
    value = torch.where(prediction.variance > 0, sigma * gain.clamp_min(0), 0.0)
    _finite(value, "Expected feasibility")
    return value


def _check_noise(noise: Tensor, reference: Tensor) -> None:
    _finite(noise, "observation_variance", reference)
    if noise.shape != (len(reference),) or (noise < 0).any():
        raise ValueError("Expected nonnegative observation_variance [n].")


def stepwise_uncertainty_reduction(
    prediction: GaussianPrediction,
    *,
    observation_variance: Tensor | None = None,
) -> Tensor:
    """Maximize expected reduction of pool-average Bernoulli variance.

    Each site is a possible next observation. Condition on its latent value
    plus independent Gaussian noise of the supplied variance (default zero).
    """
    cov = prediction.covariance
    if cov is None:
        raise ValueError("SUR requires joint latent covariance.")
    variance = prediction.variance
    observed = variance
    if observation_variance is not None:
        _check_noise(observation_variance, variance)
        observed = variance + observation_variance
        _finite(observed, "Observation variance")
    a, sigma = _standardized(prediction)
    obs_sd = torch.where(observed > 0, observed, 1.0).sqrt()
    # Correlation between two conditionally independent latent replicas
    # sharing one future observation equals the squared site correlation.
    correlation = (cov / sigma[:, None] / obs_sd).square()
    correlation = torch.where((variance[:, None] > 0) & (observed > 0), correlation, 0.0)
    # On the diagonal the exact ratio avoids an asin error of order sqrt(eps).
    diagonal = variance / torch.where(observed > 0, observed, 1.0)
    correlation = torch.where(
        torch.eye(len(a), dtype=torch.bool, device=a.device), diagonal, correlation
    )
    if (correlation > 1 + math.sqrt(torch.finfo(cov.dtype).eps)).any():
        raise ValueError("Inconsistent cross-covariance for SUR.")
    # Integrate Plackett's derivative after substituting t = sin(theta).
    # Avoid a singular asin derivative at perfect correlation.
    perfect = correlation >= 1
    angle = torch.where(perfect, math.pi / 2, torch.asin(torch.where(perfect, 0.0, correlation)))
    # 16-node Gauss-Legendre quadrature, one matrix per node.
    k = torch.arange(1, 16, dtype=cov.dtype, device=cov.device)
    off = torch.diag(k / (4 * k.square() - 1).sqrt(), diagonal=1)
    nodes, vectors = torch.linalg.eigh(off + off.T)
    acc = torch.zeros_like(angle)
    exponent = -a[:, None].square()
    for node, weight in zip(nodes, vectors[0].square(), strict=True):
        theta = angle * ((1 + node) / 2)
        acc = acc + weight * (exponent / (1 + theta.sin())).exp()
    score = (angle * acc).mean(dim=0) / (2 * math.pi)
    _finite(score, "SUR score")
    return score
