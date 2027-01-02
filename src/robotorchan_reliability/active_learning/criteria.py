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


def _quadrature(order: int, reference: Tensor) -> tuple[Tensor, Tensor]:
    """Gauss-Legendre nodes and weights on the unit interval."""
    k = torch.arange(1, order, dtype=reference.dtype, device=reference.device)
    off = torch.diag(k / (4 * k.square() - 1).sqrt(), diagonal=1)
    nodes, vectors = torch.linalg.eigh(off + off.T)
    return (nodes + 1) / 2, vectors[0].square()


def _log_tent_tail(a: Tensor, width: float) -> Tensor:
    # Factor out the density at the nearer edge. Truncate each half only
    # after at least 48 log units of decay in the far tail.
    u, weights = _quadrature(32, a)
    t = (a - width)[:, None]
    length = (48 / t.clamp_min(1)).clamp_max(width)
    z = length * u
    first = z * (-t * z - z.square() / 2).exp()
    second = (width - z) * (-t * (width + z) - (width + z).square() / 2).exp()
    return (
        (length.log() - t.square() / 2).squeeze(-1)
        - math.log(2 * math.pi) / 2
        + ((first + second) @ weights).log()
    )


def expected_feasibility(
    prediction: GaussianPrediction, *, bandwidth: float = 2.0, log: bool = False
) -> Tensor:
    """Maximize E[(bandwidth * SD - |G|)+] or its natural logarithm."""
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
    tail = (a - bandwidth >= 8) | (bandwidth < 0.01)
    if (gain[~tail] <= 0).any():
        raise FloatingPointError("Numerically nonpositive expected feasibility.")
    log_gain = torch.where(tail, 1.0, gain).log()
    if tail.any():
        log_gain[tail] = _log_tent_tail(a[tail], bandwidth)
    result = log_gain + sigma.log()
    _finite(result, "Log expected feasibility")
    result = result.masked_fill(prediction.variance == 0, -math.inf)
    if log:
        return result
    value = result.exp()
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
    log: bool = False,
) -> Tensor:
    """Maximize expected reduction of pool-average Bernoulli variance.

    Each site is a possible next observation. Condition on its latent value
    plus independent Gaussian noise of the supplied variance (default zero).
    Set log=True for natural-log scores in the tails.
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
    # Concentrate nodes near the upper endpoint for large distances.
    nodes, weights = _quadrature(16, cov)
    exponent = -a[:, None].square()
    acc = torch.full_like(angle, -math.inf)
    for u, weight in zip(nodes, weights, strict=True):
        theta = angle * (1 - u.square())
        term = (2 * u * weight).log() + exponent / (1 + theta.sin())
        acc = torch.logaddexp(acc, term)
    positive = angle > 0
    log_gain = acc + torch.where(positive, angle, 1.0).log() - math.log(2 * math.pi)
    full = torch.special.log_ndtr(-a) + torch.special.log_ndtr(a)
    log_gain = torch.where(perfect, full[:, None], log_gain).masked_fill(~positive, -math.inf)
    informative = variance > 0
    score = torch.logsumexp(torch.where(informative, log_gain, 0.0), dim=0) - math.log(len(a))
    _finite(score, "Log SUR score")
    score = score.masked_fill(~informative, -math.inf)
    return score if log else score.exp()
