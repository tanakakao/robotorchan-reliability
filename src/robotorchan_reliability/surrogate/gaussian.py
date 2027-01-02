"""Latent scalar Gaussian predictions and a lazy optional BoTorch adapter."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ..core import failure_mask
from ..core.problem import _finite

if TYPE_CHECKING:
    from botorch.models.model import Model


@dataclass(frozen=True, eq=False)
class GaussianPrediction:
    """Latent margin moments [n] and optional joint realizations [n_paths,n]."""

    mean: Tensor
    variance: Tensor
    samples: Tensor | None = None
    covariance: Tensor | None = None

    def __post_init__(self) -> None:
        _finite(self.mean, "mean")
        _finite(self.variance, "variance", self.mean)
        if self.mean.ndim != 1 or self.variance.shape != self.mean.shape:
            raise ValueError("Mean and variance must both have shape [n].")
        if (self.variance < 0).any():
            raise ValueError("Negative latent variance.")
        if self.covariance is not None:
            covariance, tolerance = _symmetric_covariance(self.mean, self.covariance)
            if not torch.equal(self.variance, covariance.diagonal()):
                raise ValueError("Covariance diagonal must equal variance.")
            if torch.linalg.eigvalsh(covariance).min() < -tolerance:
                raise ValueError("Joint covariance is not positive semidefinite.")
        if self.samples is not None:
            _finite(self.samples, "samples", self.mean)
            if self.samples.ndim != 2 or self.samples.shape[1:] != self.mean.shape:
                raise ValueError("Joint samples must have shape [n_paths,n].")

    @property
    def log_failure_probability(self) -> Tensor:
        """Pointwise log P(g <= 0), including deterministic zero and one."""
        positive = self.variance > 0
        scale = torch.where(positive, self.variance, 1.0).sqrt()
        log_tail = torch.special.log_ndtr(-self.mean / scale)
        deterministic = failure_mask(self.mean).to(self.mean).log()
        return torch.where(positive, log_tail, deterministic)

    @property
    def failure_probability(self) -> Tensor:
        """Pointwise P(g <= 0), with the inclusive deterministic limit at zero variance."""
        return self.log_failure_probability.exp()

    def calibration(self, observed: Tensor, *, level: float = 0.95) -> dict[str, Tensor]:
        """Score noiseless held-out physical margins against latent marginal predictions."""
        _finite(observed, "observed", self.mean)
        if observed.shape != self.mean.shape:
            raise ValueError("Expected observed margins of shape [n].")
        if type(level) is not float or not 0 < level < 1:
            raise ValueError("level must be a float in (0, 1).")
        residual = observed - self.mean
        z = -NormalDist().inv_cdf((1 - level) / 2)
        failed, predicted = failure_mask(observed), failure_mask(self.mean)
        scores = {
            "rmse": residual.square().mean().sqrt(),
            "coverage": (residual.abs() <= z * self.variance.sqrt()).to(self.mean).mean(),
            "pf_error": (self.failure_probability - failed.to(self.mean)).mean(),
            "brier": (self.failure_probability - failed.to(self.mean)).square().mean(),
            "misclassification": (predicted != failed).to(self.mean).mean(),
            "false_safe_fraction": (failed & ~predicted).to(self.mean).mean(),
        }
        # A Dirac mass has no Gaussian density with respect to Lebesgue measure.
        if (self.variance > 0).all():
            scores["nlpd"] = (
                0.5
                * (
                    math.log(2 * math.pi) + self.variance.log() + residual.square() / self.variance
                ).mean()
            )
        for key, value in scores.items():
            _finite(value, key)
        return scores


def _symmetric_covariance(mean: Tensor, covariance: Tensor) -> tuple[Tensor, Tensor]:
    _finite(covariance, "covariance", mean)
    n = len(mean)
    if covariance.shape != (n, n):
        raise ValueError("Expected a scalar joint covariance [n,n].")
    # Conditioning subtracts nearly equal matrices. Its rounding error can
    # exceed n * eps relative to the much smaller posterior covariance.
    tolerance = math.sqrt(torch.finfo(mean.dtype).eps) * covariance.abs().max()
    if (covariance - covariance.T).abs().max() > tolerance:
        raise ValueError("Asymmetric joint covariance.")
    return covariance / 2 + covariance.T / 2, tolerance


def _joint_samples(mean: Tensor, covariance: Tensor, n_paths: int, seed: int) -> Tensor:
    """Use a dense PSD root so duplicate sites and deterministic values need no jitter."""
    n = len(mean)
    symmetric, tolerance = _symmetric_covariance(mean, covariance)
    values, vectors = torch.linalg.eigh(symmetric)
    if values.min() < -tolerance:
        raise ValueError("Joint covariance is not positive semidefinite.")
    # Only negative eigenvalues within the roundoff tolerance are treated as zero.
    root = vectors * values.clamp_min(0).sqrt()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.randn(n_paths, n, generator=generator, dtype=mean.dtype, device="cpu")
    paths = mean + base @ root.T
    return torch.where(covariance.diagonal() == 0, mean, paths)


@dataclass(frozen=True, eq=False)
class BoTorchSurrogate:
    """Read an eval-mode, single-output BoTorch or robotorchan GP in physical space."""

    model: Model

    def __post_init__(self) -> None:
        try:
            from botorch.models.model import Model
        except ImportError as exc:
            raise ImportError(
                "Install robotorchan-reliability[gp] to use BoTorchSurrogate."
            ) from exc
        if not isinstance(self.model, Model):
            raise TypeError("Expected a BoTorch Model.")
        if self.model.num_outputs != 1 or self.model.batch_shape:
            raise ValueError("Expected an unbatched single-output GP.")

    def predict(
        self,
        x: Tensor,
        *,
        n_paths: int = 0,
        path_seed: int | None = None,
        include_covariance: bool = False,
    ) -> GaussianPrediction:
        """Return latent predictions on [n,d] CPU float64 points in one posterior call."""
        from botorch.posteriors.gpytorch import GPyTorchPosterior

        _finite(x, "x")
        if x.ndim != 2 or x.device.type != "cpu" or x.dtype != torch.float64:
            raise ValueError("Expected CPU float64 physical inputs [n,d].")
        if self.model.training:
            raise ValueError("Set the GP to eval mode before prediction.")
        _check_paths(n_paths, path_seed)
        posterior = self.model.posterior(x, observation_noise=False)
        if type(posterior) is not GPyTorchPosterior:
            raise TypeError(
                "Expected a Gaussian GPyTorchPosterior without output transforms of its law."
            )
        mean = posterior.mean
        _finite(mean, "posterior mean", x)
        if mean.shape != (len(x), 1):
            raise ValueError("Expected posterior mean [n,1].")
        mean = mean.squeeze(-1)
        # Read the actual diagonal before GPyTorch's variance reporting floor.
        operator = posterior.distribution.lazy_covariance_matrix
        covariance = operator.to_dense() if include_covariance else None
        variance = (
            covariance.diagonal() if covariance is not None else operator.diagonal(dim1=-2, dim2=-1)
        )
        samples = None
        if path_seed is not None:
            samples = _joint_samples(mean, operator.to_dense(), n_paths, path_seed)
        return GaussianPrediction(mean, variance, samples, covariance)


def _check_paths(n_paths: int, path_seed: int | None) -> None:
    if type(n_paths) is not int or n_paths < 0:
        raise ValueError("n_paths must be a nonnegative integer.")
    if n_paths:
        if type(path_seed) is not int or not 0 <= path_seed < 2**32:
            raise ValueError("Supply a 32-bit unsigned path_seed for joint draws.")
    elif path_seed is not None:
        raise ValueError("path_seed requires n_paths > 0.")
