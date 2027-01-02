"""Maps between independent standard normals and continuous physical variables."""

import math
from collections.abc import Callable, Sequence

import torch
from torch import Tensor
from torch.distributions import Distribution, LogNormal, Normal


def _finite(x: Tensor, name: str) -> None:
    if x.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} must have dtype float32 or float64.")
    if not torch.isfinite(x).all():
        raise ValueError(f"{name} must be finite.")


def _compatible(x: Tensor, reference: Tensor) -> None:
    if x.device != reference.device or x.dtype != reference.dtype:
        raise ValueError("All parameters and inputs must share dtype and device.")


def _points(x: Tensor, d: int) -> None:
    if x.ndim == 0 or x.shape[-1] != d:
        raise ValueError(f"Expected shape (..., {d}).")
    _finite(x, "Points")


def _law(law: Distribution, reference: Tensor, *, conditional: bool = False) -> None:
    if not isinstance(law, Distribution) or law.event_shape or law.support.is_discrete:
        raise TypeError("Expected a continuous scalar torch distribution.")
    if law.batch_shape and (not conditional or law.batch_shape != reference.shape[:-1]):
        raise ValueError("Expected scalar parameters or one conditional law per point.")
    for name, constraint in law.arg_constraints.items():
        parameter = getattr(law, name)
        _compatible(parameter, reference)
        _finite(parameter, name)
        if not constraint.check(parameter).all():
            raise ValueError(f"Invalid distribution parameter {name}.")


def _cholesky(matrix: Tensor, d: int, name: str) -> Tensor:
    if matrix.shape != (d, d) or d == 0:
        raise ValueError(f"Expected a nonempty {name} correlation matrix [{d}, {d}].")
    _finite(matrix, name)
    if not torch.equal(matrix, matrix.mT) or not (matrix.diagonal() == 1).all():
        raise ValueError(f"{name} correlation must be symmetric with unit diagonal.")
    factor, info = torch.linalg.cholesky_ex(matrix)
    if info.item() != 0:
        raise ValueError(f"{name} correlation must be positive definite.")
    return factor


def _interior(p: Tensor) -> Tensor:
    if not ((p > 0) & (p < 1)).all():
        raise ValueError("CDF must be strictly inside (0, 1). Check support or tail precision.")
    return p


def _quantile(law: Distribution, z: Tensor) -> Tensor:
    # Avoid a CDF/quantile round trip, especially for large positive z.
    if type(law) is Normal:
        x = law.loc + law.scale * z
    elif type(law) is LogNormal:
        x = (law.loc + law.scale * z).exp()
    else:
        p = _interior(0.5 * torch.erfc(-z / math.sqrt(2)))
        x = law.icdf(p)
        # Even an interior probability can round to a physical endpoint.
        _interior(law.cdf(x))
    _compatible(x, z)
    _finite(x, "Quantile")
    if x.shape != z.shape or not law.support.check(x).all():
        raise ValueError("Invalid quantile shape or value outside support.")
    return x


def _score(law: Distribution, x: Tensor) -> Tensor:
    if not law.support.check(x).all():
        raise ValueError("Input outside distribution support.")
    if type(law) is Normal:
        z = (x - law.loc) / law.scale
    elif type(law) is LogNormal:
        z = (x.log() - law.loc) / law.scale
    else:
        z = torch.special.ndtri(_interior(law.cdf(x)))
    _compatible(z, x)
    _finite(z, "Normal score")
    if z.shape != x.shape:
        raise ValueError("Invalid CDF shape.")
    return z


def _log_slope(law: Distribution, x: Tensor, z: Tensor) -> Tensor:
    if type(law) is Normal:
        return law.scale.log().expand_as(x)
    if type(law) is LogNormal:
        return law.scale.log() + x.log()
    return -0.5 * (z.square() + math.log(2 * math.pi)) - law.log_prob(x)


class GaussianCopula:
    """Continuous scalar marginals with an optional latent normal correlation.

    Omit latent_correlation for independence. For physical Pearson targets
    first use nataf_correlation. Input and output points have shape (..., d).
    """

    def __init__(
        self, marginals: Sequence[Distribution], *, latent_correlation: Tensor | None = None
    ) -> None:
        self.marginals = tuple(marginals)
        if not self.marginals:
            raise ValueError("Provide at least one marginal.")
        self.latent_correlation = latent_correlation
        if latent_correlation is not None:
            _cholesky(latent_correlation, len(self.marginals), "Latent")

    def _factor(self, points: Tensor) -> Tensor | None:
        _points(points, len(self.marginals))
        for law in self.marginals:
            _law(law, points)
        if self.latent_correlation is None:
            return None
        _compatible(self.latent_correlation, points)
        return _cholesky(self.latent_correlation, len(self.marginals), "Latent")

    def to_physical(self, u: Tensor) -> Tensor:
        """Transform independent standard normal coordinates to physical values."""
        factor = self._factor(u)
        z = u if factor is None else u @ factor.mT
        return torch.stack([_quantile(law, z[..., i]) for i, law in enumerate(self.marginals)], -1)

    def to_standard(self, x: Tensor) -> Tensor:
        """Return independent standard normal coordinates for physical points."""
        factor = self._factor(x)
        z = torch.stack([_score(law, x[..., i]) for i, law in enumerate(self.marginals)], -1)
        if factor is None:
            return z
        u = torch.linalg.solve_triangular(factor, z.unsqueeze(-1), upper=False).squeeze(-1)
        _finite(u, "Independent coordinates")
        return u

    def log_abs_det_jacobian(self, u: Tensor) -> Tensor:
        """Return log |det(dx/du)| of shape (...) at standard points u."""
        factor = self._factor(u)
        z = u if factor is None else u @ factor.mT
        result = u.new_zeros(u.shape[:-1])
        if factor is not None:
            result = result + factor.diagonal().log().sum()
        for i, law in enumerate(self.marginals):
            zi = z[..., i]
            result = result + _log_slope(law, _quantile(law, zi), zi)
        _finite(result, "Log Jacobian")
        return result


class Rosenblatt:
    """Ordered conditional transform for explicitly supplied continuous laws.

    Callback i receives physical prefix x[..., :i] and returns the distribution
    of X_i given that prefix. It must act pointwise without mixing batch rows.
    """

    def __init__(self, conditionals: Sequence[Callable[[Tensor], Distribution]]) -> None:
        self.conditionals = tuple(conditionals)
        if not self.conditionals or not all(map(callable, self.conditionals)):
            raise ValueError("Provide one callable per conditional distribution.")

    def _forward(self, u: Tensor, *, log_det: bool) -> Tensor:
        _points(u, len(self.conditionals))
        prefix = u[..., :0]
        result = u.new_zeros(u.shape[:-1])
        for i, conditional in enumerate(self.conditionals):
            law = conditional(prefix)
            _law(law, u, conditional=True)
            zi = u[..., i]
            xi = _quantile(law, zi)
            if log_det:
                result = result + _log_slope(law, xi, zi)
            prefix = torch.cat((prefix, xi.unsqueeze(-1)), dim=-1)
        if log_det:
            _finite(result, "Log Jacobian")
            return result
        return prefix

    def to_physical(self, u: Tensor) -> Tensor:
        """Generate physical values (..., d) by sequential conditional quantiles."""
        return self._forward(u, log_det=False)

    def to_standard(self, x: Tensor) -> Tensor:
        """Apply the ordered conditional CDFs, then standard normal quantiles."""
        _points(x, len(self.conditionals))
        scores = []
        for i, conditional in enumerate(self.conditionals):
            law = conditional(x[..., :i])
            _law(law, x, conditional=True)
            scores.append(_score(law, x[..., i]))
        return torch.stack(scores, -1)

    def log_abs_det_jacobian(self, u: Tensor) -> Tensor:
        """Return log |det(dx/du)| of shape (...) using the triangular Jacobian."""
        return self._forward(u, log_det=True)
