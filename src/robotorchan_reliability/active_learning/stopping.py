"""Convergence checks on a dedicated, repeated integration design."""

import math
from dataclasses import dataclass

from torch import Tensor

from ..estimators.gp import GPFailureProbability, _path_cdf_error


@dataclass(frozen=True, kw_only=True)
class BayesianStopping:
    """Require stable posterior means and resolved uncertainty on consecutive fits.

    Tolerances are absolute probabilities. The monitor uses common integration
    points across fits and independent seeds from the final estimate. A stop
    is a model-based diagnostic, with no guarantee on the physical error.
    """

    monitor: GPFailureProbability
    max_epistemic_radius: float
    max_integration_se: float
    max_change: float
    patience: int = 2

    def __post_init__(self) -> None:
        if not isinstance(self.monitor, GPFailureProbability):
            raise TypeError("Expected a GPFailureProbability monitor.")
        level = self.monitor.confidence_level
        if (
            not self.monitor.n_paths
            or _path_cdf_error(self.monitor.n_paths, level) >= (1 - level) / 2
        ):
            raise ValueError("Increase monitor n_paths to resolve both credible interval tails.")
        if type(self.patience) is not int or self.patience < 2:
            raise ValueError("patience must be an integer >= 2.")
        for name in ("max_epistemic_radius", "max_integration_se", "max_change"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1].")

    def _satisfied(self, means: Tensor, intervals: Tensor, errors: Tensor) -> bool:
        """Check the last window of fits, including both endpoints of every change."""
        if len(means) < self.patience:
            return False
        window = slice(-self.patience, None)
        bounds = intervals[window]
        se = errors[window]
        # Reject unresolved tails and constant integration probabilities.
        return bool(
            (bounds[:, 0] > 0).all()
            and (bounds[:, 1] < 1).all()
            and (se > 0).all()
            and (se <= self.max_integration_se).all()
            and ((bounds - means[window, None]).abs() <= self.max_epistemic_radius).all()
            and (means[window].diff().abs() <= self.max_change).all()
        )
