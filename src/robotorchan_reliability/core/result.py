"""Shared result contract for probability estimators."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

import torch
from torch import Tensor

from .evaluation import EvaluationStats, _nonnegative
from .problem import _finite


@dataclass(frozen=True, eq=False, kw_only=True)
class ReliabilityResult:
    """One scalar probability estimate or an explicit unsuccessful outcome.

    Use converged=None for a successful non-iterative method. Failures carry
    no probability. Record the uncertainty interpretation and assumptions
    even when reporting a failed run. Timing covers the entire estimator.
    """

    estimator: str
    pf: Tensor | None
    uncertainty: str
    assumptions: str
    stats: EvaluationStats
    wall_time_seconds: float
    status: Literal["success", "not_converged", "budget_exhausted", "failed"]
    converged: bool | None
    seed: int | None = None
    diagnostics: Mapping[str, str | int | float | Tensor] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for name in ("estimator", "uncertainty", "assumptions"):
            label = getattr(self, name)
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"{name} must be a nonempty string.")
        _nonnegative(self.wall_time_seconds, "wall_time_seconds")
        if not isinstance(self.stats, EvaluationStats):
            raise TypeError("Expected an EvaluationStats snapshot.")
        if self.seed is not None and type(self.seed) is not int:
            raise TypeError("seed must be an integer or None.")
        if self.converged is not None and type(self.converged) is not bool:
            raise TypeError("converged must be a boolean or None.")
        if self.status == "success":
            if self.pf is None or self.converged is False:
                raise ValueError("Success requires pf and cannot indicate non-convergence.")
            _finite(self.pf, "pf")
            if self.pf.ndim or not 0 <= self.pf <= 1:
                raise ValueError("pf must be a scalar probability in [0, 1].")
        elif self.status in ("not_converged", "budget_exhausted", "failed"):
            if self.pf is not None or self.converged is True:
                raise ValueError("Unsuccessful results cannot claim a probability or convergence.")
            if self.status == "not_converged" and self.converged is not False:
                raise ValueError("not_converged requires converged=False.")
        else:
            raise ValueError("Unknown reliability status.")
        object.__setattr__(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))

    @property
    def beta(self) -> Tensor | None:
        """Generalized index from pf, with signed infinities at the endpoints."""
        return None if self.pf is None else -torch.special.ndtri(self.pf)

    @property
    def n_true(self) -> int:
        return self.stats.n_true

    @property
    def n_surrogate(self) -> int:
        return self.stats.n_surrogate

    @property
    def n_evaluations(self) -> int:
        return self.stats.n_evaluations
