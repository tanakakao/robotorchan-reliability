"""Physical limit states and their inclusive failure event."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

LimitState = Callable[..., Tensor]


def _finite(value: Tensor, name: str, reference: Tensor | None = None) -> None:
    if not isinstance(value, Tensor) or value.dtype not in (torch.float32, torch.float64):
        raise TypeError(f"{name} must be a float32 or float64 tensor.")
    if reference is not None and (
        value.dtype != reference.dtype or value.device != reference.device
    ):
        raise ValueError(f"{name} must preserve the input dtype and device.")
    if not value.numel() or not torch.isfinite(value).all():
        raise ValueError(f"{name} must be nonempty and finite.")


def failure_mask(margins: Tensor) -> Tensor:
    """Mark g <= 0 elementwise, preserving any component axis."""
    _finite(margins, "Margins")
    return margins <= 0


@dataclass(frozen=True, eq=False)
class ReliabilityProblem:
    """A physical limit state g(X) or g(X, design) and an optional input map.

    X has shape (..., dimension). A fixed design [p] is passed separately.
    A scalar margin has shape (...). Set n_components=m to require (..., m).
    Pass a pointwise standard-to-physical callable such as copula.to_physical
    when evaluating in independent standard normal coordinates.
    """

    dimension: int
    limit_state: LimitState
    design: Tensor | None = None
    transform: Callable[[Tensor], Tensor] | None = None
    n_components: int | None = None

    def __post_init__(self) -> None:
        if type(self.dimension) is not int or self.dimension < 1:
            raise ValueError("dimension must be a positive integer.")
        if self.n_components is not None and (
            type(self.n_components) is not int or self.n_components < 1
        ):
            raise ValueError("n_components must be a positive integer or None.")
        if not callable(self.limit_state) or (
            self.transform is not None and not callable(self.transform)
        ):
            raise TypeError("The limit state and any supplied transform must be callable.")
        if self.design is not None:
            _finite(self.design, "Design")
            if self.design.ndim != 1:
                raise ValueError("Design must have shape [p].")

    def _validate_points(self, points: Tensor) -> None:
        _finite(points, "Points")
        if points.ndim == 0 or points.shape[-1] != self.dimension:
            raise ValueError(f"Expected points with shape (..., {self.dimension}).")
        if self.design is not None:
            _finite(self.design, "Design", points)

    def _physical(self, points: Tensor, space: str) -> Tensor:
        if space == "physical":
            return points
        if space != "standard":
            raise ValueError("space must be 'physical' or 'standard'.")
        if self.transform is None:
            raise ValueError("Standard coordinates require an explicit transform.")
        x = self.transform(points)
        _finite(x, "Transformed points", points)
        if x.shape != points.shape:
            raise ValueError("The transform must preserve point shape.")
        return x

    def _evaluate(self, model: LimitState, x: Tensor) -> Tensor:
        margins = model(x) if self.design is None else model(x, self.design)
        _finite(margins, "Margins", x)
        expected = x.shape[:-1]
        if self.n_components is not None:
            expected += (self.n_components,)
        if margins.shape != expected:
            raise ValueError(
                f"Expected margin shape {tuple(expected)}, got {tuple(margins.shape)}."
            )
        return margins
