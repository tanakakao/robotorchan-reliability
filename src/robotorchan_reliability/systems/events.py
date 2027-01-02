"""System failure events evaluated on simultaneous component outcomes."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import torch
from torch import Tensor


@dataclass(frozen=True)
class SystemEvent:
    """Map Boolean component failures [..., m] to Boolean system failure [...].

    A k-out-of-n system requires at least k working components. A custom
    rule takes one Boolean vector [m] and returns one scalar Boolean tensor.
    Use tensor logic compatible with torch.vmap, e.g. f[0] | (f[1] & f[2]).
    """

    rule: Literal["series", "parallel", "k_out_of_n"] | Callable[[Tensor], Tensor]
    k: int | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not callable(self.rule) and (
            not isinstance(self.rule, str) or self.rule not in ("series", "parallel", "k_out_of_n")
        ):
            raise ValueError("Expected series, parallel, k_out_of_n or a callable.")
        if isinstance(self.rule, str) and self.rule == "k_out_of_n":
            if type(self.k) is not int or self.k < 1:
                raise ValueError("k must be a positive integer.")
        elif self.k is not None:
            raise ValueError("k is only valid for k_out_of_n.")

    def _check_components(self, n: int) -> None:
        if self.k is not None and self.k > n:
            raise ValueError("k cannot exceed the number of components.")

    def __call__(self, failed: Tensor) -> Tensor:
        """Reduce failure indicators from failure_mask, with True denoting failure."""
        if not isinstance(failed, Tensor) or failed.dtype != torch.bool:
            raise TypeError("Expected Boolean failure indicators.")
        if not failed.ndim or not failed.numel():
            raise ValueError("Expected nonempty component indicators [..., m].")
        n = failed.shape[-1]
        self._check_components(n)
        if callable(self.rule):
            # Isolate the component axis even when batch size equals component count.
            result = torch.vmap(self.rule)(failed.reshape(-1, n))
            if (
                not isinstance(result, Tensor)
                or result.dtype != torch.bool
                or result.device != failed.device
            ):
                raise ValueError("Custom logic must return a Boolean tensor on the input device.")
            if result.shape != (failed.numel() // n,):
                raise ValueError("Custom logic must return one scalar per point.")
            return result.reshape(failed.shape[:-1])
        if self.rule == "series":
            return failed.any(dim=-1)
        if self.rule == "parallel":
            return failed.all(dim=-1)
        assert self.k is not None
        return (~failed).sum(dim=-1) < self.k
