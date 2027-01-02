"""Synchronous, point-based accounting for vectorized limit states."""

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Literal

from torch import Tensor

from .problem import LimitState, ReliabilityProblem


class BudgetExceeded(RuntimeError):
    """The entire requested batch cannot fit within the remaining budget."""


def _count(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")


def _nonnegative(value: float, name: str) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")


@dataclass(frozen=True, kw_only=True)
class EvaluationBudget:
    """Hard point and cost limits. None means unlimited, zero forbids spending."""

    max_true: int | None = None
    max_surrogate: int | None = None
    max_cost: float | None = None
    true_cost: float = 1.0
    surrogate_cost: float = 1.0

    def __post_init__(self) -> None:
        if self.max_true is not None:
            _count(self.max_true, "max_true")
        if self.max_surrogate is not None:
            _count(self.max_surrogate, "max_surrogate")
        if self.max_cost is not None:
            _nonnegative(self.max_cost, "max_cost")
        _nonnegative(self.true_cost, "true_cost")
        _nonnegative(self.surrogate_cost, "surrogate_cost")


@dataclass(frozen=True, kw_only=True)
class EvaluationStats:
    """Immutable snapshot of attempted points, batch calls and failed calls."""

    budget: EvaluationBudget = EvaluationBudget()
    n_true: int = 0
    n_surrogate: int = 0
    true_calls: int = 0
    surrogate_calls: int = 0
    failed_calls: int = 0
    cost: float = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.budget, EvaluationBudget):
            raise TypeError("Expected an EvaluationBudget.")
        for name in ("n_true", "n_surrogate", "true_calls", "surrogate_calls", "failed_calls"):
            _count(getattr(self, name), name)
        if self.failed_calls > self.true_calls + self.surrogate_calls:
            raise ValueError("Failed calls cannot exceed attempted calls.")
        for label, n, calls, limit in (
            ("true", self.n_true, self.true_calls, self.budget.max_true),
            ("surrogate", self.n_surrogate, self.surrogate_calls, self.budget.max_surrogate),
        ):
            if calls > n or (n and not calls):
                raise ValueError(f"Inconsistent {label} call and point counts.")
            if limit is not None and n > limit:
                raise BudgetExceeded(f"Batch exceeds {label} point budget.")
        # Compute from total counts, avoiding accumulation error at decimal caps.
        cost = self.n_true * Fraction(str(self.budget.true_cost)) + self.n_surrogate * Fraction(
            str(self.budget.surrogate_cost)
        )
        if self.budget.max_cost is not None and cost > Fraction(str(self.budget.max_cost)):
            raise BudgetExceeded("Batch exceeds cost budget.")
        _nonnegative(float(cost), "Total cost")
        object.__setattr__(self, "cost", float(cost))

    @property
    def n_evaluations(self) -> int:
        """Total attempted points across both sources."""
        return self.n_true + self.n_surrogate


class Evaluator:
    """Evaluate one problem sequentially, optionally with a separate surrogate.

    Each batch is charged in full at dispatch. A callback error or malformed
    output consumes that charge. Input and budget rejections consume nothing.
    """

    def __init__(
        self,
        problem: ReliabilityProblem,
        *,
        budget: EvaluationBudget = EvaluationBudget(),
        surrogate: LimitState | None = None,
    ) -> None:
        if surrogate is not None and not callable(surrogate):
            raise TypeError("Surrogate must be callable.")
        self.problem = problem
        self.surrogate = surrogate
        self._stats = EvaluationStats(budget=budget)

    @property
    def stats(self) -> EvaluationStats:
        """Return a snapshot unaffected by later calls."""
        return self._stats

    def evaluate(
        self,
        points: Tensor,
        *,
        space: Literal["physical", "standard"] = "physical",
        source: Literal["true", "surrogate"] = "true",
    ) -> Tensor:
        """Return validated margins with gradients. One point is one evaluation."""
        if source not in ("true", "surrogate"):
            raise ValueError("source must be 'true' or 'surrogate'.")
        model = self.problem.limit_state if source == "true" else self.surrogate
        if model is None:
            raise ValueError("No surrogate was supplied.")
        self.problem._validate_points(points)
        n = points.numel() // self.problem.dimension
        current = self._stats
        if source == "true":
            planned = replace(current, n_true=current.n_true + n, true_calls=current.true_calls + 1)
        else:
            planned = replace(
                current,
                n_surrogate=current.n_surrogate + n,
                surrogate_calls=current.surrogate_calls + 1,
            )
        x = self.problem._physical(points, space)
        self._stats = planned
        try:
            return self.problem._evaluate(model, x)
        except Exception:
            self._stats = replace(self._stats, failed_calls=self._stats.failed_calls + 1)
            raise
