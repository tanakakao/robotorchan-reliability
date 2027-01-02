"""Fixed proposals and conditional normal integration in standard space."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from time import perf_counter
from typing import Literal

import torch
from torch import Tensor

from ..core import (
    BudgetExceeded,
    EvaluationBudget,
    EvaluationStats,
    Evaluator,
    ReliabilityProblem,
    ReliabilityResult,
    failure_mask,
)
from .sampling import (
    _UNLIMITED,
    _check_problem,
    _Diagnostics,
    _interval,
    _normal_points,
    _SamplingOptions,
)


def _fixed(value: Tensor, name: str, ndim: int) -> None:
    if not isinstance(value, Tensor) or value.dtype != torch.float64 or value.device.type != "cpu":
        raise TypeError(f"{name} must be a CPU float64 tensor.")
    if value.ndim != ndim or not value.numel() or not torch.isfinite(value).all():
        raise ValueError(f"{name} must be finite, nonempty and {ndim}-dimensional.")
    if value.requires_grad:
        raise ValueError(f"{name} must be fixed. Explicitly detach after independent fitting.")


def _run(
    method: ImportanceSampling | LineSampling,
    problem: ReliabilityProblem,
    budget: EvaluationBudget,
    diagnostics: _Diagnostics,
) -> ReliabilityResult:
    start = perf_counter()
    _check_problem(problem)
    ev = Evaluator(problem, budget=budget)
    diagnostics.update(
        batch_size=method.batch_size,
        confidence_level=method.confidence_level,
        input_dtype="torch.float64",
    )
    is_line = isinstance(method, LineSampling)
    status: Literal["success", "budget_exhausted", "failed"] = "success"
    pf = None
    try:
        generator = torch.Generator(device="cpu").manual_seed(method.seed)
        pf = method._estimate(ev, generator, diagnostics)
    except BudgetExceeded as exc:
        status = "budget_exhausted"
        diagnostics["error"] = str(exc)
    except Exception as exc:
        status = "failed"
        diagnostics["error"] = f"{type(exc).__name__}: {exc}"
    return ReliabilityResult(
        estimator="line_sampling" if is_line else "importance_sampling",
        pf=pf,
        stats=ev.stats,
        status=status,
        seed=method.seed,
        converged=None,
        wall_time_seconds=perf_counter() - start,
        assumptions="Deterministic scalar g(X) <= 0, independent standard coordinates, "
        + (
            "fixed direction, at most one event transition per grid cell"
            if is_line
            else "IID draws from a fixed full-support Gaussian mixture"
        ),
        uncertainty=(
            "IID line sampling with separate grid and tail error allowance"
            if is_line
            else "IID ordinary importance sampling, fixed proposal"
        ),
        diagnostics=diagnostics,
    )


def _ess(log_weights: Tensor) -> float:
    scaled = (log_weights - log_weights.max()).exp()
    return (scaled.sum().square() / scaled.square().sum()).item()


@dataclass(frozen=True, kw_only=True, eq=False)
class ImportanceSampling(_SamplingOptions):
    """Ordinary IS with equally likely N(center,I) components, centers shaped [k,d]."""

    centers: Tensor
    n_samples: int

    def __post_init__(self) -> None:
        super().__post_init__()
        _fixed(self.centers, "centers", 2)
        if type(self.n_samples) is not int or self.n_samples < 2:
            raise ValueError("n_samples must be an integer >= 2.")

    def run(
        self, problem: ReliabilityProblem, *, budget: EvaluationBudget = _UNLIMITED
    ) -> ReliabilityResult:
        """Estimate inclusive failure probability with a fixed CPU float64 proposal."""
        if self.centers.shape[1] != problem.dimension:
            raise ValueError("centers must have shape [k, dimension].")
        return _run(
            self, problem, budget, dict(centers=self.centers, requested_points=self.n_samples)
        )

    def _estimate(self, ev: Evaluator, generator: torch.Generator, info: _Diagnostics) -> Tensor:
        n = self.n_samples
        calls = (n + self.batch_size - 1) // self.batch_size
        EvaluationStats(budget=ev.stats.budget, n_true=n, true_calls=calls)
        k, d = self.centers.shape
        labels = torch.randint(k, (n,), generator=generator, device="cpu") if k > 1 else None
        offsets = self.centers.square().sum(1) / 2
        log_w = self.centers.new_empty(n)
        hits = torch.empty(n, dtype=torch.bool, device="cpu")
        for start in range(0, n, self.batch_size):
            size = min(self.batch_size, n - start)
            batch = slice(start, start + size)
            shift = self.centers[0] if labels is None else self.centers[labels[batch]]
            u = shift + _normal_points(size, d, generator)
            # q_j(u) / phi(u) = exp(u @ center_j - ||center_j||^2 / 2).
            log_w[batch] = math.log(k) - torch.logsumexp(u @ self.centers.T - offsets, dim=1)
            if not torch.isfinite(log_w[batch]).all():
                raise FloatingPointError("Nonfinite log weights.")
            hits[batch] = failure_mask(ev.evaluate(u, space="standard"))
        info.update(
            n_failures=int(hits.sum()),
            effective_sample_size=_ess(log_w),
            log_mean_weight=(torch.logsumexp(log_w, 0) - math.log(n)).item(),
            min_log_weight=log_w.min().item(),
            max_log_weight=log_w.max().item(),
        )
        if not hits.any():
            # For every shift m, Q_m(A) >= Phi(Phi^-1(P(A)) - ||m||).
            upper_q = -math.expm1(math.log1p(-self.confidence_level) / n)
            radius = torch.linalg.vector_norm(self.centers, dim=1).max().item()
            upper = 1.0
            if upper_q < 1:
                quantile = NormalDist().inv_cdf(upper_q)
                upper = math.erfc(-(quantile + radius) / math.sqrt(2)) / 2
            info.update(
                interval_method="gaussian_shift_upper",
                confidence_interval=_interval(0, upper),
                warning="No failures under the proposal. Use the upper bound.",
            )
            return log_w.new_zeros(())
        event_logs = log_w[hits]
        info["event_effective_sample_size"] = _ess(event_logs)
        log_pf = torch.logsumexp(event_logs, 0) - math.log(n)
        info["log_pf"] = log_pf.item()
        if log_pf > 0:
            raise FloatingPointError("Ordinary importance estimate exceeds one.")
        pf = log_pf.exp()
        if pf == 0:
            raise FloatingPointError("Positive probability underflowed.")
        # Work relative to the mean so that tiny raw weights need not be squared.
        relative = torch.zeros_like(log_w)
        relative[hits] = (event_logs - log_pf).exp()
        cv = relative.std().item() / math.sqrt(n)
        se = pf.item() * cv
        if cv > 0 and se**2 == 0:
            raise FloatingPointError("Estimator variance underflowed.")
        info.update(standard_error=se, variance=se**2, coefficient_of_variation=cv)
        if se == 0:
            info.update(
                interval_method="unresolved",
                confidence_interval=_interval(0, 1),
                warning="Constant contributions. Sampling uncertainty is unresolved.",
            )
        else:
            delta = -NormalDist().inv_cdf((1 - self.confidence_level) / 2) * se
            info.update(
                interval_method="asymptotic_normal",
                confidence_interval=_interval(max(0, pf.item() - delta), min(1, pf.item() + delta)),
            )
        return pf


def _mass(lo: Tensor, hi: Tensor) -> Tensor:
    """Normal interval mass, reflecting positive intervals to avoid cancellation at one."""
    flip = lo > 0
    a = torch.where(flip, -hi, lo)
    b = torch.where(flip, -lo, hi)
    return (torch.erfc(-b / math.sqrt(2)) - torch.erfc(-a / math.sqrt(2))) / 2


@dataclass(frozen=True, kw_only=True, eq=False)
class LineSampling(_SamplingOptions):
    """Integrate along a fixed [d] direction with at most one transition per grid cell."""

    direction: Tensor
    n_lines: int
    radius: float = 8.0
    grid_steps: int = 16
    bisections: int = 36

    def __post_init__(self) -> None:
        super().__post_init__()
        _fixed(self.direction, "direction", 1)
        norm = torch.linalg.vector_norm(self.direction)
        if not torch.isfinite(norm) or norm == 0:
            raise ValueError("direction must have a finite, nonzero norm.")
        if (
            type(self.radius) not in (float, int)
            or not math.isfinite(self.radius)
            or self.radius <= 0
        ):
            raise ValueError("radius must be positive and finite.")
        for name, minimum in (("n_lines", 2), ("grid_steps", 1), ("bisections", 1)):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")

    def run(
        self, problem: ReliabilityProblem, *, budget: EvaluationBudget = _UNLIMITED
    ) -> ReliabilityResult:
        """Sample perpendicular offsets and refine detected event transitions on CPU."""
        if len(self.direction) != problem.dimension:
            raise ValueError("direction must have shape [dimension].")
        return _run(
            self,
            problem,
            budget,
            dict(
                direction=self.direction,
                n_lines=self.n_lines,
                radius=self.radius,
                grid_steps=self.grid_steps,
                bisections=self.bisections,
            ),
        )

    def _estimate(self, ev: Evaluator, generator: torch.Generator, info: _Diagnostics) -> Tensor:
        direction = self.direction / torch.linalg.vector_norm(self.direction)
        grid = torch.linspace(
            -self.radius, self.radius, self.grid_steps + 1, dtype=torch.float64, device="cpu"
        )
        if not (grid.diff() > 0).all():
            raise FloatingPointError("Grid spacing is unresolved.")
        values = []
        errors = []
        counts = []
        # Bound both the initial grid and all subsequent refinement batches.
        chunk = max(1, self.batch_size // len(grid))
        for start in range(0, self.n_lines, chunk):
            z = _normal_points(min(chunk, self.n_lines - start), len(direction), generator)
            base = z - (z @ direction)[:, None] * direction
            p, error, count = self._lines(ev, base, direction, grid)
            values.append(p)
            errors.append(error)
            counts.append(count)
        probs = torch.cat(values)
        crossings = torch.cat(counts)
        pf = probs.mean()
        tail = math.erfc(self.radius / math.sqrt(2))
        root = torch.cat(errors).mean().item()
        identical = bool((probs == probs[0]).all())
        se = 0.0 if identical else probs.std().item() / math.sqrt(self.n_lines)
        if not identical and se**2 == 0:
            raise FloatingPointError("Line estimator variance underflowed.")
        width = (
            math.sqrt(math.log(2 / (1 - self.confidence_level)) / (2 * self.n_lines)) + tail + root
        )
        info.update(
            n_crossings=int(crossings.sum()),
            max_crossings=int(crossings.max()),
            lines_without_crossings=int((crossings == 0).sum()),
            standard_error=se,
            variance=se**2,
            tail_bound=tail,
            root_bound=root,
            interval_method="line_hoeffding_with_numerical_bounds",
            confidence_interval=_interval(max(0, pf.item() - width), min(1, pf.item() + width)),
        )
        if identical:
            info["warning"] = "Identical line estimates. Check direction, grid and tail bounds."
        return pf

    def _lines(
        self, ev: Evaluator, base: Tensor, direction: Tensor, grid: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        def classify(points: Tensor) -> Tensor:
            return torch.cat(
                [
                    failure_mask(ev.evaluate(batch, space="standard"))
                    for batch in points.split(self.batch_size)
                ]
            )

        points = base[:, None, :] + grid[:, None] * direction
        failed = classify(points.flatten(0, 1)).view(len(base), len(grid))
        changes = failed[:, 1:] != failed[:, :-1]
        row, cell = changes.nonzero(as_tuple=True)
        lo, hi = grid[cell], grid[cell + 1]
        if len(row):
            left = failed[row, cell]
            for _ in range(self.bisections):
                mid = (lo + hi) / 2
                if not ((lo < mid) & (mid < hi)).all():
                    raise FloatingPointError("Bisection stalled at machine precision.")
                same = classify(base[row] + mid[:, None] * direction) == left
                lo, hi = torch.where(same, mid, lo), torch.where(same, hi, mid)
        error = base.new_zeros(len(base)).index_add_(0, row, _mass(lo, hi))

        # Extend endpoint states to infinity. Pair each entry with its next exit
        # in row-major order, including fully failed lines and disjoint tails.
        boundaries = base.new_empty(len(base), len(grid) + 1)
        boundaries[:, 0], boundaries[:, -1] = -math.inf, math.inf
        boundaries[row, cell + 1] = (lo + hi) / 2
        outside = failed.new_zeros(len(base), 1)
        before, after = torch.cat((outside, failed), 1), torch.cat((failed, outside), 1)
        enter = after & ~before
        leave = before & ~after
        mass = _mass(boundaries[enter], boundaries[leave])
        if (mass <= 0).any():
            raise FloatingPointError("Positive failure interval mass is unresolved.")
        probabilities = base.new_zeros(len(base)).index_add_(0, enter.nonzero()[:, 0], mass)
        if not ((probabilities >= 0) & (probabilities <= 1)).all():
            raise FloatingPointError("Invalid conditional probability.")
        return probabilities, error, changes.sum(1)
