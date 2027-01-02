"""Fixed-size failure probability estimation from independent normal inputs."""

import math
import random
from dataclasses import dataclass
from statistics import NormalDist
from time import perf_counter
from typing import Literal

import torch
from torch import Tensor
from torch.quasirandom import SobolEngine

from ..core import (
    BudgetExceeded,
    EvaluationBudget,
    EvaluationStats,
    Evaluator,
    ReliabilityProblem,
    ReliabilityResult,
    failure_mask,
)

_Diagnostics = dict[str, str | int | float | Tensor]
_UNLIMITED = EvaluationBudget()


def _mc_diagnostics(k: int, n: int, level: float) -> _Diagnostics:
    if k == 0 or k == n:
        # Invert the probability of observing no occurrences of the missing outcome.
        bound = -math.expm1(math.log1p(-level) / n)
        return {
            "interval_method": "exact_upper" if k == 0 else "exact_lower",
            "confidence_interval": _interval(0, bound) if k == 0 else _interval(1 - bound, 1),
            "warning": "Only one outcome observed. Use the one-sided bound.",
        }
    p = k / n
    z = -NormalDist().inv_cdf((1 - level) / 2)
    center = (k + z**2 / 2) / (n + z**2)
    half = z * math.sqrt(k * (1 - p) + z**2 / 4) / (n + z**2)
    return {
        "standard_error": math.sqrt(p * (1 - p) / (n - 1)),
        "interval_method": "wilson",
        "confidence_interval": _interval(center - half, center + half),
    }


def _interval(lower: float, upper: float) -> Tensor:
    return torch.tensor([lower, upper], dtype=torch.float64, device="cpu")


def _qmc_diagnostics(counts: list[int], n: int, level: float) -> _Diagnostics:
    estimates = torch.tensor(counts, dtype=torch.float64, device="cpu") / n
    return _replicate_diagnostics(estimates, level)


def _replicate_diagnostics(estimates: Tensor, level: float) -> _Diagnostics:
    """Estimate sampling error across independent bounded replicate estimates."""
    r = len(estimates)
    mean = estimates.mean().item()
    radius = math.sqrt(math.log(2 / (1 - level)) / (2 * r))
    diagnostics: _Diagnostics = {
        "replicate_pf": estimates,
        "standard_error": estimates.std(unbiased=True).item() / math.sqrt(r),
        "interval_method": "replicate_hoeffding",
        "confidence_interval": _interval(max(0, mean - radius), min(1, mean + radius)),
    }
    if (estimates == estimates[0]).all():
        diagnostics["standard_error"] = 0.0
        diagnostics["warning"] = "Identical replicate estimates. Integration error is unresolved."
    return diagnostics


def _normal_points(size: int, dimension: int, stream: torch.Generator | SobolEngine) -> Tensor:
    if isinstance(stream, SobolEngine):
        unit = stream.draw(size, dtype=torch.float64)
    else:
        unit = torch.rand((size, dimension), generator=stream, dtype=torch.float64, device="cpu")
    if not ((unit > 0) & (unit < 1)).all():
        raise FloatingPointError("Unit sample reached a normal quantile endpoint.")
    return torch.special.ndtri(unit)


def _check_problem(problem: ReliabilityProblem) -> None:
    if problem.n_components is not None:
        raise ValueError("Sampling requires a scalar limit state.")
    if problem.transform is None:
        raise ValueError("Provide an explicit standard-to-physical transform.")


def _count_failures(
    evaluator: Evaluator,
    n: int,
    batch_size: int,
    dtype: torch.dtype,
    stream: torch.Generator | SobolEngine,
) -> int:
    count = 0
    for offset in range(0, n, batch_size):
        size = min(batch_size, n - offset)
        u = _normal_points(size, evaluator.problem.dimension, stream).to(dtype=dtype)
        count += failure_mask(evaluator.evaluate(u, space="standard")).sum().item()
    return count


@dataclass(frozen=True, kw_only=True, eq=False)
class _SamplingOptions:
    seed: int
    confidence_level: float = 0.95
    batch_size: int = 1024

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer.")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        if type(self.confidence_level) is not float or not 0 < self.confidence_level < 1:
            raise ValueError("confidence_level must be a float in (0, 1).")


@dataclass(frozen=True, kw_only=True)
class _Sampling(_SamplingOptions):
    dtype: torch.dtype = torch.float64

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.dtype not in (torch.float32, torch.float64):
            raise TypeError("dtype must be float32 or float64.")

    def _run(
        self,
        problem: ReliabilityProblem,
        budget: EvaluationBudget,
        n: int,
        scrambles: int | None = None,
    ) -> ReliabilityResult:
        start = perf_counter()
        _check_problem(problem)
        qmc = scrambles is not None
        repeats = scrambles or 1
        total = n * repeats
        evaluator = Evaluator(problem, budget=budget)
        diagnostics: _Diagnostics = {
            "requested_points": total,
            "batch_size": self.batch_size,
            "input_dtype": str(self.dtype),
            "confidence_level": self.confidence_level,
        }
        if qmc:
            diagnostics.update(n_scrambles=repeats, points_per_scramble=n)

        def result(
            status: Literal["success", "failed", "budget_exhausted"], pf: float | None = None
        ) -> ReliabilityResult:
            return ReliabilityResult(
                estimator="scrambled_sobol" if qmc else "monte_carlo",
                pf=None if pf is None else torch.tensor(pf, dtype=torch.float64, device="cpu"),
                uncertainty="Randomized integration" if qmc else "Bernoulli sampling",
                assumptions=(
                    "Independent scrambles, bounded replicate means"
                    if qmc
                    else "IID Bernoulli trials"
                )
                + ", deterministic scalar g(X) <= 0, fixed sample size",
                stats=evaluator.stats,
                wall_time_seconds=perf_counter() - start,
                status=status,
                converged=None,
                seed=self.seed,
                diagnostics=diagnostics,
            )

        # Validate the complete fixed design against the same caps as the evaluator.
        try:
            calls = repeats * ((n + self.batch_size - 1) // self.batch_size)
            EvaluationStats(budget=budget, n_true=total, true_calls=calls)
        except BudgetExceeded as exc:
            diagnostics["error"] = str(exc)
            return result("budget_exhausted")

        try:
            if qmc:
                seeds = random.Random(self.seed).sample(range(2**32), repeats)
                diagnostics["scramble_seeds"] = torch.tensor(seeds, dtype=torch.long, device="cpu")
                counts = [
                    _count_failures(
                        evaluator,
                        n,
                        self.batch_size,
                        self.dtype,
                        SobolEngine(problem.dimension, scramble=True, seed=seed),
                    )
                    for seed in seeds
                ]
                failures = sum(counts)
                diagnostics.update(_qmc_diagnostics(counts, n, self.confidence_level))
            else:
                generator = torch.Generator(device="cpu").manual_seed(self.seed)
                failures = _count_failures(evaluator, n, self.batch_size, self.dtype, generator)
                diagnostics.update(_mc_diagnostics(failures, n, self.confidence_level))
        except Exception as exc:
            diagnostics["error"] = f"{type(exc).__name__}: {exc}"
            return result("failed")
        diagnostics["n_failures"] = failures
        return result("success", failures / total)


@dataclass(frozen=True, kw_only=True)
class MonteCarlo(_Sampling):
    """IID Monte Carlo on CPU with Wilson or one-sided exact boundary intervals."""

    n_samples: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.n_samples) is not int or self.n_samples < 2:
            raise ValueError("n_samples must be an integer >= 2.")

    def run(
        self, problem: ReliabilityProblem, *, budget: EvaluationBudget = _UNLIMITED
    ) -> ReliabilityResult:
        """Estimate P(g(X) <= 0) with exactly n_samples true evaluations on success."""
        return self._run(problem, budget, self.n_samples)


@dataclass(frozen=True, kw_only=True)
class SobolQMC(_Sampling):
    """Randomized Sobol integration on CPU with independent scrambled replicates."""

    points_per_scramble: int
    n_scrambles: int

    def __post_init__(self) -> None:
        super().__post_init__()
        n = self.points_per_scramble
        if type(n) is not int or n < 2 or n & (n - 1) or n > 2**SobolEngine.MAXBIT:
            raise ValueError("points_per_scramble must be a power of two in [2, 2**30].")
        if type(self.n_scrambles) is not int or not 2 <= self.n_scrambles <= 2**32:
            raise ValueError("n_scrambles must be an integer in [2, 2**32].")

    def run(
        self, problem: ReliabilityProblem, *, budget: EvaluationBudget = _UNLIMITED
    ) -> ReliabilityResult:
        """Estimate P(g(X) <= 0) using n_scrambles * points_per_scramble points."""
        if problem.dimension > SobolEngine.MAXDIM:
            raise ValueError("Problem dimension exceeds the Sobol engine limit.")
        return self._run(problem, budget, self.points_per_scramble, self.n_scrambles)
