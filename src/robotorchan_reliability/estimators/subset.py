"""Adaptive subset simulation with Gaussian-reversible conditional chains."""

import math
import random
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import torch
from torch import Tensor

from ..core import (
    BudgetExceeded,
    EvaluationBudget,
    Evaluator,
    ReliabilityProblem,
    ReliabilityResult,
    failure_mask,
)
from .sampling import (
    _UNLIMITED,
    _check_problem,
    _Diagnostics,
    _normal_points,
    _replicate_diagnostics,
    _SamplingOptions,
)


class _Stalled(Exception):
    """A nested simulation could not reach the failure event."""


@dataclass(frozen=True)
class _Level:
    replicate: int
    threshold: float
    n_selected: int
    n_chains: int
    accepted: int
    stuck_chains: int


@dataclass(frozen=True, kw_only=True)
class SubsetSimulation(_SamplingOptions):
    """Estimate failure probability by independent adaptive subset simulations.

    Each replicate starts with n_samples IID standard normal points. At least
    min_chains points seed each new population, including ties. The proposal
    scale is the innovation standard deviation of the Gaussian pCN kernel.
    max_levels includes the initial population. CPU float64 only.
    """

    n_samples: int
    min_chains: int
    n_replicates: int = 8
    proposal_scale: float = 0.5
    max_levels: int = 20

    def __post_init__(self) -> None:
        super().__post_init__()
        for name, minimum in (
            ("n_samples", 3),
            ("min_chains", 2),
            ("n_replicates", 2),
            ("max_levels", 1),
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if self.min_chains >= self.n_samples:
            raise ValueError("min_chains must be smaller than n_samples.")
        if self.n_replicates > 2**32:
            raise ValueError("Too many independent replicate seeds.")
        if type(self.proposal_scale) is not float or not 0 < self.proposal_scale <= 1:
            raise ValueError("proposal_scale must be a float in (0, 1].")
        if 1 - self.proposal_scale**2 == 1:
            raise ValueError("proposal_scale is too small to resolve the Gaussian contraction.")

    def run(
        self, problem: ReliabilityProblem, *, budget: EvaluationBudget = _UNLIMITED
    ) -> ReliabilityResult:
        """Average completed products, charging all replicates to one evaluation budget."""
        start = perf_counter()
        _check_problem(problem)
        ev = Evaluator(problem, budget=budget)
        seeds = random.Random(self.seed).sample(range(2**32), self.n_replicates)
        info: _Diagnostics = dict(
            n_samples=self.n_samples,
            min_chains=self.min_chains,
            n_replicates=self.n_replicates,
            proposal_scale=self.proposal_scale,
            max_levels=self.max_levels,
            batch_size=self.batch_size,
            confidence_level=self.confidence_level,
            input_dtype="torch.float64",
            replicate_seeds=torch.tensor(seeds, dtype=torch.long, device="cpu"),
        )
        levels: list[_Level] = []
        products: list[float] = []
        status: Literal["success", "not_converged", "budget_exhausted", "failed"] = "success"
        pf = None
        try:
            for index, seed in enumerate(seeds):
                generator = torch.Generator(device="cpu").manual_seed(seed)
                products.append(self._replicate(ev, generator, index, levels))
            estimates = torch.tensor(products, dtype=torch.float64, device="cpu")
            info.update(_replicate_diagnostics(estimates, self.confidence_level))
            if min(products) != max(products) and info["standard_error"] == 0:
                raise FloatingPointError("Replicate standard error underflowed.")
            pf = estimates.mean()
        except (BudgetExceeded, _Stalled) as exc:
            status = "budget_exhausted" if isinstance(exc, BudgetExceeded) else "not_converged"
            info["error"] = str(exc)
        except Exception as exc:
            status = "failed"
            info["error"] = f"{type(exc).__name__}: {exc}"
        info["completed_replicates"] = len(products)
        # Replicates can reach the event at different depths. Store aligned level columns.
        columns = {
            name: torch.tensor(
                [getattr(row, name) for row in levels],
                dtype=torch.float64 if name == "threshold" else torch.long,
                device="cpu",
            )
            for name in (
                "replicate",
                "threshold",
                "n_selected",
                "n_chains",
                "accepted",
                "stuck_chains",
            )
        }
        info.update(columns)
        info["conditional_probability"] = columns["n_selected"].double() / self.n_samples
        conditional = columns["n_chains"] > 0
        info["acceptance_rates"] = columns["accepted"][conditional].double() / (
            self.n_samples - columns["n_chains"][conditional]
        )
        return ReliabilityResult(
            estimator="subset_simulation",
            pf=pf,
            assumptions="Deterministic scalar g(X) <= 0, nested thresholds, sufficient pCN mixing",
            uncertainty="Independent replicate sampling error, excludes adaptive estimator bias",
            stats=ev.stats,
            wall_time_seconds=perf_counter() - start,
            status=status,
            converged=status == "success",
            seed=self.seed,
            diagnostics=info,
        )

    def _evaluate(self, ev: Evaluator, points: Tensor) -> Tensor:
        return torch.cat(
            [ev.evaluate(batch, space="standard") for batch in points.split(self.batch_size)]
        )

    def _replicate(
        self, ev: Evaluator, generator: torch.Generator, index: int, levels: list[_Level]
    ) -> float:
        points = _normal_points(self.n_samples, ev.problem.dimension, generator)
        margins = self._evaluate(ev, points)
        previous = math.inf
        product = 1.0
        chains = accepted = stuck = 0
        for depth in range(self.max_levels):
            # Include every boundary tie, also repeated states from rejections.
            threshold = max(0.0, margins.kthvalue(self.min_chains).values.item())
            selected = failure_mask(margins) if threshold == 0 else margins <= threshold
            count = int(selected.sum())
            levels.append(_Level(index, threshold, count, chains, accepted, stuck))
            if chains and accepted == 0:
                raise _Stalled(f"Replicate {index}: no accepted conditional proposals.")
            if threshold >= previous or (threshold > 0 and count == self.n_samples):
                raise _Stalled(f"Replicate {index}: no progress at threshold {threshold}.")
            product *= count / self.n_samples
            if product == 0:
                raise FloatingPointError("Subset probability product underflowed.")
            if threshold == 0:
                return product
            if depth + 1 == self.max_levels:
                break
            previous = threshold
            chains = count
            points, margins, accepted, stuck = self._conditional(
                ev, generator, points[selected], margins[selected], threshold
            )
        raise _Stalled(f"Replicate {index}: max_levels reached before failure threshold.")

    def _conditional(
        self,
        ev: Evaluator,
        generator: torch.Generator,
        seeds: Tensor,
        values: Tensor,
        threshold: float,
    ) -> tuple[Tensor, Tensor, int, int]:
        """Run chains in parallel, keeping the current state after every rejection."""
        n = len(seeds)
        # A random permutation assigns the extra steps when n does not divide N.
        order = torch.randperm(n, generator=generator, device="cpu")
        x, g = seeds[order], values[order]
        points, margins = [x], [g]
        moved = torch.zeros(n, dtype=torch.bool, device="cpu")
        accepted = 0
        rho = math.sqrt(1 - self.proposal_scale**2)
        for start in range(n, self.n_samples, n):
            size = min(n, self.n_samples - start)
            z = _normal_points(size, ev.problem.dimension, generator)
            proposal = rho * x[:size] + self.proposal_scale * z
            candidate = self._evaluate(ev, proposal)
            take = candidate <= threshold
            x = torch.where(take[:, None], proposal, x[:size])
            g = torch.where(take, candidate, g[:size])
            points.append(x)
            margins.append(g)
            moved[:size] |= take
            accepted += int(take.sum())
        attempted = min(n, self.n_samples - n)
        return torch.cat(points), torch.cat(margins), accepted, int((~moved[:attempted]).sum())
