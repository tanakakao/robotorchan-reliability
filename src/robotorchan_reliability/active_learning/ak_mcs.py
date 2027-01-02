"""Budgeted adaptive Kriging with an independent final integration design."""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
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
)
from ..estimators.gp import GPFailureProbability, _validation_size
from ..estimators.sampling import _UNLIMITED, _Diagnostics
from ..surrogate import BoTorchSurrogate, GaussianPrediction
from .criteria import _check_noise, expected_feasibility, stepwise_uncertainty_reduction, u_function
from .stopping import BayesianStopping


def _combined(a: EvaluationStats, b: EvaluationStats) -> EvaluationStats:
    return replace(
        a,
        n_true=a.n_true + b.n_true,
        n_surrogate=a.n_surrogate + b.n_surrogate,
        true_calls=a.true_calls + b.true_calls,
        surrogate_calls=a.surrogate_calls + b.surrogate_calls,
        failed_calls=a.failed_calls + b.failed_calls,
    )


class _PoolExhausted(Exception):
    """The candidate pool cannot supply another admissible batch."""


def _separated(points: Tensor, previous: Tensor, distance: float) -> Tensor:
    # Matrix-multiplication distances can be positive for identical rows.
    distances = torch.cdist(points, previous, compute_mode="donot_use_mm_for_euclid_dist")
    return (distances > distance).all(dim=1)


def _select(
    candidates: Tensor, eligible: Tensor, utility: Tensor, size: int, distance: float
) -> Tensor:
    indices = []
    for _ in range(size):
        if not eligible.any():
            raise _PoolExhausted("Insufficient distinct uncertain candidates for the next batch.")
        index = utility.masked_fill(~eligible, -math.inf).argmax()
        indices.append(index)
        eligible = eligible & _separated(candidates, candidates[index].unsqueeze(0), distance)
    return torch.stack(indices)


@dataclass(frozen=True, kw_only=True)
class AKMCS:
    """Refit a scalar GP after each batch from a fixed physical candidate pool.

    fit(X, Y) receives all evaluated inputs [n,d] and margins [n,1]. Return
    an eval-mode BoTorchSurrogate. Supply independent final integration seeds.
    """

    integration: GPFailureProbability
    n_additions: int
    criterion: Literal["u", "eff", "sur"] = "u"
    batch_size: int = 1
    min_distance: float = 0.0
    bandwidth: float = 2.0
    stopping: BayesianStopping | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.integration, GPFailureProbability):
            raise TypeError("Expected a GPFailureProbability integration design.")
        if self.criterion not in ("u", "eff", "sur"):
            raise ValueError("criterion must be 'u', 'eff' or 'sur'.")
        for name in ("batch_size", "n_additions"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if (
            type(self.min_distance) not in (int, float)
            or not math.isfinite(self.min_distance)
            or self.min_distance < 0
        ):
            raise ValueError("min_distance must be finite and nonnegative.")
        if (
            type(self.bandwidth) not in (int, float)
            or not math.isfinite(self.bandwidth)
            or self.bandwidth <= 0
        ):
            raise ValueError("bandwidth must be positive and finite.")
        if self.criterion != "eff" and self.bandwidth != 2.0:
            raise ValueError("bandwidth is only used by EFF.")

        if self.stopping is not None:
            if not isinstance(self.stopping, BayesianStopping):
                raise TypeError("Expected a BayesianStopping rule.")
            if self.stopping.patience > math.ceil(self.n_additions / self.batch_size) + 1:
                raise ValueError("Too few planned fits for stopping patience.")
            monitor = self.stopping.monitor
            if {monitor.seed, monitor.path_seed} & {
                self.integration.seed,
                self.integration.path_seed,
            }:
                raise ValueError("Use independent monitor and final integration seeds.")

    def run(
        self,
        problem: ReliabilityProblem,
        *,
        initial_points: Tensor,
        candidates: Tensor,
        fit: Callable[[Tensor, Tensor], BoTorchSurrogate],
        budget: EvaluationBudget = _UNLIMITED,
        observation_variance: Tensor | None = None,
        validation_points: Tensor | None = None,
    ) -> ReliabilityResult:
        """Evaluate the initial design and acquisitions, then integrate the final latent GP."""
        start = perf_counter()
        n_valid = _validation_size(problem, validation_points)
        for points in (initial_points, candidates):
            problem._validate_points(points)
            if points.ndim != 2 or points.device.type != "cpu" or points.dtype != torch.double:
                raise ValueError("Supply CPU float64 physical points [n,d].")
        if len(torch.unique(initial_points, dim=0)) != len(initial_points):
            raise ValueError("Repeated initial points.")
        if not callable(fit):
            raise TypeError("fit must be callable.")
        if observation_variance is not None:
            if self.criterion != "sur":
                raise ValueError("observation_variance is only used by SUR.")
            _check_noise(observation_variance, candidates)
        if (
            validation_points is not None
            and not _separated(
                validation_points, torch.cat((initial_points, candidates)), 0.0
            ).all()
        ):
            raise ValueError("Validation points must be held out from the initial design and pool.")

        rounds = math.ceil(self.n_additions / self.batch_size)
        details: _Diagnostics = dict(
            criterion=self.criterion,
            n_additions=self.n_additions,
            acquisition_batch_size=self.batch_size,
            n_candidates=len(candidates),
            min_distance=self.min_distance,
            n_initial=len(initial_points),
        )
        if self.criterion == "eff":
            details["bandwidth"] = self.bandwidth
        if self.criterion == "sur":
            details["observation_variance"] = (
                0.0 if observation_variance is None else observation_variance
            )
        rule = self.stopping
        monitor_size = 0
        if rule is not None:
            monitor = rule.monitor
            monitor_size = monitor.n_samples
            details.update(
                monitor_seed=monitor.seed,
                monitor_path_seed=monitor.path_seed,
                monitor_n_samples=monitor_size,
                monitor_n_paths=monitor.n_paths,
                monitor_confidence_level=monitor.confidence_level,
                max_epistemic_radius=rule.max_epistemic_radius,
                max_integration_se=rule.max_integration_se,
                max_change=rule.max_change,
                patience=rule.patience,
            )
        means: list[Tensor] = []
        intervals: list[Tensor] = []
        errors: list[Tensor] = []
        stopped = False
        monitor_stats = EvaluationStats(budget=budget)
        chosen: list[Tensor] = []
        scores: list[Tensor] = []
        fit_time = 0.0
        rounds_completed = 0
        x = initial_points
        y = None
        prediction: GaussianPrediction

        def predict(points: Tensor) -> Tensor:
            nonlocal prediction
            prediction = surrogate.predict(points, include_covariance=self.criterion == "sur")
            return prediction.mean

        ev = Evaluator(problem, budget=budget, surrogate=predict)
        final = None
        try:
            # Reserve the worst case including the initial and last monitoring
            # looks. Only charge points actually dispatched.
            EvaluationStats(
                budget=budget,
                n_true=len(x) + self.n_additions + n_valid,
                n_surrogate=rounds * len(candidates)
                + self.integration.n_samples
                + n_valid
                + (rounds + 1) * monitor_size,
                true_calls=1 + rounds + int(n_valid > 0),
                surrogate_calls=rounds + 1,
            )
            y = ev.evaluate(x)
            for step in range(rounds + 1):
                before = perf_counter()
                try:
                    surrogate = fit(x, y[:, None])
                finally:
                    fit_time += perf_counter() - before
                if not isinstance(surrogate, BoTorchSurrogate):
                    raise TypeError("fit must return a BoTorchSurrogate.")
                if rule is not None:
                    check = rule.monitor.run(problem, surrogate=surrogate, budget=budget)
                    monitor_stats = _combined(monitor_stats, check.stats)
                    if check.pf is None:
                        raise RuntimeError(f"Monitor failed: {check.diagnostics['error']}")
                    means.append(check.pf)
                    intervals.append(check.diagnostics["epistemic_outer_interval"])
                    errors.append(check.diagnostics["integration_standard_error"])
                    stopped = rule._satisfied(
                        torch.stack(means), torch.stack(intervals), torch.stack(errors)
                    )
                if stopped or step == rounds:
                    break
                ev.evaluate(candidates, source="surrogate")
                if self.criterion == "u":
                    score = u_function(prediction)
                elif self.criterion == "eff":
                    score = expected_feasibility(prediction, bandwidth=self.bandwidth, log=True)
                else:
                    score = stepwise_uncertainty_reduction(
                        prediction, observation_variance=observation_variance, log=True
                    )
                eligible = _separated(candidates, x, self.min_distance) & (prediction.variance > 0)
                size = min(self.batch_size, self.n_additions - step * self.batch_size)
                ids = _select(
                    candidates,
                    eligible,
                    -score if self.criterion == "u" else score,
                    size,
                    self.min_distance,
                )
                new = candidates[ids]
                margins = ev.evaluate(new)
                x = torch.cat((x, new))
                y = torch.cat((y, margins))
                chosen.append(ids)
                scores.append(score[ids])
                rounds_completed += 1

            final = self.integration.run(
                problem, surrogate=surrogate, budget=budget, validation_points=validation_points
            )
        except (BudgetExceeded, _PoolExhausted) as exc:
            status = "budget_exhausted" if isinstance(exc, BudgetExceeded) else "not_converged"
            details["error"] = str(exc)
        except Exception as exc:
            status = "failed"
            details["error"] = f"{type(exc).__name__}: {exc}"

        details.update(rounds_completed=rounds_completed, fit_seconds=fit_time)
        if y is not None:
            details.update(training_points=x, training_margins=y)
        if chosen:
            values = torch.cat(scores)
            if self.criterion != "u":
                details["selected_log_scores"] = values
                values = values.exp()
                if (values == 0).any():
                    details["selection_warning"] = (
                        "Gain underflow in physical units. See selected_log_scores."
                    )
            details.update(selected_indices=torch.cat(chosen), selected_scores=values)
        stats = _combined(ev.stats, monitor_stats)
        if means:
            details.update(
                monitor_pf=torch.stack(means),
                monitor_outer_intervals=torch.stack(intervals),
                monitor_integration_se=torch.stack(errors),
            )
        pf = None
        if final is not None:
            stats = _combined(stats, final.stats)
            status = final.status
            details.update(final.diagnostics)
            pf = final.pf
            if rule is not None and pf is not None and not stopped:
                # Keep an independent diagnostic at the cap for comparison,
                # without publishing a nonconverged estimate as a success.
                status = "not_converged"
                details["final_gp_mean"] = pf
                details["error"] = "Stopping criteria unmet at the acquisition limit."
                pf = None
        return ReliabilityResult(
            estimator="ak_mcs",
            pf=pf,
            status=status,
            converged=(True if rule is not None else None) if status == "success" else False,
            stats=stats,
            seed=self.integration.seed,
            wall_time_seconds=perf_counter() - start,
            diagnostics=details,
            assumptions="Fixed pool, deterministic scalar g <= 0, independent final inputs",
            uncertainty=final.uncertainty if final is not None else "GP integration incomplete",
        )
