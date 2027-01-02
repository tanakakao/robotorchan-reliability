"""IID integration of latent GP failure probabilities."""

import math
from dataclasses import dataclass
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
from ..surrogate import BoTorchSurrogate, GaussianPrediction
from ..surrogate.gaussian import _check_paths
from .sampling import _UNLIMITED, _check_problem, _Diagnostics, _normal_points, _SamplingOptions


def _path_cdf_error(n_paths: int, level: float) -> float:
    """Two-sided Dvoretzky-Kiefer-Wolfowitz bound for IID joint paths."""
    return math.sqrt(math.log(2 / (1 - level)) / (2 * n_paths))


def _path_diagnostics(paths: Tensor, level: float) -> _Diagnostics:
    fractions = failure_mask(paths).double().mean(dim=-1)
    ordered = fractions.sort().values
    n = len(ordered)
    tail = (1 - level) / 2
    error = _path_cdf_error(n, level)

    def central(excluded: float) -> Tensor:
        # Discrete fractions have atoms. Keep at least the requested mass
        # without interpolating between unattainable failure counts.
        k = math.floor(n * excluded)
        return torch.stack((ordered[k], ordered[n - 1 - k]))

    info: _Diagnostics = dict(
        joint_pf_samples=fractions,
        epistemic_interval=central(tail),
        epistemic_outer_interval=central(tail - error)
        if tail > error
        else paths.new_tensor([0.0, 1.0]),
        path_cdf_error_bound=error,
        path_mean=fractions.mean(),
    )
    if n > 1:
        sd = fractions.std()
        info.update(epistemic_standard_deviation=sd, path_mean_standard_error=sd / math.sqrt(n))
    if tail <= error:
        info["path_warning"] = "Too few paths to resolve both tails with the CDF bound."
    return info


def _validation_size(problem: ReliabilityProblem, validation_points: Tensor | None) -> int:
    _check_problem(problem)
    if problem.design is not None:
        raise ValueError("Use a fixed-design scalar problem with design bound before GP training.")
    n_valid = 0
    if validation_points is not None:
        problem._validate_points(validation_points)
        if (
            validation_points.ndim != 2
            or validation_points.dtype != torch.float64
            or validation_points.device.type != "cpu"
        ):
            raise ValueError("Supply physical validation points [m,d] on CPU in float64.")
        n_valid = len(validation_points)
    return n_valid


@dataclass(frozen=True, kw_only=True)
class GPFailureProbability(_SamplingOptions):
    """Integrate a fixed latent GP over IID inputs, optionally drawing joint paths.

    Joint sampling requires one batch and a separate path_seed. By default
    there are no true evaluations. Supplying physical validation points
    explicitly requests both true and surrogate evaluations at those points.
    """

    n_samples: int
    n_paths: int = 0
    path_seed: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if type(self.n_samples) is not int or self.n_samples < 2:
            raise ValueError("n_samples must be an integer >= 2.")
        _check_paths(self.n_paths, self.path_seed)
        if self.n_paths and self.n_samples > self.batch_size:
            raise ValueError("Joint paths require all integration points in one batch.")
        if self.path_seed == self.seed:
            raise ValueError("Use distinct input and path seeds.")

    def run(
        self,
        problem: ReliabilityProblem,
        *,
        surrogate: BoTorchSurrogate,
        budget: EvaluationBudget = _UNLIMITED,
        validation_points: Tensor | None = None,
    ) -> ReliabilityResult:
        """Estimate posterior mean failure probability and optionally score held-out margins."""
        start = perf_counter()
        n_valid = _validation_size(problem, validation_points)
        if not isinstance(surrogate, BoTorchSurrogate):
            raise TypeError("Expected a BoTorchSurrogate.")

        info: _Diagnostics = dict(
            n_samples=self.n_samples,
            n_paths=self.n_paths,
            n_validation=n_valid,
            confidence_level=self.confidence_level,
            batch_size=self.batch_size,
            model=type(surrogate.model).__name__,
            input_dtype="torch.float64",
        )
        if self.path_seed is not None:
            info["path_seed"] = self.path_seed

        # Return a scalar margin to Evaluator while retaining the same call's
        # uncertainty and paths. Never query the posterior twice for one charge.
        predictions: list[GaussianPrediction] = []
        validating = validation_points is not None

        def predict(x: Tensor) -> Tensor:
            prediction = (
                surrogate.predict(x)
                if validating
                else surrogate.predict(x, n_paths=self.n_paths, path_seed=self.path_seed)
            )
            predictions.append(prediction)
            return prediction.mean

        ev = Evaluator(problem, budget=budget, surrogate=predict)
        status: Literal["success", "failed", "budget_exhausted"] = "success"
        pf = None
        try:
            valid_calls = math.ceil(n_valid / self.batch_size)
            EvaluationStats(
                budget=budget,
                n_true=n_valid,
                n_surrogate=self.n_samples + n_valid,
                true_calls=valid_calls,
                surrogate_calls=valid_calls + math.ceil(self.n_samples / self.batch_size),
            )
            if validation_points is not None:
                # Score a separate physical design without drawing validation paths.
                observed = []
                for batch in validation_points.split(self.batch_size):
                    ev.evaluate(batch, source="surrogate")
                    observed.append(ev.evaluate(batch))
                held_out = GaussianPrediction(
                    torch.cat([p.mean for p in predictions]),
                    torch.cat([p.variance for p in predictions]),
                )
                scores = held_out.calibration(torch.cat(observed), level=self.confidence_level)
                info.update({f"validation_{key}": value for key, value in scores.items()})
                predictions.clear()
                validating = False
            generator = torch.Generator(device="cpu").manual_seed(self.seed)
            for offset in range(0, self.n_samples, self.batch_size):
                size = min(self.batch_size, self.n_samples - offset)
                u = _normal_points(size, problem.dimension, generator)
                ev.evaluate(u, space="standard", source="surrogate")
            log_probs = torch.cat([p.log_failure_probability for p in predictions])
            info["log_pf"] = torch.logsumexp(log_probs, 0) - math.log(self.n_samples)
            probabilities = log_probs.exp()
            mean = torch.cat([p.mean for p in predictions])
            estimate = probabilities.mean()
            info["plugin_pf"] = failure_mask(mean).double().mean()
            # Scale first so squaring small but representable tails cannot erase variation.
            scale = probabilities.max()
            if scale > 0:
                se = (probabilities / scale).std() / math.sqrt(self.n_samples) * scale
            else:
                se = scale
            info["integration_standard_error"] = se
            radius = math.sqrt(math.log(2 / (1 - self.confidence_level)) / (2 * self.n_samples))
            info["integration_interval"] = torch.stack(
                ((estimate - radius).clamp_min(0), (estimate + radius).clamp_max(1))
            )
            info["interval_method"] = "iid_hoeffding"
            if estimate == 0:
                info["warning"] = (
                    "Zero represented GP estimate. Inspect log_pf and the integration upper bound."
                )
            elif (probabilities == probabilities[0]).all():
                info["warning"] = (
                    "Constant pointwise probabilities. Integration error is unresolved."
                )
            paths = predictions[0].samples
            if paths is not None:
                info.update(_path_diagnostics(paths, self.confidence_level))
            pf = estimate
        except BudgetExceeded as exc:
            status = "budget_exhausted"
            info["error"] = str(exc)
        except Exception as exc:
            status = "failed"
            info["error"] = f"{type(exc).__name__}: {exc}"
        return ReliabilityResult(
            estimator="gp_posterior_mean",
            pf=pf,
            seed=self.seed,
            uncertainty=(
                "Finite-grid latent GP credible interval and separate IID integration error, "
                "excludes surrogate bias"
                if self.n_paths
                else "IID integration error given a fixed latent GP, excludes surrogate bias"
            ),
            assumptions="Scalar Gaussian latent margin, g(X) <= 0, IID standard normal inputs",
            status=status,
            converged=None,
            stats=ev.stats,
            wall_time_seconds=perf_counter() - start,
            diagnostics=info,
        )
