"""First- and second-order local reliability approximations in normal space."""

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
)

_UNLIMITED = EvaluationBudget()
_Diagnostics = dict[str, str | int | float | Tensor]


class _NotConverged(RuntimeError):
    """The search did not identify a unique regular design point."""


@dataclass(frozen=True, kw_only=True)
class FORM:
    """Find a design point with HLRF or merit-function backtracking (ihlrf).

    Tolerance bounds both the linearized distance to the boundary and the
    scaled tangential residual. Iteration limits apply to each starting point.
    """

    method: Literal["hlrf", "ihlrf"] = "ihlrf"
    tolerance: float = 1e-7
    max_iterations: int = 80
    max_backtracks: int = 20
    dtype: torch.dtype = torch.float64

    def __post_init__(self) -> None:
        if self.method not in ("hlrf", "ihlrf"):
            raise ValueError("method must be 'hlrf' or 'ihlrf'.")
        if type(self.tolerance) is not float or not 0 < self.tolerance < 1:
            raise ValueError("tolerance must be a float in (0, 1).")
        if type(self.max_iterations) is not int or self.max_iterations < 1:
            raise ValueError("max_iterations must be a positive integer.")
        if type(self.max_backtracks) is not int or self.max_backtracks < 0:
            raise ValueError("max_backtracks must be a nonnegative integer.")
        if self.dtype not in (torch.float32, torch.float64):
            raise TypeError("dtype must be float32 or float64.")

    def run(
        self,
        problem: ReliabilityProblem,
        *,
        starts: Tensor | None = None,
        budget: EvaluationBudget = _UNLIMITED,
    ) -> ReliabilityResult:
        """Approximate P(g <= 0) from the origin or explicit standard starts [s, d]."""
        return _run(problem, self, starts, budget, second_order=False)


@dataclass(frozen=True, kw_only=True)
class SORM:
    """Experimental Breitung correction for a smooth isolated safe-origin design."""

    form: FORM = FORM()

    def __post_init__(self) -> None:
        if not isinstance(self.form, FORM):
            raise TypeError("form must be a FORM solver.")

    def run(
        self,
        problem: ReliabilityProblem,
        *,
        starts: Tensor | None = None,
        budget: EvaluationBudget = _UNLIMITED,
    ) -> ReliabilityResult:
        """Run one FORM search and use its derivative graph for principal curvatures."""
        return _run(problem, self.form, starts, budget, second_order=True)


@dataclass(frozen=True, eq=False)
class _Point:
    u: Tensor
    margin: Tensor
    gradient: Tensor
    iterations: int
    backtracks: int
    residual: Tensor
    stationarity: Tensor


def _gradient(g: Tensor, u: Tensor) -> Tensor:
    if not g.requires_grad:
        raise ValueError("The margin has no autograd graph.")
    grad = torch.autograd.grad(g, u, create_graph=True, allow_unused=True)[0]
    if grad is None:
        raise ValueError("The margin is disconnected from standard coordinates.")
    if not torch.isfinite(grad).all():
        raise FloatingPointError("Non-finite standard-space gradient.")
    return grad


def _search(ev: Evaluator, options: FORM, u: Tensor, g: Tensor, info: _Diagnostics) -> _Point:
    backtracks = 0
    for iteration in range(options.max_iterations + 1):
        info.update(iterations=iteration, backtracks=backtracks, margin=g)
        info.pop("residual", None)
        info.pop("stationarity", None)
        grad = _gradient(g, u)
        scale = grad.norm()
        if not torch.isfinite(scale) or scale <= 0:
            raise _NotConverged("Zero or unrepresentable gradient norm.")
        normal = grad / scale
        along = u @ normal
        tangent = u - along * normal
        residual = g.abs() / scale
        stationarity = tangent.norm() / (1 + u.norm())
        info.update(residual=residual, stationarity=stationarity)
        # A nonzero origin margin still needs a step to resolve the signed direction.
        if (
            residual <= options.tolerance
            and stationarity <= options.tolerance
            and (g == 0 or u.norm() > 0)
        ):
            return _Point(u, g, grad, iteration, backtracks, residual, stationarity)
        if iteration == options.max_iterations:
            break

        # Project the origin onto the current linearized limit-state plane.
        target = (along - g / scale) * normal
        if options.method == "hlrf":
            u = target
            g = ev.evaluate(u, space="standard")
            continue

        direction = target - u
        # Hold the penalty fixed during this search. It dominates |u dot normal|.
        penalty = (1 + torch.maximum(u.norm(), target.norm())) / scale
        merit = 0.5 * (u @ u) + penalty * g.abs()
        slope = u @ direction - penalty * g.abs()
        if not torch.isfinite(merit + slope) or slope >= 0:
            raise _NotConverged("No finite merit descent direction.")
        for reduction in range(options.max_backtracks + 1):
            step = 0.5**reduction
            trial = u + step * direction
            value = ev.evaluate(trial, space="standard")
            trial_merit = 0.5 * (trial @ trial) + penalty * value.abs()
            if trial_merit <= merit + 1e-4 * step * slope:
                u, g = trial, value
                break
            backtracks += 1
            info["backtracks"] = backtracks
        else:
            raise _NotConverged("Armijo backtracking exhausted.")
    raise _NotConverged("Iteration limit reached.")


def _breitung(point: _Point, beta: Tensor, log_pf: Tensor, info: _Diagnostics) -> Tensor:
    if beta <= 0:
        raise ValueError("Breitung requires a safe origin and positive FORM index.")
    u, grad = point.u, point.gradient
    rows = []
    for component in grad.unbind():
        row = None
        if component.requires_grad:
            row = torch.autograd.grad(component, u, create_graph=True, allow_unused=True)[0]
        # A derivative constant in u has an identically zero second derivative.
        rows.append(torch.zeros_like(u) if row is None else row)
    hessian = torch.stack(rows)
    if not torch.isfinite(hessian).all():
        raise FloatingPointError("Non-finite standard-space Hessian.")

    # A Householder reflection sends the unit gradient to +/- e1. The other
    # columns are an orthonormal tangent basis, including for axis-aligned normals.
    eye = torch.eye(u.numel(), dtype=u.dtype, device=u.device)
    normal = grad / grad.norm()
    v = normal + eye[:, 0] if normal[0] >= 0 else normal - eye[:, 0]
    tangent = (eye - 2 * torch.outer(v, v) / (v @ v))[:, 1:]
    projected = tangent.mT @ hessian @ tangent / grad.norm()
    curvatures = torch.linalg.eigvalsh((projected + projected.mT) / 2)
    factors = 1 + beta * curvatures
    info.update(hessian=hessian, principal_curvatures=curvatures, breitung_factors=factors)
    if not torch.isfinite(factors).all() or (factors <= 8 * torch.finfo(u.dtype).eps).any():
        raise ValueError("Breitung factors must be finite and bounded away from zero.")
    corrected = log_pf - 0.5 * torch.log1p(beta * curvatures).sum()
    if not torch.isfinite(corrected) or corrected > 0:
        raise ValueError("Breitung approximation outside probability range.")
    return corrected


def _solve(
    ev: Evaluator, options: FORM, starts: Tensor | None, second_order: bool, info: _Diagnostics
) -> Tensor:
    origin = torch.zeros(
        ev.problem.dimension, dtype=options.dtype, device="cpu", requires_grad=True
    )
    g0 = ev.evaluate(origin, space="standard")
    info["origin_margin"] = g0
    if starts is None:
        candidates = [_search(ev, options, origin, g0, info)]
    else:
        candidates = []
        for i, start in enumerate(starts.unbind()):
            info["start_index"] = i
            u = start.clone().requires_grad_(True)
            candidates.append(_search(ev, options, u, ev.evaluate(u, space="standard"), info))

    points = torch.stack([p.u for p in candidates])
    distances = points.norm(dim=-1)
    best = int(distances.argmin())
    point = candidates[best]
    u, grad = point.u, point.gradient
    distance = distances[best]
    info.update(
        candidate_points=points,
        candidate_distances=distances,
        start_index=best,
        design_point=u,
        distance=distance,
        gradient=grad,
        margin=point.margin,
        residual=point.residual,
        stationarity=point.stationarity,
        iterations=point.iterations,
        backtracks=point.backtracks,
    )
    threshold = options.tolerance * (1 + distance)
    distinct = (points - u).norm(dim=-1) > 10 * threshold
    if ((distances - distance <= threshold) & distinct).any():
        raise _NotConverged("Distinct equally near design points require multiple-region analysis.")
    if distinct.any():
        info["warning"] = "Multiple stationary points found. Only the nearest is used."
    if (g0 == 0 and distance > options.tolerance) or (g0 != 0 and g0.sign() * (u @ grad) >= 0):
        raise _NotConverged("Boundary orientation is inconsistent with the origin margin.")
    beta = g0.sign() * distance if g0 != 0 else g0 / grad.norm()
    log_pf = torch.special.log_ndtr(-beta)
    if not torch.isfinite(log_pf):
        raise FloatingPointError("Non-finite FORM log probability.")
    info.update(form_beta=beta, form_log_pf=log_pf)
    if second_order:
        log_pf = _breitung(point, beta, log_pf, info)
    info["log_pf"] = log_pf
    return log_pf.exp()


def _run(
    problem: ReliabilityProblem,
    options: FORM,
    starts: Tensor | None,
    budget: EvaluationBudget,
    *,
    second_order: bool,
) -> ReliabilityResult:
    start = perf_counter()
    if problem.n_components is not None or problem.transform is None:
        raise ValueError(
            "Provide a scalar limit state and explicit standard-to-physical transform."
        )
    if starts is not None:
        if (
            not isinstance(starts, Tensor)
            or starts.ndim != 2
            or starts.shape[1] != problem.dimension
            or not starts.shape[0]
        ):
            raise ValueError("Expected nonempty standard starts [s, d].")
        if (
            starts.dtype != options.dtype
            or starts.device.type != "cpu"
            or not torch.isfinite(starts).all()
        ):
            raise ValueError("Starts must be finite CPU points of the configured dtype.")
    ev = Evaluator(problem, budget=budget)
    info: _Diagnostics = dict(
        method=options.method,
        tolerance=options.tolerance,
        max_iterations=options.max_iterations,
        max_backtracks=options.max_backtracks,
    )
    if starts is not None:
        info["starts"] = starts.clone()
    pf = None
    status: Literal["success", "not_converged", "failed", "budget_exhausted"]
    try:
        with torch.enable_grad():
            pf = _solve(ev, options, starts, second_order, info)
        status = "success"
    except BudgetExceeded as exc:
        status = "budget_exhausted"
        info["error"] = str(exc)
    except _NotConverged as exc:
        status = "not_converged"
        info["error"] = str(exc)
    except Exception as exc:
        status = "failed"
        info["error"] = f"{type(exc).__name__}: {exc}"
    return ReliabilityResult(
        estimator="sorm_breitung" if second_order else "form",
        pf=pf,
        uncertainty="Local approximation error unquantified, no sampling error",
        assumptions="Smooth scalar boundary, independent standard normals, one dominant point"
        + (", positive Breitung factors and asymptotic regime" if second_order else ""),
        stats=ev.stats,
        wall_time_seconds=perf_counter() - start,
        status=status,
        converged=status == "success",
        diagnostics=info,
    )
