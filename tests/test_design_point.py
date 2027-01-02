import math

import pytest
import torch
from torch.distributions import LogNormal, Normal

from robotorchan_reliability import (
    FORM,
    SORM,
    EvaluationBudget,
    GaussianCopula,
    ReliabilityProblem,
    linear_limit_state,
    linear_normal,
)


def t(values):
    return torch.tensor(values, dtype=torch.double)


def standard(d, g):
    return ReliabilityProblem(d, g, transform=lambda u: u)


@pytest.mark.parametrize("method", ["hlrf", "ihlrf"])
@pytest.mark.parametrize("beta", [-2, -1e-9, 0, 1e-9, 1, 2, 3, 4, 5, 10, 40])
def test_signed_linear_reference(method, beta):
    problem = standard(2, lambda x: beta - (x[0] + x[1]) / math.sqrt(2))
    result = FORM(method=method).run(problem)
    info = result.diagnostics
    assert result.status == "success" and result.converged
    assert result.n_true == (1 if beta == 0 else 2)
    assert result.n_surrogate == 0 and result.wall_time_seconds >= 0
    assert info["distance"].item() == pytest.approx(abs(beta), abs=1e-12)
    assert info["form_beta"].item() == pytest.approx(beta, abs=1e-12)
    assert info["residual"] < 1e-12 and info["stationarity"] < 1e-12
    torch.testing.assert_close(info["design_point"], t([beta, beta]) / math.sqrt(2))
    assert result.pf.item() == pytest.approx(math.erfc(beta / math.sqrt(2)) / 2, rel=1e-12, abs=0)
    if beta == 40:
        assert result.beta.isinf()
        assert info["log_pf"].item() == pytest.approx(-804.6084420137538, abs=1e-12)


@pytest.mark.parametrize("solver", [FORM(), SORM()])
def test_correlated_linear_reference_and_design_gradient(solver):
    a, mean, design = t([2, -1]), t([1, -2]), t([7]).requires_grad_()
    covariance = t([[4, 1.5], [1.5, 9]])
    transform = GaussianCopula(
        [Normal(mean[0], t(2)), Normal(mean[1], t(3))],
        latent_correlation=t([[1, 0.25], [0.25, 1]]),
    )
    problem = ReliabilityProblem(
        2, lambda x, d: linear_limit_state(x, a, d[0]), design, transform.to_physical
    )
    actual = solver.run(problem)
    expected = linear_normal(a, design[0], mean, covariance)
    assert actual.status == "success" and actual.n_true == 2
    torch.testing.assert_close(actual.pf, expected.pf, atol=1e-14, rtol=0)
    torch.testing.assert_close(actual.diagnostics["form_beta"], expected.beta)
    torch.testing.assert_close(
        torch.autograd.grad(actual.pf, design)[0],
        torch.autograd.grad(expected.pf, design)[0],
        atol=1e-13,
        rtol=0,
    )
    if isinstance(solver, SORM):
        assert actual.diagnostics["principal_curvatures"].item() == 0


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_backtracking_recovers_from_overshoot(scale):
    problem = standard(1, lambda x: scale * torch.tanh(2 - x[0]))
    raw = FORM(method="hlrf").run(problem)
    assert raw.status == "not_converged" and raw.pf is None
    stable = FORM().run(problem)
    assert stable.converged and stable.diagnostics["backtracks"] > 0
    assert stable.n_true == 1 + stable.diagnostics["iterations"] + stable.diagnostics["backtracks"]
    assert stable.diagnostics["form_beta"].item() == pytest.approx(2, abs=1e-7)
    exhausted = FORM(max_backtracks=0).run(problem)
    assert exhausted.status == "not_converged" and exhausted.pf is None
    assert "Armijo" in exhausted.diagnostics["error"]


def test_stationarity_is_required_even_at_exact_boundary():
    problem = standard(2, lambda x: 3 - x[0])
    result = FORM().run(problem, starts=t([[3, 4]]))
    torch.testing.assert_close(result.diagnostics["design_point"], t([3, 0]))
    assert result.n_true == 3  # origin, start, projection


def test_multiple_regions_and_selected_residual():
    problem = standard(1, lambda x: (1 - x[0]) * (x[0] + 2))
    result = FORM().run(problem, starts=t([[1], [-3]]))
    info = result.diagnostics
    assert result.converged and info["start_index"] == 0
    assert "nearest" in info["warning"]
    assert info["residual"].item() == info["stationarity"].item() == 0
    torch.testing.assert_close(info["candidate_distances"], t([1, 2]), atol=1e-7, rtol=0)
    assert result.pf.item() == pytest.approx(math.erfc(1 / math.sqrt(2)) / 2)


@pytest.mark.parametrize("solver", [FORM(), SORM()])
def test_equal_distance_and_singular_origin(solver):
    problem = standard(1, lambda x: 4 - x[0].square())
    zero = solver.run(problem)
    assert zero.status == "not_converged" and zero.pf is None
    assert "gradient norm" in zero.diagnostics["error"]
    tied = solver.run(problem, starts=t([[1], [-1]]))
    assert tied.status == "not_converged" and tied.pf is None
    assert "equally near" in tied.diagnostics["error"]


def test_inconsistent_orientation():
    result = FORM().run(standard(1, lambda x: (x[0] - 1) * (x[0] - 2)), starts=t([[2]]))
    assert result.status == "not_converged" and "orientation" in result.diagnostics["error"]


def test_rotated_curvatures_and_finite_differences():
    axis = t([1, 2, 2]) / 3
    first = t([0, 1, -1]) / math.sqrt(2)
    second = torch.linalg.cross(axis, first)

    def g(x):
        return 3 - axis @ x + 0.2 * (first @ x) ** 2 - 0.05 * (second @ x) ** 2

    result = SORM().run(standard(3, g))
    assert result.status == "success"
    info = result.diagnostics
    u = info["design_point"]
    torch.testing.assert_close(u, 3 * axis)
    torch.testing.assert_close(info["principal_curvatures"], t([-0.1, 0.4]), atol=1e-12, rtol=0)
    expected = math.erfc(3 / math.sqrt(2)) / (2 * math.sqrt(0.7 * 2.2))
    assert result.pf.item() == pytest.approx(expected, rel=1e-12)
    assert not torch.isclose(result.beta, info["form_beta"])
    h = 1e-3
    offsets = h * torch.eye(3, dtype=torch.double)
    numerical_grad = torch.stack([(g(u + v) - g(u - v)) / (2 * h) for v in offsets])
    numerical_hess = torch.stack(
        [
            torch.stack(
                [
                    (g(u + v + w) - g(u + v - w) - g(u - v + w) + g(u - v - w)) / (4 * h**2)
                    for w in offsets
                ]
            )
            for v in offsets
        ]
    )
    torch.testing.assert_close(info["gradient"], numerical_grad, atol=1e-11, rtol=0)
    torch.testing.assert_close(info["hessian"], numerical_hess, atol=1e-9, rtol=0)


def test_log_normal_transform_is_included_in_hessian():
    transform = GaussianCopula([Normal(t(0), t(1)), LogNormal(t(0), t(0.5))])
    # g = 3 - u1 + (exp(0.5*u2) - 1)^2, hence tangent curvature 0.5
    problem = ReliabilityProblem(
        2, lambda x: 3 - x[0] + (x[1] - 1) ** 2, transform=transform.to_physical
    )
    result = SORM().run(problem)
    assert result.diagnostics["principal_curvatures"].item() == pytest.approx(0.5)
    assert result.n_true == 2


@pytest.mark.parametrize("curvature", [-0.5, -1, -0.499999])
def test_reject_singular_negative_factors_and_impossible_probabilities(curvature):
    problem = standard(2, lambda u: 2 - u[0] + curvature * u[1] ** 2 / 2)
    result = SORM().run(problem)
    assert result.status == "failed" and not result.converged and result.pf is None
    assert "Breitung" in result.diagnostics["error"]


@pytest.mark.parametrize("beta", [0, -1])
def test_sorm_requires_safe_origin(beta):
    result = SORM().run(standard(2, lambda x: beta - x[0]))
    assert result.status == "failed" and result.pf is None
    assert "safe origin" in result.diagnostics["error"]


def test_iteration_and_shared_budget_exhaustion():
    problem = standard(1, lambda x: 2 - x[0].exp())
    result = FORM(max_iterations=1).run(problem)
    assert result.status == "not_converged" and not result.converged
    assert result.pf is None and "Iteration" in result.diagnostics["error"]
    limited = SORM().run(problem, budget=EvaluationBudget(max_true=2, true_cost=0.25))
    assert limited.status == "budget_exhausted" and limited.pf is None
    assert limited.n_true == 2 and limited.stats.cost == 0.5
    limited = FORM().run(
        standard(1, lambda x: 1 - x[0]), starts=t([[1], [2]]), budget=EvaluationBudget(max_true=2)
    )
    assert limited.status == "budget_exhausted" and limited.n_true == 2


@pytest.mark.parametrize("g", [lambda x: x.new_tensor(1), lambda x: x[0].sqrt(), lambda x: x])
def test_invalid_derivative_or_shape(g):
    result = FORM().run(standard(1, g))
    assert result.status == "failed" and result.pf is None and result.n_true == 1


def test_float32_and_validation():
    problem = standard(1, lambda x: 1 - x[0])
    assert FORM(dtype=torch.float32).run(problem).pf.dtype == torch.float32
    for starts in [t([1]), t([[1, 2]]), t([[math.nan]]), torch.empty(0, 1), t([[1]]).float()]:
        with pytest.raises(ValueError):
            FORM().run(problem, starts=starts)
    with pytest.raises(ValueError):
        FORM().run(ReliabilityProblem(1, lambda x: x))
    with pytest.raises(ValueError):
        FORM().run(ReliabilityProblem(1, lambda x: x, n_components=1, transform=lambda x: x))


@pytest.mark.parametrize(
    "options",
    [
        dict(method="other"),
        dict(max_iterations=0),
        dict(max_backtracks=-1),
        dict(tolerance=0.0),
        dict(tolerance=math.nan),
        dict(max_iterations=True),
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        FORM(**options)


def test_sorm_rejects_continuum_of_closest_points():
    sphere = standard(2, lambda x: 9 - x.square().sum())
    result = SORM().run(sphere, starts=t([[3, 0]]))
    assert result.status == "failed" and result.pf is None
    assert result.diagnostics["breitung_factors"].abs().max() < 1e-14


def test_budget_charges_rejected_trials():
    problem = standard(1, lambda x: torch.tanh(2 - x[0]))
    result = FORM().run(problem, budget=EvaluationBudget(max_true=2))
    assert result.status == "budget_exhausted" and result.n_true == 2
    assert result.diagnostics["backtracks"] == 1


def test_multistart_convergence_on_same_regular_point():
    problem = standard(2, lambda x: 3 - x[0] + 0.05 * x[1].square())
    starts = t([[0, 0], [2, 1], [4, -1]])
    result = FORM().run(problem, starts=starts)
    assert result.converged
    expected = t([[3, 0]]).expand_as(starts)
    torch.testing.assert_close(result.diagnostics["candidate_points"], expected, atol=4e-7, rtol=0)
