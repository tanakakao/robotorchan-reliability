import math
from dataclasses import replace
from statistics import NormalDist

import pytest
import torch
from torch.distributions import MultivariateNormal, Normal

from robotorchan_reliability import (
    FORM,
    EvaluationBudget,
    GaussianCopula,
    ImportanceSampling,
    LineSampling,
    ReliabilityProblem,
)


def tensor(x):
    return torch.tensor(x, dtype=torch.double)


def identity(u):
    return u


IS = ImportanceSampling(centers=tensor([[2.0]]), seed=37, n_samples=512)
LS = LineSampling(direction=tensor([2.0]), seed=37, n_lines=12)
LINEAR = ReliabilityProblem(1, lambda x: 2 - x[..., 0], transform=identity)


def tail(beta):
    return math.erfc(beta / math.sqrt(2)) / 2


def test_mixture_density_and_variance_against_direct_gaussian_pdf():
    centers = tensor([[2.0, 1.0], [-1.0, 0.0], [0.0, 0.0]])
    samples = []

    def g(x):
        samples.append(x)
        return 2 - x[:, 0] - x[:, 1]

    method = replace(IS, centers=centers, batch_size=31)
    result = method.run(ReliabilityProblem(2, g, transform=identity))
    assert result.status == "success" and result.n_true == 512 and result.stats.true_calls == 17
    points = torch.cat(samples)
    eye = torch.eye(2, dtype=torch.double)
    q = MultivariateNormal(centers, eye).log_prob(points[:, None, :]).exp().mean(1)
    p = MultivariateNormal(centers[2], eye).log_prob(points).exp()
    w = p / q
    y = w * (points.sum(1) >= 2)
    info = result.diagnostics
    torch.testing.assert_close(result.pf, y.mean(), rtol=1e-13, atol=0)
    assert info["min_log_weight"] == pytest.approx(w.log().min().item())
    assert info["max_log_weight"] == pytest.approx(w.log().max().item())
    for key, values in (("effective_sample_size", w), ("event_effective_sample_size", y)):
        assert info[key] == pytest.approx((values.sum() ** 2 / values.square().sum()).item())
    assert info["variance"] == pytest.approx(y.var().item() / len(y))
    assert info["standard_error"] == pytest.approx(y.std().item() / math.sqrt(len(y)))
    assert info["coefficient_of_variation"] == pytest.approx(
        info["standard_error"] / result.pf.item()
    )
    assert info["interval_method"] == "asymptotic_normal"


def test_two_independent_form_searches_for_two_tails():
    problem = ReliabilityProblem(1, lambda x: 25 - x[..., 0].square(), transform=identity)
    runs = [FORM().run(problem, starts=tensor([[s]])) for s in (-4.0, 4.0)]
    assert all(r.converged for r in runs)
    centers = torch.stack([r.diagnostics["design_point"].detach() for r in runs])
    torch.testing.assert_close(centers, tensor([[-5.0], [5.0]]))
    result = replace(IS, centers=centers, n_samples=8192).run(problem)
    assert abs(result.pf.item() - 2 * tail(5)) < 5 * result.diagnostics["standard_error"]
    assert result.n_true == 8192


@pytest.mark.parametrize("shift", [0.0, 1.5])
def test_zero_events_under_proposal(shift):
    result = replace(IS, centers=tensor([[shift]])).run(
        replace(LINEAR, limit_state=lambda x: x[:, 0] * 0 + 1)
    )
    info = result.diagnostics
    assert result.pf == 0 and "warning" in info and "standard_error" not in info
    lo, hi = info["confidence_interval"]
    assert lo == 0 and hi > 0
    q = NormalDist().cdf(NormalDist().inv_cdf(hi.item()) - shift)
    assert (1 - q) ** IS.n_samples == pytest.approx(0.05)


def test_unit_weights_include_boundary():
    result = replace(IS, centers=tensor([[0.0]])).run(
        replace(LINEAR, limit_state=lambda x: x[:, 0] * 0)
    )
    assert result.pf == 1 and result.diagnostics["n_failures"] == IS.n_samples
    assert result.diagnostics["effective_sample_size"] == IS.n_samples
    assert result.diagnostics["interval_method"] == "unresolved"


@pytest.mark.parametrize(
    "shift,reason", [(30.0, "variance"), (45.0, "probability"), (1e200, "weights")]
)
def test_numerical_failures_not_reported_as_safe(shift, reason):
    problem = replace(LINEAR, limit_state=lambda x: shift - x[:, 0])
    result = replace(IS, centers=tensor([[shift]])).run(problem)
    assert result.status == "failed" and result.pf is None
    assert reason in result.diagnostics["error"]


def test_ordinary_estimate_outside_probability_domain():
    result = replace(IS, n_samples=2, seed=3).run(
        replace(LINEAR, limit_state=lambda x: x[:, 0] * 0)
    )
    assert result.status == "failed" and result.pf is None
    assert "exceeds one" in result.diagnostics["error"]


@pytest.mark.parametrize("beta", [-1.0, 0.0, 2.0, 5.0, 9.2])
@pytest.mark.parametrize("sign", [-1, 1])
def test_line_single_tail_and_direction_reversal(beta, sign):
    method = replace(LS, direction=tensor([sign * 3.0]), radius=10.0, grid_steps=20)
    result = method.run(replace(LINEAR, limit_state=lambda x: beta - x[:, 0]))
    info = result.diagnostics
    assert result.status == "success" and info["n_crossings"] == LS.n_lines
    assert result.pf.item() == pytest.approx(tail(beta), abs=0, rel=1e-9)
    assert result.n_true == LS.n_lines * (21 + LS.bisections)
    assert info["root_bound"] >= 0 and info["tail_bound"] == pytest.approx(2 * tail(10), abs=0)
    assert info["standard_error"] < 1e-15


@pytest.mark.parametrize("inside", [True, False])
def test_four_crossings_on_every_line(inside):
    def margin(x):
        a = x[:, 0].square()
        return (a - 1) * (a - 9) * (1 if inside else -1)

    result = LS.run(replace(LINEAR, limit_state=margin))
    info = result.diagnostics
    exact = 2 * (tail(1) - tail(3))
    assert info["max_crossings"] == 4 and info["lines_without_crossings"] == 0
    assert result.n_true == LS.n_lines * (17 + 4 * LS.bisections)
    assert abs(result.pf.item() - (exact if inside else 1 - exact)) <= info["root_bound"]


def test_projection_and_se_with_never_and_always_failed_lines():
    def g(x):
        return torch.where(x[:, 1].abs() < 1, 2 - x[:, 0], x[:, 1])

    method = replace(LS, n_lines=256, direction=tensor([1.0, 0.0]))
    result = method.run(ReliabilityProblem(2, g, transform=identity))
    unit = torch.rand(
        (256, 2), dtype=torch.double, generator=torch.Generator().manual_seed(method.seed)
    )
    y = torch.special.ndtri(unit[:, 1])
    expected = torch.where(y.abs() < 1, y.new_tensor(tail(2)), (y < 0).double())
    info = result.diagnostics
    assert 0 < info["lines_without_crossings"] == int((y.abs() >= 1).sum()) < 256
    assert result.pf.item() == pytest.approx(expected.mean().item(), abs=1e-11)
    assert info["variance"] == pytest.approx(expected.var().item() / 256)
    assert info["standard_error"] == pytest.approx(expected.std().item() / 16)


def test_rotated_linear_after_transform_and_fixed_design():
    a = tensor([3.0, 4.0])
    problem = ReliabilityProblem(
        2,
        lambda x, d: d[0] - x @ a,
        design=tensor([20.0]),
        transform=GaussianCopula([Normal(tensor(0.0), tensor(2.0))] * 2).to_physical,
    )
    result = replace(LS, direction=a).run(problem)
    assert result.pf.item() == pytest.approx(tail(2), abs=1e-11)


def test_no_crossings_in_range_keeps_tail_allowance():
    result = replace(LS, radius=1.0).run(LINEAR)
    info = result.diagnostics
    assert result.pf == 0 and info["lines_without_crossings"] == LS.n_lines
    assert info["confidence_interval"][1] > info["tail_bound"] > tail(2)
    assert "warning" in info


def test_stalled_bisection():
    result = replace(LS, bisections=70).run(LINEAR)
    assert (
        result.status == "failed" and result.pf is None and "stalled" in result.diagnostics["error"]
    )


@pytest.mark.parametrize("method", [IS, LS])
def test_rng_batches_cost_and_failure(method):
    state = torch.get_rng_state()
    first = method.run(LINEAR)
    second = replace(method, batch_size=13).run(LINEAR)
    assert torch.equal(state, torch.get_rng_state()) and first.pf == second.pf
    assert first.n_true == second.n_true and first.n_surrogate == 0
    assert first.stats.true_calls < second.stats.true_calls
    stopped = method.run(LINEAR, budget=EvaluationBudget(max_cost=25, true_cost=0.1))
    assert stopped.status == "budget_exhausted" and stopped.pf is None
    assert stopped.n_true <= 250 and stopped.stats.cost <= 25
    assert stopped.n_true == 0 if method is IS else stopped.n_true > 0
    bad = method.run(replace(LINEAR, limit_state=lambda x: x * 0))
    assert bad.status == "failed" and bad.pf is None and bad.stats.failed_calls == 1
    assert bad.n_true > 0 and "shape" in bad.diagnostics["error"]
    for p in [
        replace(LINEAR, transform=None),
        replace(LINEAR, n_components=1),
        replace(LINEAR, dimension=2),
    ]:
        with pytest.raises(ValueError):
            method.run(p)


@pytest.mark.parametrize(
    "method,kwargs",
    [
        (IS, dict(n_samples=1)),
        (IS, dict(centers=tensor([1.0]))),
        (IS, dict(centers=tensor([[math.nan]]))),
        (IS, dict(centers=tensor([[1.0]]).requires_grad_())),
        (IS, dict(centers=torch.ones(1, 1, dtype=torch.float32))),
        (IS, dict(seed=True)),
        (LS, dict(direction=tensor([0.0]))),
        (LS, dict(direction=tensor([]))),
        (LS, dict(direction=tensor([math.inf]))),
        (LS, dict(direction=tensor([[1.0]]))),
        (LS, dict(grid_steps=0)),
        (LS, dict(bisections=0)),
        (LS, dict(radius=math.nan)),
        (LS, dict(n_lines=1)),
        (LS, dict(confidence_level=1.0)),
        (LS, dict(batch_size=False)),
    ],
)
def test_invalid_options(method, kwargs):
    with pytest.raises((ValueError, TypeError)):
        replace(method, **kwargs)


def test_line_underflow_is_not_zero_risk():
    method = replace(LS, radius=45.0, grid_steps=90)
    result = method.run(replace(LINEAR, limit_state=lambda x: 40 - x[:, 0]))
    assert result.status == "failed" and result.pf is None
    assert "interval mass" in result.diagnostics["error"]
