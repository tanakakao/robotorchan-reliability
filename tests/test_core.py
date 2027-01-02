import math
from dataclasses import FrozenInstanceError

import pytest
import torch
from torch.distributions import Normal

from robotorchan_reliability import (
    BudgetExceeded,
    EvaluationBudget,
    EvaluationStats,
    Evaluator,
    GaussianCopula,
    ReliabilityProblem,
    ReliabilityResult,
    failure_mask,
    linear_limit_state,
    linear_normal,
)


def t(values):
    return torch.tensor(values, dtype=torch.double)


def margin(x):
    return 1 - x[..., 0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_scalar_event_and_batch_accounting(dtype):
    points = torch.tensor([[[0], [1], [2]], [[3], [4], [5]]], dtype=dtype)
    evaluator = Evaluator(ReliabilityProblem(1, margin))
    values = evaluator.evaluate(points)
    assert values.dtype == dtype
    assert failure_mask(values).tolist() == [[False, True, True], [True, True, True]]
    before = evaluator.stats
    single = evaluator.evaluate(points[0, 1])
    assert single.shape == () and failure_mask(single).item()
    assert before.n_true == 6 and before.true_calls == 1
    assert evaluator.stats.n_true == 7 and evaluator.stats.true_calls == 2
    with pytest.raises(FrozenInstanceError):
        before.n_true = 0


def test_design_and_correlated_inputs_preserve_derivatives():
    a, mean = t([2, -1]), t([1, -2])
    design = t([7]).requires_grad_()
    transform = GaussianCopula(
        [Normal(mean[0], t(2)), Normal(mean[1], t(3))],
        latent_correlation=t([[1, 0.25], [0.25, 1]]),
    )
    problem = ReliabilityProblem(
        dimension=2,
        limit_state=lambda x, d: linear_limit_state(x, a, d[0]),
        transform=transform.to_physical,
        design=design,
    )
    evaluator = Evaluator(problem)
    u = t([0, 0]).requires_grad_()
    g = evaluator.evaluate(u, space="standard")
    du, dd = torch.autograd.grad(g, (u, design))
    assert g.item() == 3
    assert dd.item() == 1
    torch.testing.assert_close(du, t([-3.25, math.sqrt(9 - 0.75**2)]))
    exact = linear_normal(a, design[0], mean, t([[4, 1.5], [1.5, 9]]))
    torch.testing.assert_close(g / du.norm(), exact.beta, atol=1e-14, rtol=0)
    torch.testing.assert_close(evaluator.evaluate(mean), g)
    assert evaluator.stats.n_true == 2


def test_component_axis_preserved_and_not_counted_as_inputs():
    problem = ReliabilityProblem(1, lambda x: torch.cat([x, -x], dim=-1), n_components=2)
    ev = Evaluator(problem)
    g = ev.evaluate(t([[-1], [0], [1]]))
    assert failure_mask(g).tolist() == [[True, False], [True, True], [False, True]]
    assert ev.stats.n_true == 3
    single = Evaluator(ReliabilityProblem(1, lambda x: x, n_components=1))
    assert single.evaluate(t([1])).shape == (1,)


def test_separate_limits_batch_atomicity_and_exact_decimal_cost():
    calls = []

    def actual(x):
        calls.append(x.shape)
        return margin(x)

    budget = EvaluationBudget(
        max_true=2, max_surrogate=3, true_cost=0.1, surrogate_cost=0.05, max_cost=0.3
    )
    ev = Evaluator(ReliabilityProblem(1, actual), surrogate=lambda x: margin(x) + 1, budget=budget)
    x = t([[1], [2]])
    torch.testing.assert_close(ev.evaluate(x, source="surrogate"), t([1, 0]))
    with pytest.raises(BudgetExceeded, match="surrogate"):
        ev.evaluate(x, source="surrogate")
    assert ev.stats.n_surrogate == 2
    torch.testing.assert_close(ev.evaluate(x), t([0, -1]))
    before = ev.stats
    assert before.n_evaluations == 4 and before.cost == 0.3
    assert before.true_calls == before.surrogate_calls == 1
    with pytest.raises(BudgetExceeded, match="cost"):
        ev.evaluate(t([0]), source="surrogate")
    with pytest.raises(BudgetExceeded, match="true"):
        ev.evaluate(x)
    assert calls == [(2, 1)]
    assert ev.stats is before


def test_zero_budget_allows_only_free_points():
    ev = Evaluator(
        ReliabilityProblem(1, margin),
        budget=EvaluationBudget(max_cost=0, surrogate_cost=0),
        surrogate=margin,
    )
    with pytest.raises(BudgetExceeded):
        ev.evaluate(t([0]))
    ev.evaluate(t([0]), source="surrogate")
    assert ev.stats.n_surrogate == 1 and ev.stats.n_true == ev.stats.cost == 0


def test_no_retry_or_refund_on_model_exception():
    error = RuntimeError("solver failed")

    def broken(x):
        raise error

    ev = Evaluator(ReliabilityProblem(1, broken), budget=EvaluationBudget(max_true=2))
    with pytest.raises(RuntimeError) as caught:
        ev.evaluate(t([[0], [1]]))
    assert caught.value is error
    assert ev.stats.n_true == ev.stats.cost == 2
    assert ev.stats.failed_calls == ev.stats.true_calls == 1
    with pytest.raises(BudgetExceeded):
        ev.evaluate(t([2]))
    assert ev.stats.failed_calls == 1


@pytest.mark.parametrize(
    "bad,error",
    [
        (lambda x: x, ValueError),
        (lambda x: x.sum(), ValueError),
        (lambda x: margin(x).float(), ValueError),
        (lambda x: margin(x) * math.nan, ValueError),
        (lambda x: 1, TypeError),
        (lambda x: margin(x).long(), TypeError),
    ],
)
def test_invalid_surrogate_output_costs_points(bad, error):
    ev = Evaluator(ReliabilityProblem(1, margin), surrogate=bad)
    with pytest.raises(error):
        ev.evaluate(t([[0], [1]]), source="surrogate")
    assert ev.stats.n_surrogate == 2 and ev.stats.failed_calls == 1
    assert ev.stats.n_true == 0


@pytest.mark.parametrize("points", [t(1), t([]), t([[0, 1]]), t([math.inf]), t([math.nan])])
def test_invalid_points_are_free(points):
    ev = Evaluator(ReliabilityProblem(1, margin))
    with pytest.raises(ValueError):
        ev.evaluate(points)
    assert ev.stats == EvaluationStats()


def test_invalid_requests_are_free():
    ev = Evaluator(ReliabilityProblem(1, margin, design=t([1])))
    for opts in (
        dict(space="standard"),
        dict(space="unknown"),
        dict(source="surrogate"),
        dict(source="other"),
    ):
        with pytest.raises(ValueError):
            ev.evaluate(t([1]), **opts)
    with pytest.raises(ValueError, match="dtype"):
        ev.evaluate(t([1]).float())
    assert ev.stats.n_evaluations == 0
    with pytest.raises(ValueError, match="finite"):
        failure_mask(t([math.nan]))


@pytest.mark.parametrize("transform", [lambda u: u[0], lambda u: u.float(), lambda u: u * math.inf])
def test_invalid_transform_consumes_nothing(transform):
    ev = Evaluator(ReliabilityProblem(1, margin, transform=transform))
    with pytest.raises(ValueError):
        ev.evaluate(t([[1], [2]]), space="standard")
    assert ev.stats.n_evaluations == 0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(max_true=-1),
        dict(max_surrogate=True),
        dict(max_true=1.5),
        dict(true_cost=-1),
        dict(surrogate_cost=math.nan),
        dict(max_cost=math.inf),
    ],
)
def test_bad_budget(kwargs):
    with pytest.raises(ValueError):
        EvaluationBudget(**kwargs)


def test_invalid_problems_and_counts():
    for kwargs in (
        dict(dimension=0),
        dict(dimension=1, design=t(1)),
        dict(dimension=1, n_components=0),
    ):
        with pytest.raises(ValueError):
            ReliabilityProblem(limit_state=margin, **kwargs)
    with pytest.raises(ValueError):
        EvaluationStats(n_true=1)
    with pytest.raises(ValueError):
        EvaluationStats(failed_calls=1)


def result(**changes):
    fields = dict(
        estimator="two_outcome_reference",
        pf=t(0.5),
        uncertainty="input variability only",
        assumptions="two equally likely physical states",
        stats=EvaluationStats(n_true=2, true_calls=1),
        wall_time_seconds=0.1,
        status="success",
        converged=None,
    )
    return ReliabilityResult(**(fields | changes))


@pytest.mark.parametrize("pf,beta", [(0, math.inf), (0.5, 0), (1, -math.inf)])
def test_result_endpoints_and_provenance(pf, beta):
    metadata = {"case": "boundary"}
    record = result(pf=t(pf), seed=17, diagnostics=metadata)
    metadata.clear()
    assert record.diagnostics["case"] == "boundary"
    assert record.n_true == record.n_evaluations == 2
    assert record.n_surrogate == 0 and record.stats.cost == 2
    assert record.seed == 17 and record.beta.item() == beta


def test_generalized_index_preserves_probability_gradient():
    pf = t(0.5).requires_grad_()
    (derivative,) = torch.autograd.grad(result(pf=pf).beta, pf)
    assert derivative.item() == pytest.approx(-math.sqrt(2 * math.pi), abs=1e-14)


@pytest.mark.parametrize("status", ["failed", "budget_exhausted", "not_converged"])
def test_unsuccessful_results_have_no_estimate(status):
    record = result(pf=None, status=status, converged=False)
    assert record.beta is None and record.pf is None
    with pytest.raises(ValueError):
        result(status=status, converged=False)


@pytest.mark.parametrize(
    "invalid",
    [
        dict(pf=t(-0.1)),
        dict(pf=t(1.1)),
        dict(pf=t([0.5])),
        dict(pf=t(math.nan)),
        dict(pf=None),
        dict(status="unknown"),
        dict(converged=False),
        dict(assumptions=""),
        dict(wall_time_seconds=-1),
        dict(uncertainty=" "),
    ],
)
def test_invalid_results(invalid):
    with pytest.raises(ValueError):
        result(**invalid)


def test_reject_before_transform_and_accept_smaller_batch():
    def identity(x):
        assert len(x) == 1
        return x

    ev = Evaluator(
        ReliabilityProblem(1, margin, transform=identity), budget=EvaluationBudget(max_true=1)
    )
    with pytest.raises(BudgetExceeded):
        ev.evaluate(t([[0], [1]]), space="standard")
    assert ev.stats == EvaluationStats(budget=EvaluationBudget(max_true=1))
    ev.evaluate(t([[1]]), space="standard")
    assert ev.stats.n_true == 1


def test_two_state_reference_with_mass_on_boundary():
    ev = Evaluator(ReliabilityProblem(1, margin), budget=EvaluationBudget(max_true=2))
    margins = ev.evaluate(t([[0], [1]]))
    pf = t([0.8, 0.2]) @ failure_mask(margins).to(margins)
    record = result(pf=pf, stats=ev.stats, assumptions="P(X=0)=0.8, P(X=1)=0.2")
    assert record.pf.item() == 0.2
    assert record.beta.item() == pytest.approx(0.8416212335729143, abs=1e-14)
    assert record.n_evaluations == 2 and record.stats.true_calls == 1
