from dataclasses import replace

import pytest
import torch

from robotorchan_reliability import (
    AKMCS,
    BoTorchSurrogate,
    EvaluationBudget,
    GPFailureProbability,
    ReliabilityProblem,
    expected_feasibility,
    stepwise_uncertainty_reduction,
    u_function,
)

pytest.importorskip("botorch")
from botorch.models import SingleTaskGP

INITIAL = torch.tensor([[0.0], [0.2], [0.8], [1.0]], dtype=torch.double)
POOL = INITIAL.new_tensor([[0.0], [0.2], [0.35], [0.49], [0.49], [0.4901], [0.66], [0.83], [1.0]])
VALID = INITIAL.new_tensor([[0.1], [0.3], [0.58]])
PROBLEM = ReliabilityProblem(1, lambda x: 0.5 - x[:, 0], transform=lambda u: torch.special.ndtr(u))
METHOD = AKMCS(
    integration=GPFailureProbability(seed=14, n_samples=64, n_paths=16, path_seed=15),
    n_additions=3,
    batch_size=2,
    min_distance=0.005,
)


def fit(x, y):
    return BoTorchSurrogate(SingleTaskGP(x, y).eval())


def run(method=METHOD, **kw):
    args = dict(problem=PROBLEM, initial_points=INITIAL, candidates=POOL, fit=fit)
    return method.run(**(args | kw))


@pytest.mark.parametrize("criterion", ["u", "eff", "sur"])
def test_selection_refits_validation_and_true_costs(criterion):
    fits = []

    def record(x, y):
        assert y.shape == (len(x), 1) and torch.equal(y[:, 0], PROBLEM.limit_state(x))
        fits.append(x.clone())
        return fit(x, y)

    method = replace(METHOD, criterion=criterion)
    budget = EvaluationBudget(
        max_true=10, max_surrogate=85, true_cost=2, surrogate_cost=0.1, max_cost=28.5
    )
    result = run(method, fit=record, budget=budget, validation_points=VALID)
    d = result.diagnostics
    assert result.status == "success" and result.converged is None and result.pf is not None
    assert [len(x) for x in fits] == [4, 6, 7]
    assert result.n_true == 10 and result.n_surrogate == 85 and result.stats.cost == 28.5
    assert result.stats.true_calls == 4 and result.stats.surrogate_calls == 4
    assert len(d["joint_pf_samples"]) == 16 and d["rounds_completed"] == 2
    assert torch.pdist(fits[-1]).min() > method.min_distance
    ids = d["selected_indices"]
    assert torch.equal(fits[-1][4:], POOL[ids])
    assert torch.equal(d["training_points"], fits[-1])
    for i, index in enumerate([0, 2]):
        model = fit(fits[i], PROBLEM.limit_state(fits[i])[:, None])
        pred = model.predict(POOL, include_covariance=criterion == "sur")
        scores = {
            "u": u_function,
            "eff": expected_feasibility,
            "sur": stepwise_uncertainty_reduction,
        }[criterion](pred)
        valid = (torch.cdist(POOL, fits[i]) > method.min_distance).all(1)
        best = scores[valid].min() if criterion == "u" else scores[valid].max()
        torch.testing.assert_close(scores[ids[index]], best)
        torch.testing.assert_close(d["selected_scores"][index], best)
    final = fit(fits[-1], PROBLEM.limit_state(fits[-1])[:, None])
    reference = METHOD.integration.run(PROBLEM, surrogate=final, validation_points=VALID)
    torch.testing.assert_close(result.pf, reference.pf)
    torch.testing.assert_close(
        d["validation_coverage"], reference.diagnostics["validation_coverage"]
    )


def test_noise_changes_sur_choice_and_is_reproducible():
    method = replace(METHOD, criterion="sur", n_additions=1)
    noise = torch.zeros_like(POOL[:, 0])
    noise[3:6] = 1000.0
    first = run(method)
    second = run(method, observation_variance=noise)
    assert first.diagnostics["selected_indices"].item() in [3, 4, 5]
    assert second.diagnostics["selected_indices"].item() not in [3, 4, 5]
    assert torch.equal(second.pf, run(method, observation_variance=noise).pf)


@pytest.mark.parametrize(
    "budget",
    [
        EvaluationBudget(max_true=9),
        EvaluationBudget(max_surrogate=84),
        EvaluationBudget(max_cost=28.49, true_cost=2, surrogate_cost=0.1),
    ],
)
def test_combined_preflight_prevents_partial_spending(budget):
    result = run(budget=budget, validation_points=VALID)
    assert result.status == "budget_exhausted" and result.n_evaluations == 0 and result.pf is None


def test_no_partial_batch_or_duplicate_when_pool_exhausted():
    result = run(candidates=POOL[3:6])
    assert result.status == "not_converged" and not result.converged and result.pf is None
    assert result.n_true == 4 and result.n_surrogate == 3 and result.stats.true_calls == 1


def test_distinct_across_rounds_and_exact_duplicates_without_tolerance():
    method = replace(METHOD, n_additions=2, batch_size=1, min_distance=0.0)
    result = run(method, candidates=POOL[3:5])
    assert result.status == "not_converged" and result.n_true == 5
    assert result.diagnostics["selected_indices"].tolist() == [0]


def test_failure_after_training_and_at_final_validation():
    result = run(fit=lambda x, y: None)
    assert result.status == "failed" and result.n_true == 4 and result.pf is None

    def g(x):
        if torch.equal(x, VALID):
            raise RuntimeError("validation failed")
        return PROBLEM.limit_state(x)

    result = run(problem=replace(PROBLEM, limit_state=g), validation_points=VALID)
    assert result.status == "failed" and result.n_true == 10 and result.n_surrogate == 21
    assert result.stats.failed_calls == 1 and "validation failed" in result.diagnostics["error"]


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(criterion="random"),
        dict(batch_size=0),
        dict(n_additions=True),
        dict(min_distance=-0.1),
        dict(min_distance=float("nan")),
        dict(integration=None),
        dict(bandwidth=1),
        dict(criterion="eff", bandwidth=0),
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises((TypeError, ValueError)):
        replace(METHOD, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(initial_points=INITIAL[[0, 0]]),
        dict(candidates=POOL.float()),
        dict(candidates=POOL[:, 0]),
        dict(validation_points=INITIAL),
        dict(validation_points=POOL),
        dict(fit=None),
        dict(observation_variance=POOL[:, 0]),
    ],
)
def test_invalid_input(kwargs):
    with pytest.raises((TypeError, ValueError)):
        run(**kwargs)


@pytest.mark.parametrize("criterion", ["eff", "sur"])
def test_tail_selection_uses_log_gains(criterion):
    from botorch.posteriors.gpytorch import GPyTorchPosterior
    from gpytorch.distributions import MultivariateNormal

    class TailGP(SingleTaskGP):
        def posterior(self, X, **kwargs):
            return GPyTorchPosterior(
                MultivariateNormal(60 - 10 * X[:, 0], X.new_ones(len(X)).diag())
            )

    method = replace(METHOD, criterion=criterion, n_additions=1)
    result = run(
        method, candidates=POOL[[2, 3, 6]], fit=lambda x, y: BoTorchSurrogate(TailGP(x, y).eval())
    )
    d = result.diagnostics
    assert result.status == "success"
    assert d["selected_indices"].tolist() == [2]
    assert d["selected_scores"].item() == 0 and "underflow" in d["selection_warning"]
    assert torch.isfinite(d["selected_log_scores"]).all()


def adaptive(**kwargs):
    from robotorchan_reliability import BayesianStopping

    rule = BayesianStopping(
        monitor=GPFailureProbability(
            n_samples=64, seed=20, n_paths=1024, path_seed=21, confidence_level=0.9
        ),
        max_epistemic_radius=0.49,
        max_change=0.2,
        max_integration_se=0.1,
    )
    return replace(METHOD, stopping=replace(rule, **kwargs))


def test_early_stop_uses_fresh_final_design_and_counts_only_actual_calls():
    method = adaptive()
    budget = EvaluationBudget(max_true=10, max_surrogate=277, max_cost=287)
    r = run(method, budget=budget, validation_points=VALID)
    assert r.status == "success" and r.converged
    d = r.diagnostics
    assert r.n_true == 9 and r.n_surrogate == 2 * 64 + 9 + 64 + 3
    assert r.stats.true_calls == 3 and r.stats.surrogate_calls == 5 and r.stats.cost == 213
    assert d["rounds_completed"] == 1 and len(d["selected_indices"]) == 2
    assert d["monitor_outer_intervals"].shape == (2, 2)
    x = d["training_points"]
    final = fit(x, d["training_margins"][:, None])
    independent = method.integration.run(PROBLEM, surrogate=final)
    assert r.pf == independent.pf
    assert torch.equal(d["joint_pf_samples"], independent.diagnostics["joint_pf_samples"])
    check = method.stopping.monitor.run(PROBLEM, surrogate=final)
    assert check.pf == d["monitor_pf"][-1]
    assert check.pf != r.pf
    other = run(replace(method, integration=replace(method.integration, seed=99)))
    assert torch.equal(d["monitor_pf"], other.diagnostics["monitor_pf"])
    assert torch.equal(d["selected_indices"], other.diagnostics["selected_indices"])


def test_stop_on_last_fit_and_nonconvergence_are_distinct():
    last = run(adaptive(patience=3))
    assert last.converged and last.diagnostics["rounds_completed"] == 2
    cap = run(adaptive(max_integration_se=1e-8))
    assert cap.status == "not_converged" and cap.pf is None and not cap.converged
    assert cap.diagnostics["final_gp_mean"] == last.pf
    assert len(cap.diagnostics["monitor_pf"]) == 3
    assert last.n_surrogate == cap.n_surrogate == 274
    assert last.n_true == cap.n_true == 7


@pytest.mark.parametrize(
    "budget",
    [
        EvaluationBudget(max_surrogate=273),
        EvaluationBudget(max_true=6),
        EvaluationBudget(max_cost=280.9),
    ],
)
def test_reserve_all_monitoring_looks_before_dispatch(budget):
    r = run(adaptive(), budget=budget)
    assert r.status == "budget_exhausted" and r.n_evaluations == 0 and r.pf is None


def test_failed_monitor_and_failed_validation_after_stop():
    def bad_fit(x, y):
        return BoTorchSurrogate(SingleTaskGP(x, y).train())

    r = run(adaptive(), fit=bad_fit)
    assert r.status == "failed" and r.stats.failed_calls == 1
    assert r.n_true == 4 and r.n_surrogate == 64 and "Monitor failed" in r.diagnostics["error"]

    def g(x):
        if torch.equal(x, VALID):
            raise RuntimeError("failed validation")
        return PROBLEM.limit_state(x)

    r = run(adaptive(), problem=replace(PROBLEM, limit_state=g), validation_points=VALID)
    assert r.status == "failed" and not r.converged and r.pf is None
    assert r.n_true == 9 and r.n_surrogate == 140 and r.stats.failed_calls == 1


def test_overconfident_wrong_model_can_stop_despite_validation_error():
    # A biased surrogate can be stable and precise on its own terms.
    # Held-out labels must expose the error without entering the stop rule.
    from botorch.posteriors.gpytorch import GPyTorchPosterior
    from gpytorch.distributions import MultivariateNormal

    class BiasedGP(SingleTaskGP):
        def posterior(self, X, **kwargs):
            return GPyTorchPosterior(
                MultivariateNormal(0.2 - X[:, 0], X.new_full((len(X),), 1e-10).diag())
            )

    valid = torch.linspace(0.001, 0.999, 100, dtype=torch.double)[:, None]
    r = run(
        adaptive(max_epistemic_radius=0.01),
        validation_points=valid,
        fit=lambda x, y: BoTorchSurrogate(BiasedGP(x, y).eval()),
    )
    assert r.converged and r.status == "success"
    assert r.diagnostics["validation_pf_error"].item() == pytest.approx(0.3)
    assert r.pf > 0.6
