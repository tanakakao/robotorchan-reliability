"""Optional, executable public API audit against the pinned upstream commit."""

import pytest
import torch
from torch.distributions import Normal, Uniform

from robotorchan_reliability import linear_limit_state

pytest.importorskip("robotorchan")


def test_strict_boundary_and_sampling():
    from robotorchan.uq import sample_inputs, threshold_probability

    a = torch.ones(1, dtype=torch.double)
    law = Normal(a[0] * 0, a[0])
    x = sample_inputs(law, 128, method="mc", seed=31)
    b = x[0, 0]

    def g(X):
        return linear_limit_state(X, a, b)

    risk = threshold_probability(g, law, 0, 128, upper=False, seed=31)
    torch.testing.assert_close(risk.probability, (g(x) < 0).double().mean())
    assert risk.probability < (g(x) <= 0).double().mean()
    proposal = Normal(b, a[0])
    tilted = threshold_probability(g, law, 0, 128, upper=False, proposal=proposal, seed=31)
    assert 0 < tilted.effective_sample_size <= 128


def test_botorch_gp_and_constrained_active_learning():
    from botorch.acquisition.analytic import LogExpectedImprovement
    from botorch.models.model import Model
    from robotorchan.acquisition import qStraddle
    from robotorchan.models import SingleTaskGP
    from robotorchan.optim import optimize_acqf
    from robotorchan.uq import (
        FunctionalVarianceReduction,
        smooth_risk_coefficients,
        threshold_probability,
    )

    x = torch.linspace(0, 1, 5, dtype=torch.double)[:, None]
    y = linear_limit_state(x, x.new_ones(1), x.new_tensor(0.5))[:, None]
    gp = SingleTaskGP(x, y).eval()
    assert isinstance(gp, Model)
    improvement = LogExpectedImprovement(gp, best_f=y.max())
    probe = x.new_tensor([[[0.25]]], requires_grad=True)
    (gradient,) = torch.autograd.grad(improvement(probe).sum(), probe)
    assert torch.isfinite(gradient).all()
    mean = gp.posterior(x, observation_noise=False).mean.squeeze(-1)
    coeff = smooth_risk_coefficients(mean, threshold=0, bandwidth=0.1)
    reduction = FunctionalVarianceReduction(gp, x, coeff)
    assert (reduction(x[:, None, :]) >= 0).all()
    law = Uniform(x[0, 0], x[-1, 0])
    risk = threshold_probability(gp, law, 0, 64, upper=False, predictive=True, seed=11)
    assert 0 < risk.probability < 1
    acq = qStraddle(gp, target=0.0)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        candidate, score = optimize_acqf(
            acq,
            bounds=x[[0, -1]],
            q=1,
            num_restarts=2,
            raw_samples=16,
            inequality_constraints=((torch.tensor([0]), x.new_ones(1), 0.75),),
        )
    assert 0.75 - 1e-7 <= candidate.item() <= 1
    assert torch.isfinite(score)


def test_joint_curves():
    from robotorchan.functional import (
        FunctionalData,
        coordinate_posterior,
        make_functional_output_gp,
    )

    x = torch.linspace(0, 1, 4, dtype=torch.double)[:, None]
    t = x[:3, 0]
    gp = make_functional_output_gp(x, FunctionalData(t, x + t)).eval()
    posterior = coordinate_posterior(gp, x[:2], t)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(27)
        paths = posterior.rsample(torch.Size([8]))
    assert paths.shape == (8, 2, 3)
    assert torch.isfinite(paths).all()
    assert posterior.distribution.covariance_matrix.shape == (6, 6)
    with pytest.raises(ValueError, match="outside"):
        coordinate_posterior(gp, x, t + 2)


def test_public_diagnostics_and_costs():
    from botorch.models.cost import AffineFidelityCostModel
    from robotorchan.discovery import list_components
    from robotorchan.models.classification.reliability import max_probability_reliability
    from robotorchan.sensitivity import sobol_indices
    from robotorchan.visualization import prepare_calibration_data
    from robotorchan.workflow import CostBudget

    assert "threshold_probability" in list_components("analysis")
    u = torch.tensor([0.0, 1.0], dtype=torch.double)
    law = Uniform(*u)
    indices = sobol_indices(lambda x: x[:, 0], [law, law], n_samples=64, seed=15)
    assert indices.total_order[1] == 0
    assert max_probability_reliability(u) == 1
    data = prepare_calibration_data(u, u[None] - 1, u[None] + 1, u.new_tensor([0.9]))
    assert data.series[1].y == (1.0,)
    costs = AffineFidelityCostModel(fidelity_weights={1: 4.0}, fixed_cost=1.0)
    budget = CostBudget(total=6)
    budget.reserve("high", costs(u[None]).item())
    assert budget.remaining == 1
    budget.settle("high", 4)
    assert budget.remaining == 2


def test_gaussian_copula_matches_seeded_upstream_sampling():
    from robotorchan.uq import sample_inputs
    from torch.distributions import MultivariateNormal

    from robotorchan_reliability import GaussianCopula

    mean = torch.tensor([1, -2], dtype=torch.double)
    covariance = mean.new_tensor([[4, 1.5], [1.5, 9]])
    joint = MultivariateNormal(mean, covariance_matrix=covariance)
    independent = MultivariateNormal(mean * 0, covariance_matrix=torch.eye(2, dtype=mean.dtype))
    transform = GaussianCopula(
        [Normal(mean[i], covariance[i, i].sqrt()) for i in range(2)],
        latent_correlation=mean.new_tensor([[1, 0.25], [0.25, 1]]),
    )
    u = sample_inputs(independent, 64, seed=72, method="qmc")
    x = sample_inputs(joint, 64, seed=72, method="qmc")
    torch.testing.assert_close(transform.to_physical(u), x, atol=1e-13, rtol=0)
    torch.testing.assert_close(transform.to_standard(x), u, atol=1e-13, rtol=0)


def test_evaluator_tracks_gp_mean_separately():
    from robotorchan.models import SingleTaskGP
    from robotorchan.workflow import CostBudget

    from robotorchan_reliability import EvaluationBudget, Evaluator, ReliabilityProblem

    x = torch.linspace(0, 1, 5, dtype=torch.double)[:, None]
    problem = ReliabilityProblem(1, lambda x: 0.5 - x[..., 0])
    gp = SingleTaskGP(x, problem.limit_state(x)[:, None]).eval()
    ev = Evaluator(
        problem,
        surrogate=lambda x: gp.posterior(x, observation_noise=False).mean.squeeze(-1),
        budget=EvaluationBudget(max_true=1, max_surrogate=2, true_cost=5, surrogate_cost=0.25),
    )
    probe = x.new_tensor([[0.2], [0.7]], requires_grad=True)
    prediction = ev.evaluate(probe, source="surrogate")
    assert prediction.shape == (2,)
    (gradient,) = torch.autograd.grad(prediction.sum(), probe)
    assert torch.isfinite(gradient).all()
    ev.evaluate(probe[0])
    ledger = CostBudget(total=6)
    ledger.record(ev.stats.cost)
    assert ledger.remaining == 0.5
    assert ev.stats.n_true == 1 and ev.stats.n_surrogate == 2


def test_mc_matches_upstream_interior_wilson_interval():
    from robotorchan.uq import threshold_probability

    from robotorchan_reliability import GaussianCopula, MonteCarlo, ReliabilityProblem

    law = Normal(torch.tensor(1.0, dtype=torch.double), torch.tensor(2.0, dtype=torch.double))
    problem = ReliabilityProblem(
        1, lambda x: 3 - x[..., 0], transform=GaussianCopula([law]).to_physical
    )
    actual = MonteCarlo(n_samples=1024, seed=109).run(problem)
    reference = threshold_probability(problem.limit_state, law, 0, 1024, upper=False, seed=109)
    assert 0 < reference.probability < 1
    torch.testing.assert_close(actual.pf, reference.probability, atol=0, rtol=0)
    assert actual.diagnostics["standard_error"] == pytest.approx(reference.standard_error.item())
    torch.testing.assert_close(
        actual.diagnostics["confidence_interval"], reference.confidence_interval, atol=1e-14, rtol=0
    )


def test_design_point_gradient_matches_public_local_sensitivity():
    from robotorchan.sensitivity import local_sensitivity

    from robotorchan_reliability import FORM, GaussianCopula, ReliabilityProblem

    a = torch.tensor([2.0, -1.0], dtype=torch.double)
    transform = GaussianCopula(
        [Normal(a.new_tensor(1), a.new_tensor(2)), Normal(a.new_tensor(-2), a.new_tensor(3))],
        latent_correlation=a.new_tensor([[1, 0.25], [0.25, 1]]),
    )

    def physical(x):
        return linear_limit_state(x, a, a.new_tensor(7))

    problem = ReliabilityProblem(2, physical, transform=transform.to_physical)
    result = FORM().run(problem)
    assert result.converged
    for method in ("autograd", "finite_difference"):
        reference = local_sensitivity(
            lambda u: physical(transform.to_physical(u)),
            result.diagnostics["design_point"],
            method=method,
        )
        torch.testing.assert_close(result.diagnostics["gradient"], reference, atol=1e-10, rtol=0)


def test_importance_against_public_gaussian_proposal():
    from robotorchan.uq import threshold_probability

    from robotorchan_reliability import ImportanceSampling, ReliabilityProblem

    center = torch.tensor([[3.0]], dtype=torch.double)
    law = Normal(center.new_tensor(0.0), center.new_tensor(1.0))
    proposal = Normal(center[0, 0], law.scale)
    problem = ReliabilityProblem(1, lambda x: 3 - x[..., 0], transform=lambda u: u)
    result = ImportanceSampling(centers=center, seed=79, n_samples=2048).run(problem)
    risk = threshold_probability(
        problem.limit_state, law, 0, 2048, upper=False, seed=79, proposal=proposal
    )
    torch.testing.assert_close(result.pf, risk.probability, rtol=1e-12, atol=0)
    assert result.diagnostics["standard_error"] == pytest.approx(
        risk.standard_error.item(), rel=1e-12
    )
    assert result.diagnostics["effective_sample_size"] == pytest.approx(
        risk.effective_sample_size.item(), rel=1e-12
    )


def test_subset_initial_threshold_against_public_input_sampler():
    from robotorchan.uq import sample_inputs

    from robotorchan_reliability import ReliabilityProblem, SubsetSimulation

    problem = ReliabilityProblem(1, lambda x: 5 - x[..., 0], transform=lambda u: u)
    method = SubsetSimulation(n_samples=256, min_chains=32, seed=99, n_replicates=2)
    result = method.run(problem)
    assert result.converged
    info = result.diagnostics
    law = Normal(torch.zeros((), dtype=torch.double), torch.ones((), dtype=torch.double))
    for index, seed in enumerate(info["replicate_seeds"].tolist()):
        u = sample_inputs(law, method.n_samples, method="mc", seed=seed)
        expected = problem.limit_state(u).sort().values[method.min_chains - 1]
        first = info["threshold"][info["replicate"] == index][0]
        torch.testing.assert_close(first, expected, rtol=0, atol=1e-13)


def test_robotorchan_latent_integration_and_validation():
    from statistics import NormalDist

    from robotorchan.models import SingleTaskGP
    from robotorchan.uq import threshold_probability
    from robotorchan.visualization import prepare_calibration_data

    from robotorchan_reliability import (
        BoTorchSurrogate,
        GaussianCopula,
        GPFailureProbability,
        ReliabilityProblem,
    )

    x = torch.linspace(0, 1, 8, dtype=torch.double)[:, None]
    law = Uniform(x[0, 0], x[-1, 0])
    problem = ReliabilityProblem(
        1, lambda x: 0.7 - x[..., 0], transform=GaussianCopula([law]).to_physical
    )
    model = SingleTaskGP(x, 0.7 - x).eval()
    valid = x.new_tensor([[0.19], [0.38], [0.61], [0.79]])
    adapter = BoTorchSurrogate(model)
    result = GPFailureProbability(n_samples=512, batch_size=128, seed=303).run(
        problem, surrogate=adapter, validation_points=valid
    )
    assert result.n_true == 4 and result.n_surrogate == 516
    upstream = threshold_probability(model, law, 0, 512, upper=False, seed=303, predictive=True)
    torch.testing.assert_close(result.pf, upstream.probability, rtol=0, atol=1e-12)
    torch.testing.assert_close(
        result.diagnostics["integration_standard_error"],
        upstream.standard_error,
        rtol=0,
        atol=1e-12,
    )
    pred = adapter.predict(valid)
    half_width = NormalDist().inv_cdf(0.975) * pred.variance.sqrt()
    calibration = prepare_calibration_data(
        problem.limit_state(valid),
        (pred.mean - half_width)[None],
        (pred.mean + half_width)[None],
        x.new_tensor([0.95]),
    )
    assert result.diagnostics["validation_coverage"] == calibration.series[1].y[0]


def test_fitted_robotorchan_gp_joint_draws_with_small_latent_variance():
    from robotorchan.models import SingleTaskGP

    from robotorchan_reliability import BoTorchSurrogate

    x = torch.linspace(0, 1, 12, dtype=torch.double)[:, None]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(77)
        model = SingleTaskGP(x, 0.73 - x, train_Yvar=torch.full_like(x, 1e-6))
        model.fit()
    points = torch.rand((256, 1), generator=torch.Generator().manual_seed(77), dtype=torch.double)
    pred = BoTorchSurrogate(model.eval()).predict(points, n_paths=64, path_seed=78)
    assert pred.samples.shape == (64, 256)
    assert (pred.mean - (0.73 - points[:, 0])).abs().max() < 0.005
    assert (pred.variance > 0).all() and pred.variance.max() < 1e-4


def test_ak_mcs_with_robotorchan_and_straddle_identity():
    from robotorchan.acquisition import qStraddle
    from robotorchan.models import SingleTaskGP

    from robotorchan_reliability import (
        AKMCS,
        BoTorchSurrogate,
        GPFailureProbability,
        ReliabilityProblem,
        u_function,
    )

    initial = torch.linspace(0, 1, 6, dtype=torch.double)[:, None]
    pool = torch.linspace(0.01, 0.99, 37, dtype=torch.double)[:, None]
    problem = ReliabilityProblem(1, lambda x: 0.63 - x[:, 0], transform=torch.special.ndtr)

    def fit(x, y):
        return BoTorchSurrogate(SingleTaskGP(x, y).eval())

    gp = fit(initial, problem.limit_state(initial)[:, None])
    prediction = gp.predict(pool)
    straddle = qStraddle(gp.model, target=0.0, beta=2.0)(pool[:, None, :])
    torch.testing.assert_close(
        straddle, (2 - u_function(prediction)) * prediction.variance.sqrt(), atol=1e-12, rtol=1e-12
    )
    method = AKMCS(
        integration=GPFailureProbability(n_samples=256, seed=9000), criterion="sur", n_additions=2
    )
    r = method.run(problem, fit=fit, initial_points=initial, candidates=pool)
    assert r.status == "success" and r.n_true == 8 and r.n_surrogate == 330
    assert abs(r.pf.item() - 0.37) < 0.1


def test_system_logic_on_upstream_joint_inputs():
    from robotorchan.uq import sample_inputs, threshold_probability
    from torch.distributions import MultivariateNormal

    from robotorchan_reliability import SystemEvent, failure_mask

    cov = torch.tensor([[1, 0.5], [0.5, 1]], dtype=torch.double)
    law = MultivariateNormal(cov.new_zeros(2), cov)
    points = sample_inputs(law, 1024, method="mc", seed=111)
    # The strict lower threshold is equivalent only away from ties.
    assert (points != 0).all()
    for rule, reduce in [("series", torch.amin), ("parallel", torch.amax)]:
        risk = threshold_probability(
            lambda x, reduce=reduce: reduce(x, dim=-1), law, 0.0, 1024, upper=False, seed=111
        )
        actual = SystemEvent(rule)(failure_mask(points)).double().mean()
        assert actual == risk.probability
