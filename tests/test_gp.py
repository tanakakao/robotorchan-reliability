"""BoTorch-only adapter checks, also run without the upstream package."""

import math
from dataclasses import replace

import pytest
import torch

from robotorchan_reliability import (
    BoTorchSurrogate,
    EvaluationBudget,
    GPFailureProbability,
    ReliabilityProblem,
)

pytest.importorskip("botorch")
from botorch.models import SingleTaskGP
from botorch.models.model import Model
from botorch.posteriors.gpytorch import GPyTorchPosterior
from gpytorch.distributions import MultivariateNormal
from linear_operator.operators import DenseLinearOperator


class OffsetGP(Model):
    """Perfectly correlated latent shift, G(x)=1-x+Z for one Z ~ N(0,1)."""

    num_outputs = 1
    batch_shape = torch.Size()

    def posterior(self, X, *, observation_noise):
        assert observation_noise is False
        mu = 1 - X[:, 0]
        cov = X.new_ones(len(X), len(X))
        return GPyTorchPosterior(MultivariateNormal(mu, DenseLinearOperator(cov)))


def problem():
    return ReliabilityProblem(1, lambda x: 1 - x[..., 0], transform=lambda u: u)


def adapter():
    return BoTorchSurrogate(OffsetGP().eval())


METHOD = GPFailureProbability(seed=123, n_samples=64, n_paths=4096, path_seed=57)


def test_shared_shift_analytic_integral_and_plugin():
    # Averaging over X and Z gives Phi(-1/sqrt(2)). The mean classifier gives Phi(-1).
    method = GPFailureProbability(seed=124, n_samples=32768, batch_size=128)

    def forbidden(x):
        raise AssertionError("No true model call authorized")

    r = method.run(
        replace(problem(), limit_state=forbidden),
        surrogate=adapter(),
        budget=EvaluationBudget(max_true=0, max_surrogate=32768),
    )
    d = r.diagnostics
    assert r.status == "success" and r.n_true == 0 and r.n_surrogate == 32768
    assert r.stats.surrogate_calls == 256 and "joint_pf_samples" not in d
    assert abs(r.pf.item() - math.erfc(0.5) / 2) < 4 * d["integration_standard_error"]
    assert d["plugin_pf"].item() == pytest.approx(math.erfc(1 / math.sqrt(2)) / 2, abs=0.008)
    assert d["integration_interval"][0] < r.pf < d["integration_interval"][1]


def test_joint_draws_preserve_rank_one_and_seed():
    x = torch.tensor([[-1.0], [0.0], [1.0], [1.0]], dtype=torch.double)
    a = adapter()
    state = torch.get_rng_state()
    p = a.predict(x, n_paths=2048, path_seed=71)
    assert p.samples.shape == (2048, 4)
    residual = p.samples - p.mean
    torch.testing.assert_close(residual, residual[:, :1].expand_as(residual), rtol=0, atol=2e-7)
    assert residual[:, 0].std().item() == pytest.approx(1, abs=0.06)
    assert torch.equal(p.samples, a.predict(x, n_paths=2048, path_seed=71).samples)
    assert torch.equal(state, torch.get_rng_state())


def test_path_fractions_match_direct_draws_on_same_design():
    r = METHOD.run(problem(), surrogate=adapter())
    generator = torch.Generator().manual_seed(METHOD.seed)
    x = torch.special.ndtri(torch.rand((64, 1), dtype=torch.double, generator=generator))
    direct = adapter().predict(x, n_paths=4096, path_seed=57)
    pf = (direct.samples <= 0).double().mean(1)
    d = r.diagnostics
    assert r.n_surrogate == 64 and r.stats.surrogate_calls == 1 and r.n_true == 0
    assert torch.equal(d["joint_pf_samples"], pf)
    assert abs(r.pf - pf.mean()) < 4 * pf.std() / math.sqrt(len(pf))
    assert pf.std() > 0.1
    torch.testing.assert_close(
        d["integration_standard_error"], direct.failure_probability.std() / 8
    )
    second = replace(METHOD, path_seed=58).run(problem(), surrogate=adapter())
    assert r.pf == second.pf and not torch.equal(pf, second.diagnostics["joint_pf_samples"])


def test_native_gp_latent_variance_covariance_and_input_gradient():
    t = torch.linspace(0, 1, 5, dtype=torch.double)[:, None]
    gp = SingleTaskGP(t, (0.5 - t), train_Yvar=torch.full_like(t, 0.05)).eval()
    x = t.new_tensor([[0.41], [0.43], [0.65]], requires_grad=True)
    p = BoTorchSurrogate(gp).predict(x, n_paths=16384, path_seed=152)
    latent = gp.posterior(x, observation_noise=False)
    noisy = gp.posterior(x, observation_noise=True)
    torch.testing.assert_close(p.mean, latent.mean[:, 0])
    torch.testing.assert_close(p.variance, latent.variance[:, 0])
    assert (p.variance < noisy.variance[:, 0]).all()
    torch.testing.assert_close(
        torch.cov(p.samples.T), latent.distribution.covariance_matrix, atol=0.0015, rtol=0.05
    )
    grad = torch.autograd.grad(p.failure_probability.sum(), x)[0]
    assert torch.isfinite(grad).all() and (grad > 0).all()


def test_validation_is_physical_and_disjoint_from_integration_accounting():
    physical = torch.linspace(-1, 1, 7, dtype=torch.double)[:, None]
    p = replace(problem(), transform=lambda u: 2 * u + 3)
    method = GPFailureProbability(n_samples=10, batch_size=4, seed=78)
    budget = EvaluationBudget(
        max_true=7, max_surrogate=17, true_cost=3, surrogate_cost=0.5, max_cost=29.5
    )
    r = method.run(p, surrogate=adapter(), validation_points=physical, budget=budget)
    assert r.n_true == 7 and r.n_surrogate == 17 and r.stats.cost == 29.5
    assert r.stats.true_calls == 2 and r.stats.surrogate_calls == 5
    assert r.diagnostics["validation_rmse"] == 0 and r.diagnostics["validation_coverage"] == 1
    assert r.pf == method.run(p, surrogate=adapter()).pf
    for b in (
        replace(budget, max_true=6),
        replace(budget, max_surrogate=16),
        replace(budget, max_cost=29),
    ):
        stopped = method.run(p, surrogate=adapter(), validation_points=physical, budget=b)
        assert (
            stopped.status == "budget_exhausted"
            and stopped.n_evaluations == 0
            and stopped.pf is None
        )


def test_invalid_validation_and_problem():
    for points in [
        torch.ones(3, 2, dtype=torch.double),
        torch.ones(3, 1, dtype=torch.float32),
        torch.ones(1, dtype=torch.double),
    ]:
        with pytest.raises(ValueError):
            METHOD.run(problem(), surrogate=adapter(), validation_points=points)
    for p in [
        replace(problem(), design=torch.ones(1)),
        replace(problem(), n_components=1),
        replace(problem(), transform=None),
    ]:
        with pytest.raises(ValueError):
            METHOD.run(p, surrogate=adapter())
    result = METHOD.run(
        replace(problem(), limit_state=lambda x: x),
        surrogate=adapter(),
        validation_points=torch.ones(2, 1, dtype=torch.double),
    )
    assert result.status == "failed" and result.pf is None and result.stats.failed_calls == 1
    assert result.n_true == result.n_surrogate == 2


def test_model_and_posterior_contracts():
    with pytest.raises(TypeError):
        BoTorchSurrogate(object())
    for attr, value in [("num_outputs", 2), ("batch_shape", torch.Size([2]))]:
        model = OffsetGP()
        setattr(model, attr, value)
        with pytest.raises(ValueError, match="unbatched"):
            BoTorchSurrogate(model)
    with pytest.raises(ValueError, match="eval mode"):
        BoTorchSurrogate(OffsetGP()).predict(torch.ones(3, 1, dtype=torch.double))
    with pytest.raises(ValueError, match="float64"):
        adapter().predict(torch.ones(3, 1, dtype=torch.float32))


@pytest.mark.parametrize(
    "kind", ["wrong_type", "wrong_shape", "indefinite", "negative", "nonfinite"]
)
def test_invalid_posterior_charged_once(kind):
    class BadGP(OffsetGP):
        def posterior(self, X, *, observation_noise):
            if kind == "wrong_type":
                return object()
            n = len(X) + int(kind == "wrong_shape")
            cov = torch.eye(n, dtype=X.dtype)
            if kind == "indefinite":
                cov[0, 1] = cov[1, 0] = 2.0
            if kind == "negative":
                cov[0, 0] = -1.0
            if kind == "nonfinite":
                cov[0, 0] = math.nan
            return GPyTorchPosterior(MultivariateNormal(X.new_zeros(n), DenseLinearOperator(cov)))

    r = METHOD.run(problem(), surrogate=BoTorchSurrogate(BadGP().eval()))
    assert r.pf is None and r.status == "failed" and r.stats.failed_calls == 1
    assert r.n_true == 0 and r.n_surrogate == 64


@pytest.mark.parametrize("offset", [34.0, 50.0])
def test_extreme_tail_retains_log_and_scaled_standard_error(offset):
    p = replace(problem(), transform=lambda x: x - offset)
    r = GPFailureProbability(seed=24, n_samples=128).run(p, surrogate=adapter())
    info = r.diagnostics
    assert r.status == "success" and torch.isfinite(info["log_pf"])
    if offset == 50:
        assert r.pf == 0 and info["log_pf"] < -800
        assert "warning" in info and info["integration_interval"][1] > 0
    else:
        assert 0 < r.pf < 1e-180
        assert info["integration_standard_error"] > 0
        torch.testing.assert_close(info["log_pf"], r.pf.log())


def test_uniform_posterior_law_and_separate_errors():
    # With a single common Z and X standard normal, Pf(Z)=Phi(-Z) is Uniform(0,1).
    p = replace(problem(), transform=lambda u: 1 + u)
    m = GPFailureProbability(seed=55, n_samples=512, n_paths=4096, path_seed=56)
    result = m.run(p, surrogate=adapter())
    d = result.diagnostics
    assert result.pf.item() == pytest.approx(0.5, abs=0.04)
    assert d["epistemic_interval"].tolist() == pytest.approx([0.025, 0.975], abs=0.025)
    sd = d["epistemic_standard_deviation"]
    assert sd.item() == pytest.approx(math.sqrt(1 / 12), abs=0.025)
    assert d["integration_standard_error"].item() == pytest.approx(
        math.sqrt(1 / (12 * 512)), abs=0.001
    )
    assert d["path_mean_standard_error"] == sd / 64
    assert abs(d["path_mean"] - result.pf) < 4 * d["path_mean_standard_error"]
    assert d["path_cdf_error_bound"] == pytest.approx(math.sqrt(math.log(40) / 8192))
    assert "path_warning" not in d
    low, high = d["epistemic_outer_interval"]
    assert low <= d["epistemic_interval"][0] < d["epistemic_interval"][1] <= high
    other = replace(m, path_seed=70).run(p, surrogate=adapter())
    assert result.pf == other.pf
    assert d["integration_standard_error"] == other.diagnostics["integration_standard_error"]
    assert not torch.equal(d["joint_pf_samples"], other.diagnostics["joint_pf_samples"])


def test_atoms_dependence_and_unresolved_path_tails():
    class CoupledGP(OffsetGP):
        sign = 1

        def posterior(self, X, *, observation_noise):
            cov = X.new_tensor([[1, self.sign], [self.sign, 1]])
            return GPyTorchPosterior(MultivariateNormal(X.new_zeros(2), DenseLinearOperator(cov)))

    model = CoupledGP().eval()
    m = replace(METHOD, n_samples=2)
    same = m.run(problem(), surrogate=BoTorchSurrogate(model))
    assert same.diagnostics["epistemic_interval"].tolist() == [0, 1]
    model.sign = -1
    opposite = m.run(problem(), surrogate=BoTorchSurrogate(model))
    assert same.pf == opposite.pf == 0.5
    assert opposite.diagnostics["epistemic_interval"].tolist() == [0.5, 0.5]
    assert opposite.diagnostics["epistemic_standard_deviation"] == 0
    one = replace(m, n_paths=1).run(problem(), surrogate=BoTorchSurrogate(model))
    assert one.diagnostics["epistemic_outer_interval"].tolist() == [0, 1]
    assert "path_warning" in one.diagnostics
    assert "epistemic_standard_deviation" not in one.diagnostics


def test_empirical_and_cdf_guarded_tail_ranks():
    # For level .90 and S=1024, discard 51 and 12 observations per tail.
    method = replace(METHOD, confidence_level=0.9, n_paths=1024)
    d = method.run(problem(), surrogate=adapter()).diagnostics
    ordered = d["joint_pf_samples"].sort().values
    assert torch.equal(d["epistemic_interval"], ordered[[51, -52]])
    assert torch.equal(d["epistemic_outer_interval"], ordered[[12, -13]])
