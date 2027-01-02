import math

import pytest
import torch

from robotorchan_reliability import (
    GaussianPrediction,
    expected_feasibility,
    stepwise_uncertainty_reduction,
    u_function,
)


def t(data):
    return torch.tensor(data, dtype=torch.double)


def test_u_and_deterministic_boundary():
    p = GaussianPrediction(t([-2, 0, 1, 3, 0]), t([4, 1, 4, 0, 0]))
    assert u_function(p).tolist() == [1, 0, 0.5, math.inf, math.inf]
    assert expected_feasibility(p)[-2:].tolist() == [0, 0]
    assert p.failure_probability[-1] == 1


@pytest.mark.parametrize("bandwidth", [0.25, 2.0, 4.0])
def test_eff_against_integrated_tent(bandwidth):
    p = GaussianPrediction(t([-2, 0, 1, 4, 15]), t([4, 0.3, 1, 2, 1]))
    sigma = p.variance.sqrt()
    eps = bandwidth * sigma
    y = torch.linspace(-1, 1, 65537, dtype=torch.double)[:, None] * eps
    density = torch.distributions.Normal(p.mean, sigma).log_prob(y).exp()
    reference = torch.trapezoid((eps - y.abs()) * density, y, dim=0)
    torch.testing.assert_close(
        expected_feasibility(p, bandwidth=bandwidth), reference, atol=5e-9, rtol=1e-8
    )
    scaled = GaussianPrediction(-3 * p.mean, 9 * p.variance)
    torch.testing.assert_close(expected_feasibility(scaled), 3 * expected_feasibility(p))
    torch.testing.assert_close(u_function(scaled), u_function(p))


def test_sur_independent_sites_and_perfect_correlation():
    mean = t([-1, 0, 0, 1.5])
    var = t([1, 0, 1, 0.3])
    p = GaussianPrediction(mean, var, covariance=var.diag())
    q = p.failure_probability
    torch.testing.assert_close(
        stepwise_uncertainty_reduction(p), q * (1 - q) / 4, rtol=1e-12, atol=1e-15
    )
    cov = t([[1, -1], [-1, 1]])
    p = GaussianPrediction(t([0, 0]), cov.diagonal(), covariance=cov)
    torch.testing.assert_close(stepwise_uncertainty_reduction(p), t([0.25, 0.25]))
    # For zero mean and unit noise, both latent replicas have correlation 1/2.
    noisy = stepwise_uncertainty_reduction(p, observation_variance=t([1, 1]))
    torch.testing.assert_close(noisy, t([1 / 12, 1 / 12]), rtol=1e-12, atol=1e-15)


def test_sur_against_conditioning_and_integration_over_observations():
    cov = t([[1, -0.4, 0.1], [-0.4, 0.7, 0.3], [0.1, 0.3, 0.5]])
    p = GaussianPrediction(t([-0.3, 1, 0.25]), cov.diagonal(), covariance=cov)
    noise = t([0.05, 0.3, 0.7])
    z = torch.linspace(-10, 10, 32769, dtype=torch.double)[:, None]
    density = torch.exp(-0.5 * z.square()) / math.sqrt(2 * math.pi)
    reference = []
    for j in range(3):
        gain = cov[:, j] / (p.variance[j] + noise[j]).sqrt()
        mu = p.mean + gain * z
        var = p.variance - gain.square()
        conditional = torch.special.ndtr(-mu / var.sqrt())
        residual = torch.trapezoid(density * conditional * (1 - conditional), z, dim=0)
        q = p.failure_probability
        reference.append((q * (1 - q) - residual).mean())
    scores = stepwise_uncertainty_reduction(p, observation_variance=noise)
    torch.testing.assert_close(scores, torch.stack(reference), rtol=1e-11, atol=1e-14)


def test_criterion_gradients():
    x = t([0.1, -1.2]).requires_grad_()
    cov = t([[1.0, 0.3], [0.3, 1.5]]).requires_grad_()
    p = GaussianPrediction(x, cov.diagonal(), covariance=cov)
    for f in [u_function, expected_feasibility, stepwise_uncertainty_reduction]:
        grads = torch.autograd.grad(f(p).sum(), (x, cov), retain_graph=True)
        assert all(torch.isfinite(g).all() and (g != 0).any() for g in grads)


@pytest.mark.parametrize(
    "cov",
    [
        t([1, 2]),
        t([[1, 1], [0, 1]]),
        t([[1, 0], [0, 2]]),
        t([[1, 2], [2, 1]]),
        t([[1, 0], [0, math.nan]]),
    ],
)
def test_invalid_covariance(cov):
    with pytest.raises(ValueError):
        GaussianPrediction(t([0, 0]), t([1, 1]), covariance=cov)


def test_invalid_parameters():
    p = GaussianPrediction(t([1, 2]), t([1, 1]))
    with pytest.raises(ValueError, match="covariance"):
        stepwise_uncertainty_reduction(p)
    for width in (0, -1, math.inf, math.nan, False):
        with pytest.raises(ValueError):
            expected_feasibility(p, bandwidth=width)
    joint = GaussianPrediction(p.mean, p.variance, covariance=p.variance.diag())
    for noise in (t([-1, 1]), t([1]), t([0, math.inf]), t([1, 2]).float()):
        with pytest.raises(ValueError):
            stepwise_uncertainty_reduction(joint, observation_variance=noise)


def test_log_gains_preserve_tail_order_and_deterministic_limit():
    mean = t([60, 50, 40, 0])
    var = t([1, 1, 1, 0])
    p = GaussianPrediction(mean, var, covariance=var.diag())
    for f in [expected_feasibility, stepwise_uncertainty_reduction]:
        scores = f(p, log=True)
        assert -math.inf < scores[0] < scores[1] < scores[2] < 0
        assert scores[-1] == -math.inf
        assert (f(p)[:2] == 0).all()
    torch.testing.assert_close(
        stepwise_uncertainty_reduction(p, log=True)[:3],
        torch.special.log_ndtr(-mean[:3]) - math.log(4),
    )
    # Mills expansion for the nearest edge, 48 standard deviations away.
    ref = (
        -(48**2) / 2
        - math.log(2 * math.pi) / 2
        - 2 * math.log(48)
        + math.log(1 - 3 / 48**2 + 15 / 48**4)
    )
    assert expected_feasibility(p, log=True)[1].item() == pytest.approx(ref, abs=1e-8)


def test_narrow_eff_and_noisy_sur_in_the_tail():
    # Independent integrations, factoring the largest density out of each
    # integral. The SUR gains are too small to represent as float64.
    u = torch.linspace(0, 1, 131073, dtype=torch.double)[:, None]
    mean = t([0, 1, 8, 40])
    var = torch.ones_like(mean)
    p = GaussianPrediction(mean, var)
    width = 1e-5
    z = width * u
    density = (torch.exp(mean * z) + torch.exp(-mean * z)) * torch.exp(-z.square() / 2)
    ref = torch.trapezoid((width - z) * density, z, dim=0).log()
    ref = ref - mean.square() / 2 - math.log(2 * math.pi) / 2
    torch.testing.assert_close(
        expected_feasibility(p, bandwidth=width, log=True), ref, rtol=0, atol=1e-10
    )

    p = GaussianPrediction(t([40] * 4), var, covariance=var.diag())
    r = t([0.01, 0.1, 0.5, 0.9])
    theta = u * torch.asin(r)
    scale = 40**2 / (1 + r)
    integral = torch.trapezoid((scale - 40**2 / (1 + theta.sin())).exp(), theta, dim=0)
    reference = (integral / (8 * math.pi)).log() - scale
    log_sur = stepwise_uncertainty_reduction(p, observation_variance=1 / r - 1, log=True)
    torch.testing.assert_close(log_sur, reference, rtol=0, atol=1e-3)
