import math

import pytest
import torch

from robotorchan_reliability import GaussianPrediction, GPFailureProbability


def t(values):
    return torch.tensor(values, dtype=torch.double)


def test_latent_tail_inclusive_ties_and_deterministic_gradients():
    mu = t([-1, 0, 1, 0, 9]).requires_grad_()
    v = t([0, 0, 0, 4, 1]).requires_grad_()
    p = GaussianPrediction(mu, v).failure_probability
    assert p[:4].tolist() == [1, 1, 0, 0.5]
    assert p[4].item() == pytest.approx(math.erfc(9 / math.sqrt(2)) / 2, abs=0, rel=1e-13)
    dm, dv = torch.autograd.grad(p.sum(), (mu, v))
    assert torch.isfinite(dm).all() and torch.isfinite(dv).all()
    assert dm[:3].tolist() == dv[:3].tolist() == [0] * 3
    assert dm[3].item() == pytest.approx(-1 / math.sqrt(8 * math.pi))


def test_calibration_against_scalar_gaussian_log_density():
    prediction = GaussianPrediction(t([1, -1, 0]), t([1, 4, 1]))
    scores = prediction.calibration(t([0, 2, -3]))
    assert scores["coverage"].item() == pytest.approx(2 / 3)
    assert scores["misclassification"].item() == pytest.approx(2 / 3)
    assert scores["false_safe_fraction"].item() == pytest.approx(1 / 3)
    assert scores["rmse"].item() == pytest.approx(math.sqrt(19 / 3))
    reference = 0.5 * (math.log(2 * math.pi) + (math.log(4) + 1 + 9 / 4 + 9) / 3)
    assert scores["nlpd"].item() == pytest.approx(reference)
    expected = (
        (1 - 0.5 * math.erfc(1 / math.sqrt(2))) ** 2
        + (0.5 * math.erfc(-0.5 / math.sqrt(2))) ** 2
        + 0.25
    ) / 3
    assert scores["brier"].item() == pytest.approx(expected)
    mixed = GaussianPrediction(t([0.0, 0.0]), t([0.0, 1.0]))
    assert "nlpd" not in mixed.calibration(t([0.0, 1.0]))


@pytest.mark.parametrize(
    "mean,var,paths",
    [
        (t([1]), t([-1]), None),
        (t([1]), t([math.nan]), None),
        (t([math.inf]), t([0]), None),
        (t([1]), t([1, 1]), None),
        (t([[1]]), t([[1]]), None),
        (t([1]), t([1]).float(), None),
        (t([]), t([]), None),
        (t([1]), t([1]), t([[1, 2]])),
        (t([1]), t([1]), t([[math.nan]])),
    ],
)
def test_invalid_moments_and_paths(mean, var, paths):
    with pytest.raises(ValueError):
        GaussianPrediction(mean, var, paths)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_samples=1),
        dict(seed=True),
        dict(batch_size=0),
        dict(n_paths=-1),
        dict(n_paths=1),
        dict(path_seed=5),
        dict(n_paths=1, path_seed=7),
        dict(n_paths=4, path_seed=False),
        dict(n_paths=2, path_seed=5, batch_size=3),
    ],
)
def test_invalid_integration_options(kwargs):
    with pytest.raises(ValueError):
        GPFailureProbability(**(dict(seed=7, n_samples=4) | kwargs))


def test_held_out_probability_discrepancy_includes_ties():
    p = GaussianPrediction(t([0, 0, 1]), t([1, 0, 0]))
    assert p.calibration(t([0, 2, 2]))["pf_error"].item() == pytest.approx(1 / 6)
