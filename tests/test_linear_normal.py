import math

import pytest
import torch

from robotorchan_reliability import linear_limit_state, linear_normal


@pytest.mark.parametrize("beta", [-2, 0, 1, 2, 3, 4, 5, 10])
def test_standard_normal(beta):
    a = torch.ones(1, dtype=torch.float64)
    result = linear_normal(a, a.new_tensor(beta), a * 0, a[:, None])
    expected = 0.5 * math.erfc(beta / math.sqrt(2))
    assert result.pf.item() == pytest.approx(expected, rel=5e-14, abs=0)
    assert result.log_pf.item() == pytest.approx(math.log(expected), abs=2e-14)
    assert result.beta.item() == beta
    assert result.n_true == result.n_surrogate == 0
    assert result.wall_time_seconds >= 0
    assert result.converged is None and result.status == "success"


def test_correlated_projection_and_gradients():
    # Var(2X - Y) = 4*4 + 9 - 4*1.5 = 19, E(2X - Y) = 4
    a = torch.tensor([2.0, -1.0], dtype=torch.double, requires_grad=True)
    b = a.new_tensor(7.0, requires_grad=True)
    mean = a.new_tensor([1.0, -2.0], requires_grad=True)
    rho = a.new_tensor(1.5, requires_grad=True)

    def probability(a, b, mean, rho):
        covariance = a.new_tensor([[4, 0], [0, 9]]) + rho * a.new_tensor([[0, 1], [1, 0]])
        return linear_normal(a, b, mean, covariance).pf

    assert probability(a, b, mean, rho).item() == pytest.approx(
        math.erfc(3 / math.sqrt(38)) / 2, abs=1e-14
    )
    assert torch.autograd.gradcheck(probability, (a, b, mean, rho))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_limit_state_event_and_batches(dtype):
    a = torch.tensor([1, -1], dtype=dtype)
    b = a.new_tensor(1)
    X = a.new_tensor([[[0, 0], [2, 1], [2, 0]]], requires_grad=True)
    g = linear_limit_state(X, a, b)
    assert g.shape == (1, 3)
    assert (g <= 0).tolist() == [[False, True, True]]
    assert linear_limit_state(X[0, 1], a, b).shape == ()
    g.sum().backward()
    torch.testing.assert_close(X.grad, -a.expand_as(X))
    result = linear_normal(a, b, a * 0, torch.eye(2, dtype=dtype))
    for value in (result.beta, result.log_pf, result.pf):
        assert value.dtype == dtype and value.device == X.device and value.shape == ()


def test_extreme_tail_preserves_log_probability():
    a = torch.ones(1, dtype=torch.double)
    result = linear_normal(a, a.new_tensor(40), a * 0, a[:, None])
    assert result.pf.item() == 0.0
    assert result.log_pf.item() == pytest.approx(-804.6084420137538, abs=1e-12)


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("a", [], "nonempty"),
        ("a", [[1, 2]], "coefficients"),
        ("a", [0, 0], "standard deviation"),
        ("b", [1], "scalar"),
        ("b", math.inf, "finite"),
        ("mean", [math.nan, 0], "finite"),
        ("mean", [[0, 0]], "mean"),
        ("covariance", [1, 1], "covariance"),
        ("covariance", [[1, 0], [1, 1]], "symmetric"),
        ("covariance", [[1, 1], [1, 1]], "positive definite"),
        ("covariance", [[1, 2], [2, 1]], "positive definite"),
    ],
)
def test_invalid_problem(field, value, message):
    args = dict(a=[1, 0], b=1, mean=[0, 0], covariance=[[1, 0], [0, 1]])
    args[field] = value
    with pytest.raises(ValueError, match=message):
        linear_normal(**{k: torch.tensor(v, dtype=torch.double) for k, v in args.items()})


def test_invalid_evaluations():
    a = torch.ones(2, dtype=torch.double)
    b = a.new_tensor(1)
    with pytest.raises(ValueError, match="dtype"):
        linear_limit_state(a.float(), a, b)
    with pytest.raises(TypeError, match="float"):
        linear_limit_state(a.long(), a.long(), b.long())
    with pytest.raises(ValueError, match="shape"):
        linear_limit_state(b, a, b)
    with pytest.raises(ValueError, match="finite"):
        linear_limit_state(a * math.inf, a, b)
    with pytest.raises(FloatingPointError):
        linear_limit_state(a * 1e308, a, b)


def test_two_dimensional_form_reference():
    a = torch.ones(2, dtype=torch.double) / math.sqrt(2)
    result = linear_normal(a, a.new_tensor(3), a * 0, torch.eye(2, dtype=a.dtype))
    assert result.beta.item() == pytest.approx(3, abs=1e-14)
    assert result.pf.item() == pytest.approx(0.5 * math.erfc(3 / math.sqrt(2)), abs=1e-16)
