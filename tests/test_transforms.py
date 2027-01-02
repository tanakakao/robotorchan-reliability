import math

import pytest
import torch
from torch.distributions import Bernoulli, Exponential, Independent, LogNormal, Normal, Uniform

from robotorchan_reliability import GaussianCopula, Rosenblatt, linear_normal, nataf_correlation


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def pair(r):
    return tensor([[1, r], [r, 1]])


NORMAL = Normal(tensor(-1), tensor(2))
LOG = LogNormal(tensor(0.2), tensor(0.6))
FLAT = Uniform(tensor(-2), tensor(1))


def test_independent_quantiles_and_shapes():
    laws = [NORMAL, LOG, FLAT, Exponential(tensor(1.5))]
    transform = GaussianCopula(laws)
    u = torch.linspace(-2, 2, 24, dtype=torch.double).reshape(2, 3, 4)
    x = transform.to_physical(u)
    assert x.shape == u.shape
    for i, law in enumerate(laws):
        torch.testing.assert_close(law.cdf(x[..., i]), torch.special.ndtr(u[..., i]))
    torch.testing.assert_close(transform.to_standard(x), u, atol=1e-13, rtol=0)
    assert transform.log_abs_det_jacobian(u).shape == (2, 3)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_correlated_gaussian_matches_phase_one(dtype):
    mean = torch.tensor([1, -2], dtype=dtype)
    cov = mean.new_tensor([[4, 1.5], [1.5, 9]])
    a, b = mean.new_tensor([2, -1]), mean.new_tensor(7)
    laws = [Normal(mean[i], cov[i, i].sqrt()) for i in range(2)]
    transform = GaussianCopula(laws, latent_correlation=pair(0.25).to(dtype))
    u = mean.new_tensor([[[0.1, 0.3]], [[-1, 1]]])
    x = transform.to_physical(u)
    torch.testing.assert_close(x, mean + u @ torch.linalg.cholesky(cov).mT)
    torch.testing.assert_close(transform.to_standard(x), u)
    jac = torch.autograd.functional.jacobian(transform.to_physical, u[0, 0])
    torch.testing.assert_close(jac @ jac.mT, cov)
    beta = (b - a @ mean) / torch.linalg.vector_norm(jac.mT @ a)
    torch.testing.assert_close(beta, linear_normal(a, b, mean, cov).beta)


def conditional_transform():
    return Rosenblatt(
        [
            lambda x: NORMAL,
            lambda x: LogNormal(x[..., 0].square(), 0.5 + x[..., 0].abs()),
            lambda x: Uniform(x.sum(-1), x.sum(-1) + 2),
        ]
    )


def test_nonlinear_rosenblatt_uses_physical_prefix():
    transform = conditional_transform()
    u = tensor([[[0.25, 0.3, -0.5], [0.75, -0.2, 0]]])
    x = transform.to_physical(u)
    first = 2 * u[..., 0] - 1
    second = (first.square() + (0.5 + first.abs()) * u[..., 1]).exp()
    third = first + second + 2 * torch.special.ndtr(u[..., 2])
    torch.testing.assert_close(x, torch.stack([first, second, third], -1))
    torch.testing.assert_close(transform.to_standard(x), u, atol=1e-13, rtol=0)
    assert transform.log_abs_det_jacobian(u).shape == (1, 2)


@pytest.mark.parametrize(
    "transform",
    [
        GaussianCopula([FLAT, NORMAL, LOG]),
        GaussianCopula(
            [NORMAL, LOG, FLAT],
            latent_correlation=tensor([[1, 0.3, -0.2], [0.3, 1, 0], [-0.2, 0, 1]]),
        ),
        conditional_transform(),
    ],
)
def test_jacobians(transform):
    u = tensor([0.2, -0.3, 0.4]).requires_grad_()
    x = transform.to_physical(u)
    assert torch.autograd.gradcheck(transform.to_physical, (u,))
    assert torch.autograd.gradcheck(transform.to_standard, (x,))
    jac = torch.autograd.functional.jacobian(transform.to_physical, u)
    inverse = torch.autograd.functional.jacobian(transform.to_standard, x)
    torch.testing.assert_close(jac @ inverse, torch.eye(3, dtype=u.dtype), atol=1e-12, rtol=0)
    torch.testing.assert_close(transform.log_abs_det_jacobian(u), jac.logdet(), atol=1e-12, rtol=0)


@pytest.mark.parametrize(
    "left,right",
    [
        (NORMAL, NORMAL),
        (LOG, NORMAL),
        (FLAT, NORMAL),
        (LOG, LOG),
        (FLAT, LOG),
        (FLAT, FLAT),
    ],
)
@pytest.mark.parametrize("target", [-0.25, 0.3])
def test_nataf_by_independent_quadrature(left, right, target):
    # Integrate the independent normal density with Gauss-Legendre on
    # [-6.25, 6.25]^2. All probits remain representable for these correlations.
    k = torch.arange(1, 48, dtype=torch.double)
    off = (k / (4 * k.square() - 1).sqrt()).diag(1)
    nodes, vectors = torch.linalg.eigh(off + off.mT)
    nodes = 6.25 * nodes
    weights = 12.5 * vectors[0].square() * torch.exp(-0.5 * nodes.square()) / math.sqrt(2 * math.pi)
    u = torch.cartesian_prod(nodes, nodes)
    weight = torch.outer(weights, weights).flatten()
    laws = [left, right]
    correlation = nataf_correlation(laws, pair(target))
    transform = GaussianCopula(laws, latent_correlation=correlation)
    x = transform.to_physical(u)
    standardized = (x - torch.stack([law.mean for law in laws])) / torch.stack(
        [law.stddev for law in laws]
    )
    actual = (standardized.mT * weight) @ standardized
    torch.testing.assert_close(actual, pair(target), atol=2e-6, rtol=0)
    torch.testing.assert_close(actual[0, 1], tensor(target), atol=1e-7, rtol=0)


def test_nataf_gradients_and_mixed_scales():
    def run(scale, r):
        physical = torch.eye(2, dtype=r.dtype) + r * tensor([[0, 1], [1, 0]])
        laws = [LOG, LogNormal(tensor(1.2), scale)]
        latent = nataf_correlation(laws, physical)
        return GaussianCopula(laws, latent_correlation=latent).to_physical(tensor([0.5, -0.6]))

    assert torch.autograd.gradcheck(
        run, (tensor(0.9).requires_grad_(), tensor(0.3).requires_grad_())
    )


def test_tails_and_no_clipping():
    transform = GaussianCopula([NORMAL, LOG])
    u = tensor([[40, -40], [-40, 40]])
    torch.testing.assert_close(transform.to_standard(transform.to_physical(u)), u)
    unit = GaussianCopula([Uniform(tensor(0), tensor(1))])
    torch.testing.assert_close(unit.to_standard(unit.to_physical(tensor([-9]))), tensor([-9]))
    for point in (0, 1, 2):
        with pytest.raises(ValueError, match=r"support|CDF"):
            unit.to_standard(tensor([point]))
    with pytest.raises(ValueError, match="tail precision"):
        unit.to_physical(tensor([10]))
    with pytest.raises(ValueError, match="support"):
        transform.to_standard(tensor([0, -1]))


@pytest.mark.parametrize(
    "invalid",
    [
        pair(1),
        pair(1.1),
        pair(math.nan),
        tensor([[1, 0.5], [0, 1]]),
        tensor([[0.9, 0], [0, 1]]),
        tensor([1, 0]),
    ],
)
def test_reject_invalid_correlation(invalid):
    with pytest.raises(ValueError):
        GaussianCopula([NORMAL, LOG], latent_correlation=invalid)
    with pytest.raises(ValueError):
        nataf_correlation([NORMAL, LOG], invalid)


def test_infeasible_calibration():
    with pytest.raises(ValueError, match="pair"):
        nataf_correlation([LOG, LOG], pair(-0.9))
    # Physical equicorrelation is SPD, but calibrated latent rho < -1/2.
    with pytest.raises(ValueError, match=r"latent.*positive definite"):
        nataf_correlation([FLAT] * 3, 1.49 * torch.eye(3, dtype=torch.double) - 0.49)
    with pytest.raises(TypeError, match="supports"):
        nataf_correlation([NORMAL, Exponential(tensor(1))], pair(0.2))


@pytest.mark.parametrize(
    "law",
    [
        Bernoulli(tensor(0.5)),
        Independent(Normal(tensor([0]), tensor([1])), 1),
    ],
)
def test_invalid_distribution(law):
    with pytest.raises(TypeError, match="continuous scalar"):
        GaussianCopula([law]).to_physical(tensor([0]))


def test_invalid_parameters_and_points():
    with pytest.raises(ValueError, match="at least"):
        GaussianCopula([])
    with pytest.raises(ValueError, match="callable"):
        Rosenblatt([])
    with pytest.raises(ValueError, match="parameter"):
        GaussianCopula([Normal(tensor(0), tensor(-1), validate_args=False)]).to_physical(
            tensor([0])
        )
    with pytest.raises(ValueError, match="shape"):
        GaussianCopula([NORMAL]).to_standard(tensor(1))
    with pytest.raises(ValueError, match="finite"):
        GaussianCopula([NORMAL]).to_physical(tensor([math.inf]))
    with pytest.raises(ValueError, match="dtype"):
        GaussianCopula([NORMAL]).to_physical(tensor([0]).float())
    with pytest.raises(ValueError, match="per point"):
        Rosenblatt([lambda x: Normal(tensor([0, 0]), tensor(1))]).to_standard(tensor([0]))


def test_gaussian_conditionals_match_copula():
    rho = -0.45
    conditional = Rosenblatt(
        [
            lambda x: NORMAL,
            lambda x: Normal(4 + 3 * rho * (x[..., 0] + 1) / 2, 3 * math.sqrt(1 - rho**2)),
        ]
    )
    copula = GaussianCopula([NORMAL, Normal(tensor(4), tensor(3))], latent_correlation=pair(rho))
    u = tensor([[0.1, -0.1], [1, 2], [-1, -2]])
    x = copula.to_physical(u)
    torch.testing.assert_close(conditional.to_physical(u), x, atol=1e-13, rtol=0)
    torch.testing.assert_close(conditional.to_standard(x), u, atol=1e-13, rtol=0)
    torch.testing.assert_close(conditional.log_abs_det_jacobian(u), copula.log_abs_det_jacobian(u))


def test_invalid_log_normal_scale_or_tail():
    with pytest.raises(ValueError, match="numerical range"):
        nataf_correlation([LOG, LogNormal(tensor(0), tensor(50))], pair(0.3))
    with pytest.raises(ValueError, match="finite"):
        GaussianCopula([LOG]).to_physical(tensor([2000]))
    with pytest.raises(ValueError, match="support"):
        GaussianCopula([LOG]).to_physical(tensor([-2000]))
