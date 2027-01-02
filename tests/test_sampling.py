import math
import random
from dataclasses import replace

import pytest
import torch
from torch.distributions import Normal

from robotorchan_reliability import (
    EvaluationBudget,
    GaussianCopula,
    MonteCarlo,
    ReliabilityProblem,
    SobolQMC,
)


def identity(u):
    return u


MC = MonteCarlo(n_samples=256, seed=22)
QMC = SobolQMC(points_per_scramble=32, n_scrambles=8, seed=22)
LINEAR = ReliabilityProblem(1, lambda x: 1 - x[..., 0], transform=identity)


def test_binomial_reference_including_equality():
    # Set the threshold at the third order statistic to force a tie.
    unit = torch.rand(10, 1, dtype=torch.double, generator=torch.Generator().manual_seed(13))
    threshold = torch.special.ndtri(unit).kthvalue(3, dim=0).values[0]
    problem = ReliabilityProblem(1, lambda x: x[..., 0] - threshold, transform=identity)
    result = MonteCarlo(n_samples=10, batch_size=4, seed=13).run(problem)
    assert result.status == "success" and result.converged is None
    assert result.pf.item() == 0.3 and result.diagnostics["n_failures"] == 3
    assert result.stats.true_calls == 3
    assert result.diagnostics["standard_error"] == pytest.approx(math.sqrt(0.21 / 9))
    assert result.diagnostics["interval_method"] == "wilson"
    # scipy.stats.binomtest(3, 10).proportion_ci(method="wilson")
    assert result.diagnostics["confidence_interval"].tolist() == pytest.approx(
        [0.10779126740630102, 0.6032218525388546], abs=1e-14
    )


@pytest.mark.parametrize("level", [0.9, 0.95, 0.99])
@pytest.mark.parametrize("margin", [0, 1])
def test_exact_one_sided_bound(level, margin):
    problem = ReliabilityProblem(
        1, lambda x: torch.full_like(x[..., 0], margin), transform=identity
    )
    result = replace(MC, confidence_level=level).run(problem)
    assert "warning" in result.diagnostics and "standard_error" not in result.diagnostics
    lo, hi = result.diagnostics["confidence_interval"].tolist()
    if margin == 1:
        assert result.pf.item() == lo == 0 and result.beta.item() == math.inf
        assert result.diagnostics["interval_method"] == "exact_upper"
        assert (1 - hi) ** MC.n_samples == pytest.approx(1 - level, abs=1e-14)
    else:
        assert result.pf.item() == hi == 1 and result.beta.item() == -math.inf
        assert result.diagnostics["interval_method"] == "exact_lower"
        assert lo**MC.n_samples == pytest.approx(1 - level, abs=1e-14)


def test_scramble_estimates_against_direct_sobol_draws():
    result = replace(QMC, batch_size=7).run(LINEAR)
    data = result.diagnostics
    seeds = data["scramble_seeds"].tolist()
    assert len(set(seeds)) == QMC.n_scrambles
    estimates = []
    for seed in seeds:
        unit = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed).draw_base2(
            5, dtype=torch.double
        )
        estimates.append((unit >= (1 + math.erf(1 / math.sqrt(2))) / 2).double().mean())
    expected = torch.stack(estimates)
    torch.testing.assert_close(data["replicate_pf"], expected, atol=0, rtol=0)
    assert expected.std() > 0
    assert result.pf.item() == expected.mean().item()
    assert data["standard_error"] == pytest.approx(expected.std().item() / math.sqrt(len(seeds)))
    assert data["interval_method"] == "replicate_hoeffding"
    assert result.stats.true_calls == 40 and result.n_true == 256
    radius = math.sqrt(math.log(40) / (2 * len(seeds)))
    assert data["confidence_interval"].tolist() == pytest.approx([0, result.pf.item() + radius])


@pytest.mark.parametrize("margin", [-1, 1])
def test_qmc_identical_replicates_do_not_claim_certainty(margin):
    problem = ReliabilityProblem(
        1, lambda x: torch.full_like(x[..., 0], margin), transform=identity
    )
    result = QMC.run(problem)
    data = result.diagnostics
    assert data["standard_error"] == 0 and "warning" in data
    assert data["interval_method"] == "replicate_hoeffding"
    lo, hi = data["confidence_interval"].tolist()
    assert 0 <= lo < hi <= 1
    assert hi - lo == pytest.approx(math.sqrt(math.log(40) / 16))


@pytest.mark.parametrize("estimator", [MC, QMC])
def test_reproducibility_and_cost(estimator):
    rng = torch.random.get_rng_state()
    python_state = random.getstate()
    budget = EvaluationBudget(max_true=256, max_cost=25.6, true_cost=0.1)
    seen = []

    def record(x):
        seen.append(x)
        return x[..., 0] + x[..., 1]

    problem = ReliabilityProblem(2, record, transform=identity)
    result = estimator.run(problem, budget=budget)
    assert result.stats.cost == 25.6 and result.n_true == 256 and result.n_surrogate == 0
    assert result.seed == 22 and result.diagnostics["requested_points"] == 256
    original = torch.cat(seen)
    seen.clear()
    again = replace(estimator, batch_size=5).run(problem)
    assert torch.equal(original, torch.cat(seen))
    assert result.pf.item() == again.pf.item()
    seen.clear()
    replace(estimator, seed=23).run(problem)
    assert not torch.equal(original, torch.cat(seen))
    assert torch.equal(rng, torch.random.get_rng_state())
    assert random.getstate() == python_state


@pytest.mark.parametrize("estimator", [MC, QMC])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_transform_design_and_dtype(estimator, dtype):
    d = torch.tensor([3], dtype=dtype)
    transform = GaussianCopula([Normal(d[0], d[0] / 2)])
    problem = ReliabilityProblem(
        1, lambda x, design: design[0] - x[..., 0], design=d, transform=transform.to_physical
    )
    result = replace(estimator, dtype=dtype).run(problem)
    assert result.pf.dtype == torch.float64 and result.diagnostics["input_dtype"] == str(dtype)
    if isinstance(estimator, SobolQMC):
        assert result.pf.item() == 0.5  # A dyadic split in each scrambled net.


@pytest.mark.parametrize("estimator", [MC, QMC])
@pytest.mark.parametrize("budget", [EvaluationBudget(max_true=255), EvaluationBudget(max_cost=255)])
def test_budget_preflight_is_atomic(estimator, budget):
    def forbidden(x):
        pytest.fail("Sampling should have been rejected before any model or transform call.")

    problem = ReliabilityProblem(1, forbidden, transform=forbidden)
    result = replace(estimator, batch_size=16).run(problem, budget=budget)
    assert result.status == "budget_exhausted" and result.n_true == 0
    assert result.pf is None and result.stats.cost == 0
    assert "error" in result.diagnostics


@pytest.mark.parametrize("estimator", [MC, QMC])
def test_failed_batch_retains_accounting_without_partial_estimate(estimator):
    calls = 0

    def model(x):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("solver failure")
        return x[..., 0]

    result = replace(estimator, batch_size=8).run(ReliabilityProblem(1, model, transform=identity))
    assert result.status == "failed" and result.pf is None and result.beta is None
    assert result.n_true == 16 and result.stats.failed_calls == 1
    assert result.diagnostics["error"] == "RuntimeError: solver failure"


@pytest.mark.parametrize("estimator", [MC, QMC])
def test_unsupported_problem(estimator):
    with pytest.raises(ValueError, match="scalar"):
        estimator.run(replace(LINEAR, n_components=1))
    with pytest.raises(ValueError, match="transform"):
        estimator.run(replace(LINEAR, transform=None))


@pytest.mark.parametrize(
    "estimator,options",
    [
        (MC, dict(n_samples=1)),
        (MC, dict(n_samples=2.0)),
        (MC, dict(seed=True)),
        (MC, dict(seed=-1)),
        (MC, dict(confidence_level=1.0)),
        (MC, dict(confidence_level=math.nan)),
        (QMC, dict(batch_size=0)),
        (QMC, dict(n_scrambles=1)),
        (QMC, dict(points_per_scramble=12)),
        (QMC, dict(points_per_scramble=2**31)),
        (QMC, dict(seed=2**32)),
    ],
)
def test_invalid_options(estimator, options):
    with pytest.raises(ValueError):
        replace(estimator, **options)


def test_unsupported_dimensions_and_dtype():
    with pytest.raises(ValueError, match="dimension"):
        QMC.run(replace(LINEAR, dimension=21202))
    with pytest.raises(TypeError, match="dtype"):
        replace(MC, dtype=torch.float16)
