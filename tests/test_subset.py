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
    SubsetSimulation,
)


def identity(x):
    return x


METHOD = SubsetSimulation(n_samples=80, min_chains=10, n_replicates=2, seed=17)
PROBLEM = ReliabilityProblem(1, lambda x: 3 - x[..., 0], transform=identity)


def test_iid_only_with_boundary_and_physical_design():
    design = torch.tensor([1.0], dtype=torch.double)
    law = Normal(design[0], 2 * design[0])
    problem = ReliabilityProblem(
        1,
        lambda x, d: (x[..., 0] > d[0]).double(),
        design=design,
        transform=GaussianCopula([law]).to_physical,
    )
    result = replace(METHOD, n_replicates=5).run(problem)
    info = result.diagnostics
    assert result.converged and result.n_true == 400 and result.n_surrogate == 0
    assert info["threshold"].tolist() == [0.0] * 5 and not len(info["acceptance_rates"])
    seeds = info["replicate_seeds"].tolist()
    assert len(set(seeds)) == 5
    direct = torch.stack([MonteCarlo(n_samples=80, seed=s).run(problem).pf for s in seeds])
    torch.testing.assert_close(info["replicate_pf"], direct, atol=0, rtol=0)
    assert result.pf == direct.mean()
    assert info["standard_error"] == pytest.approx(direct.std().item() / math.sqrt(5))


def test_replay_one_conditional_population_including_rejections():
    # Independently reconstruct all proposals and states, including a partial last step.
    calls = []

    def g(x):
        calls.append(x.clone())
        return 8 - x[:, 0]

    method = replace(METHOD, n_samples=53, min_chains=7, max_levels=2)
    result = method.run(replace(PROBLEM, limit_state=g))
    info = result.diagnostics
    assert result.status == "not_converged" and result.pf is None and not result.converged
    assert "max_levels" in info["error"] and result.n_true == 99
    stream = torch.Generator().manual_seed(info["replicate_seeds"][0].item())

    def normals(n):
        return torch.special.ndtri(torch.rand(n, dtype=torch.double, generator=stream))

    initial = normals(53)
    cutoff = initial.sort(descending=True).values[6]
    active = initial[initial >= cutoff][torch.randperm(7, generator=stream)]
    draws = [active]
    accepts = 0
    for i, n in enumerate([7] * 6 + [4], 1):
        innovation = normals(n)
        proposal = math.sqrt(0.75) * active[:n] + 0.5 * innovation
        torch.testing.assert_close(calls[i][:, 0], proposal, rtol=0, atol=1e-14)
        valid = proposal >= cutoff
        accepts += int(valid.sum())
        active = torch.where(valid, proposal, active[:n])
        draws.append(active)
    population = torch.cat(draws)
    assert len(population) == 53 and (population >= cutoff).all()
    assert 0 < accepts < 46 and info["accepted"].tolist() == [0, accepts]
    assert info["acceptance_rates"].item() == pytest.approx(accepts / 46)
    assert info["threshold"].tolist() == pytest.approx(
        [8 - cutoff.item(), 8 - population.sort(descending=True).values[6].item()]
    )


def test_products_include_tied_states_and_independent_replicate_error():
    result = METHOD.run(PROBLEM)
    info = result.diagnostics
    assert result.status == "success" and result.converged
    assert info["completed_replicates"] == METHOD.n_replicates
    assert "bias" in result.uncertainty
    assert ((info["n_selected"] > 10) & (info["threshold"] > 0)).any()
    assert info["stuck_chains"].max() > 0
    assert result.n_true == int((METHOD.n_samples - info["n_chains"]).sum())
    products = []
    for i in range(METHOD.n_replicates):
        rows = info["replicate"] == i
        levels = info["threshold"][rows]
        assert levels[-1] == 0 and (levels.diff() < 0).all()
        counts = info["n_selected"][rows]
        assert info["n_chains"][rows].tolist() == [0, *counts[:-1].tolist()]
        factors = counts.double() / METHOD.n_samples
        torch.testing.assert_close(info["conditional_probability"][rows], factors)
        products.append(math.prod(factors.tolist()))
    assert info["replicate_pf"].tolist() == products
    assert result.pf.item() == sum(products) / 2
    assert info["standard_error"] == pytest.approx(abs(products[0] - products[1]) / 2)
    assert info["interval_method"] == "replicate_hoeffding"
    radius = math.sqrt(math.log(40) / 4)
    assert info["confidence_interval"].tolist() == pytest.approx([0, result.pf.item() + radius])


def test_batch_and_global_rng_independence():
    py_state = random.getstate()
    state = torch.get_rng_state()
    first = METHOD.run(PROBLEM)
    second = replace(METHOD, batch_size=6).run(PROBLEM)
    assert torch.equal(state, torch.get_rng_state()) and py_state == random.getstate()
    assert first.n_true == second.n_true and first.stats.true_calls < second.stats.true_calls
    assert first.pf == second.pf
    for name, value in first.diagnostics.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, second.diagnostics[name])


def test_all_failures_include_equality_and_unresolved_uncertainty():
    result = METHOD.run(replace(PROBLEM, limit_state=lambda x: x[:, 0] * 0))
    assert result.pf == 1 and result.diagnostics["standard_error"] == 0
    assert "warning" in result.diagnostics
    assert result.diagnostics["confidence_interval"][0] < 1


def test_plateau_returns_no_estimate():
    result = METHOD.run(replace(PROBLEM, limit_state=lambda x: torch.ones_like(x[:, 0])))
    assert result.status == "not_converged" and not result.converged and result.pf is None
    assert result.n_true == 80 and "no progress" in result.diagnostics["error"]


def test_no_accepted_proposal():
    result = replace(METHOD, seed=9, n_samples=100, min_chains=2, proposal_scale=1.0).run(
        replace(PROBLEM, limit_state=lambda x: 100 - x[:, 0])
    )
    assert result.status == "not_converged" and result.pf is None
    assert "no accepted" in result.diagnostics["error"]
    assert result.diagnostics["acceptance_rates"][-1] == 0


def test_budget_charges_one_completed_replicate_without_reporting_partial_mean():
    complete = METHOD.run(PROBLEM)
    info = complete.diagnostics
    total = int((80 - info["n_chains"][info["replicate"] == 0]).sum())
    result = METHOD.run(PROBLEM, budget=EvaluationBudget(true_cost=0.1, max_cost=total / 10))
    assert result.status == "budget_exhausted" and result.n_true == total
    assert result.stats.cost == total / 10 and result.pf is None
    assert result.diagnostics["completed_replicates"] == 1
    assert "standard_error" not in result.diagnostics


def test_zero_budget_and_transform_failure():
    result = METHOD.run(PROBLEM, budget=EvaluationBudget(max_true=0))
    assert result.status == "budget_exhausted" and result.n_true == 0
    assert len(result.diagnostics["threshold"]) == 0 and result.pf is None
    result = METHOD.run(replace(PROBLEM, transform=lambda u: u.float()))
    assert result.status == "failed" and result.n_true == 0 and result.pf is None


def test_model_failure_during_conditional_sampling():
    def g(x):
        if len(x) < 80:
            raise RuntimeError("conditional error")
        return PROBLEM.limit_state(x)

    result = METHOD.run(replace(PROBLEM, limit_state=g))
    assert result.status == "failed" and result.pf is None and result.n_true == 90
    assert result.stats.failed_calls == 1 and "conditional error" in result.diagnostics["error"]
    assert len(result.diagnostics["threshold"]) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(n_samples=2),
        dict(n_samples=80.0),
        dict(min_chains=80),
        dict(min_chains=1),
        dict(n_replicates=1),
        dict(n_replicates=2**32 + 1),
        dict(max_levels=0),
        dict(seed=True),
        dict(seed=-1),
        dict(batch_size=0),
        dict(confidence_level=1.0),
        dict(proposal_scale=0.0),
        dict(proposal_scale=float("nan")),
        dict(proposal_scale=1.1),
        dict(proposal_scale=1e-20),
        dict(proposal_scale=True),
    ],
)
def test_options(kwargs):
    with pytest.raises(ValueError):
        replace(METHOD, **kwargs)


@pytest.mark.parametrize(
    "problem", [replace(PROBLEM, transform=None), replace(PROBLEM, n_components=1)]
)
def test_scalar_problem_required(problem):
    with pytest.raises(ValueError):
        METHOD.run(problem)
