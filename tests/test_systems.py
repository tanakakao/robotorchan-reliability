"""System structure, shared sampling and accounting."""

import itertools
from dataclasses import replace

import pytest
import torch

from robotorchan_reliability import (
    EvaluationBudget,
    MonteCarlo,
    ReliabilityProblem,
    SobolQMC,
    SystemEvent,
    failure_mask,
)

SERIES = SystemEvent("series")
PARALLEL = SystemEvent("parallel")
K2 = SystemEvent("k_out_of_n", k=2)
CUSTOM = SystemEvent(lambda f: f[0] | (f[1] & f[2]))
METHODS = (
    MonteCarlo(n_samples=256, seed=11, batch_size=19),
    SobolQMC(points_per_scramble=64, n_scrambles=4, seed=11, batch_size=19),
)
PAIR = ReliabilityProblem(1, lambda x: x.expand(-1, 2), transform=lambda u: u, n_components=2)


def test_all_states_and_working_count_convention():
    for n in range(1, 7):
        states = list(itertools.product([False, True], repeat=n))
        failed = torch.tensor(states, dtype=torch.bool)
        assert SERIES(failed).tolist() == list(map(any, states))
        assert PARALLEL(failed).tolist() == list(map(all, states))
        for k in range(1, n + 1):
            rule = SystemEvent("k_out_of_n", k=k)
            assert rule(failed).tolist() == [sum(s) >= n - k + 1 for s in states]
        assert torch.equal(SystemEvent("k_out_of_n", k=1)(failed), PARALLEL(failed))
        assert torch.equal(SystemEvent("k_out_of_n", k=n)(failed), SERIES(failed))


def test_exact_dependent_law_with_boundary_atoms():
    # Four mutually exclusive input states. A zero margin counts as failure.
    g = torch.tensor([[1, 1, 1], [0, 1, 1], [1, 0, -1], [-1, 0, 0]], dtype=torch.double)
    mass = g.new_tensor([0.5, 0.25, 0.125, 0.125])
    failed = failure_mask(g)
    for rule, p in [(SERIES, 0.5), (PARALLEL, 0.125), (K2, 0.25), (CUSTOM, 0.5)]:
        assert mass @ rule(failed).double() == p


@pytest.mark.parametrize("rule", [SERIES, PARALLEL, K2, CUSTOM, SystemEvent(lambda f: f[0] ^ f[1])])
def test_leading_axes_noncontiguous_and_single_point(rule):
    flags = (
        torch.tensor(list(itertools.product([False, True], repeat=3)))
        .reshape(2, 4, 3)
        .transpose(0, 1)
    )
    result = rule(flags)
    assert result.shape == (4, 2) and result.dtype == torch.bool and result.device == flags.device
    for i, j in itertools.product(range(4), range(2)):
        point = rule(flags[i, j])
        assert point.shape == () and result[i, j] == point


def test_general_nonmonotone_logic_cannot_mix_rows():
    # Same number of leading rows as columns.
    f = torch.tensor([[True, False, False], [True, True, False], [False, True, True]])
    assert SystemEvent(lambda x: (x[0] ^ x[1]) & ~x[2])(f).tolist() == [True, False, False]


@pytest.mark.parametrize("method", METHODS)
def test_dependence_with_identical_marginals_and_opposing_events(method):
    scalar = replace(PAIR, n_components=None, limit_state=lambda x: x[:, 0])
    base = method.run(scalar)
    for rule in (SERIES, PARALLEL):
        repeated = method.run(PAIR, system=rule)
        assert repeated.pf == base.pf
        assert (
            repeated.diagnostics["component_failure_counts"].tolist()
            == [base.diagnostics["n_failures"]] * 2
        )
        assert torch.equal(
            repeated.diagnostics["confidence_interval"], base.diagnostics["confidence_interval"]
        )
    opposing = replace(PAIR, limit_state=lambda x: torch.cat((x, -x), dim=-1))
    for rule, p in [(SERIES, 1), (PARALLEL, 0)]:
        r = method.run(opposing, system=rule)
        assert r.pf == p and "warning" in r.diagnostics
        lo, hi = r.diagnostics["confidence_interval"]
        assert lo <= p <= hi and lo < hi
        assert r.diagnostics["component_failure_counts"].sum() == 256


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("rule", [SERIES, PARALLEL, K2, CUSTOM])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_one_shared_model_call_per_batch_with_fixed_design(method, rule, dtype):
    seen = []
    design = torch.tensor([0.3, -0.2, 0.7], dtype=dtype)

    def margins(x, d):
        assert d is design and x.dtype == dtype
        g = d - torch.stack((x[:, 0], x[:, 1], x.sum(-1)), dim=-1)
        seen.append(g)
        return g

    p = ReliabilityProblem(2, margins, design=design, n_components=3, transform=lambda u: 2 * u + 1)
    m = replace(method, dtype=dtype)
    budget = EvaluationBudget(max_true=256, true_cost=0.1, max_cost=25.6)
    r = m.run(p, system=rule, budget=budget)
    assert r.status == "success" and r.converged is None
    assert r.n_true == 256 and r.stats.cost == 25.6 and r.n_surrogate == 0
    assert len(seen) == r.stats.true_calls == (14 if isinstance(m, MonteCarlo) else 16)
    f = failure_mask(torch.cat(seen))
    a, b, c = f.unbind(-1)
    expected = {
        SERIES: a | b | c,
        PARALLEL: a & b & c,
        K2: (a & b) | (b & c) | (a & c),
        CUSTOM: a | (b & c),
    }[rule]
    info = r.diagnostics
    assert info["n_components"] == 3 and info["n_failures"] == expected.sum()
    assert torch.equal(info["component_failure_counts"], f.sum(0))
    assert r.pf == expected.double().mean()
    assert "shared inputs" in r.assumptions
    if rule == K2:
        assert info["k_required_working"] == 2
    if rule == CUSTOM:
        assert info["system_rule"] == "custom"
    if isinstance(m, SobolQMC):
        assert torch.equal(info["replicate_pf"], expected.reshape(4, 64).double().mean(-1))
    other = replace(m, batch_size=256).run(p, system=rule)
    assert r.pf == other.pf
    assert torch.equal(
        info["component_failure_counts"], other.diagnostics["component_failure_counts"]
    )


@pytest.mark.parametrize("method", METHODS)
def test_configuration_and_budget_before_dispatch(method):
    def forbidden(x):
        raise AssertionError("Must not be called.")

    p = replace(PAIR, limit_state=forbidden)
    for bad in (None, "series", SystemEvent("k_out_of_n", k=3)):
        with pytest.raises((TypeError, ValueError)):
            method.run(p, system=bad)
    with pytest.raises(ValueError, match="n_components"):
        method.run(replace(p, n_components=None), system=SERIES)
    with pytest.raises(ValueError, match="transform"):
        method.run(replace(p, transform=None), system=PARALLEL)
    r = method.run(p, system=SERIES, budget=EvaluationBudget(max_true=255))
    assert r.status == "budget_exhausted" and r.n_evaluations == 0 and r.pf is None


@pytest.mark.parametrize("method", METHODS)
def test_failure_accounting(method):
    # Postprocessing errors consume the completed evaluation, without a failed model call.
    r = method.run(PAIR, system=SystemEvent(lambda f: f))
    assert r.status == "failed" and r.n_true == 19 and r.pf is None
    assert r.stats.failed_calls == 0 and "scalar" in r.diagnostics["error"]
    for bad in (lambda x: x, lambda x: torch.cat((x, x * float("nan")), dim=1)):
        r = method.run(replace(PAIR, limit_state=bad), system=SERIES)
        assert r.status == "failed" and r.n_true == 19 and r.stats.failed_calls == 1
        assert r.pf is None and "component_failure_counts" not in r.diagnostics


@pytest.mark.parametrize(
    "rule,k",
    [
        ("any", None),
        ("series", 1),
        ("parallel", 2),
        (lambda f: f[0], 1),
        (None, None),
        ("k_out_of_n", None),
        ("k_out_of_n", False),
        ("k_out_of_n", 0),
        ("k_out_of_n", 1.5),
    ],
)
def test_invalid_rule(rule, k):
    with pytest.raises(ValueError):
        SystemEvent(rule, k=k)


def test_reject_ambiguous_inputs_and_invalid_custom_outputs():
    for x in (torch.tensor(True), torch.empty(1, 0, dtype=torch.bool), torch.ones(3), [False]):
        with pytest.raises((ValueError, TypeError)):
            SERIES(x)
    with pytest.raises(ValueError, match="exceed"):
        K2(torch.tensor([True]))
    f = torch.tensor([[True, False], [True, True]])
    for rule in (lambda f: f[0].double(), lambda f: f[:1], lambda f: (f[0], f[1]), lambda f: True):
        with pytest.raises((ValueError, TypeError)):
            SystemEvent(rule)(f)
