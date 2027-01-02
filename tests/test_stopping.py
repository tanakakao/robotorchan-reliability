from dataclasses import replace

import pytest
import torch

from robotorchan_reliability import AKMCS, BayesianStopping, GPFailureProbability

MONITOR = GPFailureProbability(
    n_samples=64, seed=7, n_paths=1024, path_seed=8, confidence_level=0.9
)
RULE = BayesianStopping(
    monitor=MONITOR, max_epistemic_radius=0.05, max_change=0.02, max_integration_se=0.01
)


def test_consecutive_stable_resolved_uncertainty_required():
    means = torch.tensor([0.2, 0.3, 0.31], dtype=torch.double)
    intervals = means[:, None] + means.new_tensor([-0.04, 0.04])
    se = torch.full_like(means, 0.009)
    assert RULE._satisfied(means, intervals, se)
    assert not replace(RULE, patience=3)._satisfied(means, intervals, se)
    assert not RULE._satisfied(means[:1], intervals[:1], se[:1])
    assert not RULE._satisfied(means, intervals + 0.02, se)
    for invalid in [0.0, 0.011]:
        bad = se.clone()
        bad[1] = invalid
        assert not RULE._satisfied(means, intervals, bad)
    for endpoint in [0.0, 1.0]:
        assert not replace(RULE, max_epistemic_radius=1)._satisfied(
            means, torch.full_like(intervals, endpoint), se
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(max_change=0),
        dict(max_epistemic_radius=1.1),
        dict(max_integration_se=float("nan")),
        dict(patience=1),
        dict(patience=True),
        dict(monitor=None),
        dict(monitor=replace(MONITOR, n_paths=0, path_seed=None)),
        dict(monitor=replace(MONITOR, n_paths=128)),
    ],
)
def test_invalid_stopping_options(kwargs):
    with pytest.raises((TypeError, ValueError)):
        replace(RULE, **kwargs)


def test_monitor_design_and_cap_validation():
    method = AKMCS(
        integration=GPFailureProbability(n_samples=16, seed=9), n_additions=1, stopping=RULE
    )
    for kw in [
        dict(stopping=False),
        dict(stopping=replace(RULE, patience=3)),
        dict(integration=replace(method.integration, seed=8)),
        dict(integration=replace(method.integration, n_paths=50, path_seed=7)),
    ]:
        with pytest.raises((TypeError, ValueError)):
            replace(method, **kw)
