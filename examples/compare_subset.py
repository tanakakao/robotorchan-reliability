"""Standalone OpenTURNS 1.28 comparison for the Phase 7 linear reference."""

import json
import math
import platform
import statistics
from pathlib import Path
from time import perf_counter

import openturns as ot


def trial(seed):
    ot.RandomGenerator.SetSeed(seed)
    margin = ot.SymbolicFunction(["x", "y"], ["5-x"])
    response = ot.CompositeRandomVector(margin, ot.RandomVector(ot.Normal(2)))
    event = ot.ThresholdEvent(response, ot.LessOrEqual(), 0.0)
    sampler = ot.SubsetSampling(event, 2.0, 0.1)
    sampler.setBlockSize(1)
    sampler.setMaximumOuterSampling(2000)
    start = perf_counter()
    data = dict(seed=seed)
    try:
        sampler.run()
        result = sampler.getResult()
        data.update(
            status="success",
            pf=result.getProbabilityEstimate(),
            cv=result.getCoefficientOfVariation(),
            thresholds=list(sampler.getThresholdPerStep()),
        )
    except Exception as exc:
        data.update(status="failed", error=str(exc))
    data.update(n_true=margin.getEvaluationCallsNumber(), seconds=perf_counter() - start)
    return data


if __name__ == "__main__":
    trials = [trial(seed) for seed in range(7000, 7032)]
    report = dict(
        openturns=ot.__version__,
        python=platform.python_version(),
        platform=platform.platform(),
        truth=math.erfc(5 / math.sqrt(2)) / 2,
        n_surrogate=0,
        proposal_range=2.0,
        conditional_target=0.1,
        points_per_level=2000,
        block_size=1,
    )
    if all(row["status"] == "success" for row in trials):
        values = [r["pf"] for r in trials]
        report.update(
            mean_pf=statistics.mean(values),
            sd=statistics.stdev(values),
            mean_cost=statistics.mean(r["n_true"] for r in trials),
        )
    print(report)
    output = Path(__file__).resolve().parents[1] / "benchmarks" / "openturns_subset.json"
    output.write_text(json.dumps(dict(**report, trials=trials), indent=2, allow_nan=False) + "\n")
    if "mean_pf" not in report:
        raise SystemExit("OpenTURNS run failed. Inspect openturns_subset.json.")
