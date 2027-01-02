"""Check the Phase 5 artifact in an isolated environment with OpenTURNS 1.28."""

import json
from pathlib import Path

import openturns as ot


def main() -> None:
    artifact = Path(__file__).resolve().parents[1] / "benchmarks" / "design_point.json"
    for case in json.loads(artifact.read_text())["cases"]:
        k = case["k"]
        g = ot.SymbolicFunction(["x", "y"], [f"3-x+({k})*y^2/2"])
        response = ot.CompositeRandomVector(g, ot.RandomVector(ot.Normal(2)))
        event = ot.ThresholdEvent(response, ot.LessOrEqual(), 0.0)
        optimizer = ot.AbdoRackwitz()
        optimizer.setStartingPoint([0.0, 0.0])
        analysis = ot.SORM(optimizer, event)
        analysis.run()
        result = analysis.getResult()
        assert result.getOptimizationResult().getStatus() == 0
        reference = case["methods"]["sorm_breitung"]
        error = abs(reference["pf"] - result.getEventProbabilityBreitung())
        print(k, result.getSortedCurvatures(), error, g.getEvaluationCallsNumber())
        assert error < 1e-12


if __name__ == "__main__":
    main()
