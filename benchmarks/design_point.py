"""Deterministic FORM/SORM comparison against conditional Gaussian integration."""

import json
import math
import platform
import subprocess
from pathlib import Path

import torch

from robotorchan_reliability import FORM, SORM, ReliabilityProblem


def reference(k: float, panels: int) -> float:
    """Composite Simpson integration over the second standard normal variable."""
    h = 20 / panels

    def integrand(y):
        tail = math.erfc((3 + k * y**2 / 2) / math.sqrt(2)) / 2
        return tail * math.exp(-(y**2) / 2) / math.sqrt(2 * math.pi)

    inner = math.fsum((4 if i % 2 else 2) * integrand(i * h - 10) for i in range(1, panels))
    return h * (integrand(-10) + inner + integrand(10)) / 3


def evaluate(k: float) -> dict:
    truth = reference(k, 16384)
    difference = abs(truth - reference(k, 8192))
    assert difference < 1e-14
    problem = ReliabilityProblem(2, lambda x: 3 - x[0] + k * x[1] ** 2 / 2, transform=lambda u: u)
    methods = {}
    for solver in [FORM(method="hlrf"), FORM(), SORM()]:
        result = solver.run(problem)
        info = result.diagnostics
        key = result.estimator if isinstance(solver, SORM) else info["method"]
        row = dict(
            status=result.status,
            n_true=result.n_true,
            n_surrogate=result.n_surrogate,
            cost=result.stats.cost,
            seconds=result.wall_time_seconds,
            converged=result.converged,
            error=info.get("error"),
        )
        methods[key] = row
        if result.pf is None:
            continue
        pf = result.pf.item()
        row.update(
            pf=pf,
            relative_error=pf / truth - 1,
            beta=info["form_beta"].item(),
            residual=info["residual"].item(),
            stationarity=info["stationarity"].item(),
            iterations=info["iterations"],
            design_point=info["design_point"].tolist(),
        )
        if isinstance(solver, SORM):
            row["curvature"] = info["principal_curvatures"].item()
    return dict(k=k, reference=truth, refinement_change=difference, methods=methods)


if __name__ == "__main__":
    torch.set_num_threads(1)
    cases = [evaluate(k) for k in (0.0, 0.4, -0.1)]
    root = Path(__file__).parent
    metadata = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        python=platform.python_version(),
        torch=torch.__version__,
        platform=platform.platform(),
        device="cpu",
        dtype="float64",
        threads=1,
        tolerance=1e-7,
        max_iterations=80,
        max_backtracks=20,
        seed=None,
    )
    report = json.dumps(dict(metadata=metadata, cases=cases), indent=2, allow_nan=False)
    (root / "design_point.json").write_text(report + "\n")
    print(report)
    for case in cases:
        for name, row in case["methods"].items():
            assert row["converged"] and abs(row["beta"] - 3) <= 1e-5
            assert math.dist(row["design_point"], [3, 0]) < 1e-12
            assert max(row["residual"], row["stationarity"]) < 1e-12
            expected = math.erfc(3 / math.sqrt(2)) / 2
            if name == "sorm_breitung":
                assert abs(row["curvature"] - case["k"]) < 1e-12
                expected /= math.sqrt(1 + 3 * case["k"])
            assert abs(row["pf"] - expected) < 1e-14
