"""Post-hoc population-size check on the largest observed Phase 7 relative bias."""

import csv
import json
import statistics as stats

import torch
from rare_events import CASES
from subset import OPTIONS, ROOT, SEEDS

from robotorchan_reliability import EvaluationBudget, ReliabilityProblem, SubsetSimulation


def main():
    torch.set_num_threads(1)
    with (ROOT / "subset.csv").open() as f:
        baseline = {
            int(row["seed"]): float(row["pf"])
            for row in csv.DictReader(f)
            if row["case"] == "linear6"
        }
    g, truth, _ = CASES["linear6"]
    problem = ReliabilityProblem(2, g, transform=lambda u: u)
    options = dict(OPTIONS, n_samples=8000, min_chains=800)
    rows = []
    for seed in SEEDS:
        result = SubsetSimulation(seed=seed, **options).run(
            problem, budget=EvaluationBudget(max_true=1158400)
        )
        rows.append(
            dict(
                seed=seed,
                baseline=baseline[seed],
                status=result.status,
                error=result.diagnostics.get("error"),
                n_true=result.n_true,
                n_surrogate=result.n_surrogate,
                cost=result.stats.cost,
                seconds=result.wall_time_seconds,
                se=result.diagnostics.get("standard_error"),
                pf=result.pf.item() if result.pf is not None else None,
            )
        )
    report = dict(case="linear6", truth=truth, options=options, trials=rows)
    if all(r["status"] == "success" for r in rows):
        values = [r["pf"] for r in rows]
        differences = [(r["pf"] - r["baseline"]) / truth for r in rows]
        report.update(
            mean_pf=stats.mean(values),
            relative_bias=stats.mean(values) / truth - 1,
            sd=stats.stdev(values),
            mean_cost=stats.mean(r["cost"] for r in rows),
            relative_change=stats.mean(differences),
            change_se=stats.stdev(differences) / len(rows) ** 0.5,
        )
    (ROOT / "subset_sensitivity.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print({k: v for k, v in report.items() if k != "trials"})


if __name__ == "__main__":
    main()
