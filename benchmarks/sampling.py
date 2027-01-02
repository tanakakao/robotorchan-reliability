"""Run the predeclared Phase 4 comparison separately from CI."""

import csv
import json
import math
import platform
import random
import statistics
import subprocess
from pathlib import Path

import torch

from robotorchan_reliability import EvaluationBudget, MonteCarlo, ReliabilityProblem, SobolQMC

OUTPUT = Path(__file__).parent
N = 4096
REPEATS = 256
SEED = 4000
BATCH = 512
SCRAMBLES = 8
LEVEL = 0.95


def identity(u):
    return u


CASES = {
    "linear": (
        ReliabilityProblem(1, lambda x: 2 - x[:, 0], transform=identity),
        math.erfc(2 / math.sqrt(2)) / 2,
    ),
    "quadratic": (
        ReliabilityProblem(2, lambda x: 6 - x.square().sum(-1), transform=identity),
        math.exp(-3),
    ),
    "rare": (
        ReliabilityProblem(1, lambda x: 5 - x[:, 0], transform=identity),
        math.erfc(5 / math.sqrt(2)) / 2,
    ),
}


def rows(cases, seed_start, systems):
    for name, (problem, _) in cases.items():
        system = systems[name] if systems is not None else None
        for seed in range(seed_start, seed_start + REPEATS):
            options = dict(seed=seed, batch_size=BATCH, confidence_level=LEVEL)
            for method in (
                MonteCarlo(n_samples=N, **options),
                SobolQMC(n_scrambles=SCRAMBLES, points_per_scramble=N // SCRAMBLES, **options),
            ):
                result = method.run(problem, budget=EvaluationBudget(max_true=N), system=system)
                data = result.diagnostics
                row = dict(
                    case=name,
                    estimator=result.estimator,
                    seed=seed,
                    status=result.status,
                    error=data.get("error", ""),
                    n_true=result.n_true,
                    n_surrogate=result.n_surrogate,
                    cost=result.stats.cost,
                    calls=result.stats.true_calls,
                    seconds=result.wall_time_seconds,
                    failures=data.get("n_failures"),
                    se=data.get("standard_error"),
                    interval=data.get("interval_method"),
                )
                if result.pf is not None:
                    lo, hi = data["confidence_interval"].tolist()
                    row.update(pf=result.pf.item(), lower=lo, upper=hi)
                    if system is not None:
                        row["component_counts"] = data["component_failure_counts"].tolist()
                yield row


def summarize(group, truth, rare):
    ok = [row for row in group if row["status"] == "success"]
    if len(ok) < 2:
        return {"passed": False, "failed": len(group) - len(ok)}
    errors = [row["pf"] - truth for row in ok]
    coverage = statistics.mean(row["lower"] <= truth <= row["upper"] for row in ok)
    bias = statistics.mean(errors)
    threshold = 4 * math.sqrt(truth * (1 - truth) / (N * REPEATS))
    min_coverage = 0.90 if group[0]["estimator"] == "monte_carlo" else 0.95
    calls = (
        math.ceil(N / BATCH)
        if group[0]["estimator"] == "monte_carlo"
        else SCRAMBLES * math.ceil(N / SCRAMBLES / BATCH)
    )
    valid = len(ok) == REPEATS and all(
        row["n_true"] == row["cost"] == N
        and row["n_surrogate"] == 0
        and row["upper"] > 0
        and row["calls"] == calls
        for row in ok
    )
    return dict(
        passed=valid and (rare or (abs(bias) <= threshold and coverage >= min_coverage)),
        failed=len(group) - len(ok),
        truth=truth,
        bias=bias,
        mean_pf=statistics.mean(row["pf"] for row in ok),
        rmse=math.sqrt(statistics.mean(e**2 for e in errors)),
        coverage=coverage,
        mean_width=statistics.mean(row["upper"] - row["lower"] for row in ok),
        zero_rate=statistics.mean(row["failures"] == 0 for row in ok),
        pf_quartiles=statistics.quantiles([row["pf"] for row in ok], method="inclusive"),
    )


def paired_errors(results, case, truth):
    """Paired bootstrap of the difference in mean absolute error (MC minus QMC)."""
    pairs = {}
    for row in results:
        if row["case"] == case and row["status"] == "success":
            pairs.setdefault(row["seed"], {})[row["estimator"]] = abs(row["pf"] - truth)
    differences = [
        pair["monte_carlo"] - pair["scrambled_sobol"] for pair in pairs.values() if len(pair) == 2
    ]
    if len(differences) != REPEATS:
        return None
    rng = random.Random(19)
    boot = [statistics.fmean(rng.choices(differences, k=REPEATS)) for _ in range(2000)]
    quantiles = statistics.quantiles(boot, n=40, method="inclusive")
    return dict(mean=statistics.fmean(differences), bootstrap_95=[quantiles[0], quantiles[-1]])


def run_study(cases, *, stem, seed_start, systems=None, descriptive=(), reference=None):
    torch.set_num_threads(1)
    metadata = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=OUTPUT, text=True).strip(),
        python=platform.python_version(),
        torch=torch.__version__,
        platform=platform.platform(),
        device="cpu",
        threads=torch.get_num_threads(),
        dtype="float64",
        seed_start=seed_start,
        repeats=REPEATS,
        n=N,
        batch_size=BATCH,
        scrambles=SCRAMBLES,
        confidence_level=LEVEL,
    )
    if reference is not None:
        metadata["reference"] = reference
    results = list(rows(cases, seed_start, systems))
    fields = [*dict.fromkeys(k for row in results for k in row)]
    with (OUTPUT / f"{stem}.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    summary = {}
    for name, (_, truth) in cases.items():
        for method in ("monte_carlo", "scrambled_sobol"):
            group = [r for r in results if r["case"] == name and r["estimator"] == method]
            summary[f"{name}/{method}"] = summarize(group, truth, name in descriptive)
    paired = {name: paired_errors(results, name, truth) for name, (_, truth) in cases.items()}
    report = json.dumps(
        dict(metadata=metadata, results=summary, paired_mae_mc_minus_qmc=paired),
        indent=2,
        allow_nan=False,
    )
    (OUTPUT / f"{stem}.json").write_text(report + "\n")
    print(report)
    if not all(case["passed"] for case in summary.values()):
        raise SystemExit(f"Acceptance gate failed. Inspect {stem}.csv.")


if __name__ == "__main__":
    run_study(CASES, stem="sampling", seed_start=SEED, descriptive=("rare",))
