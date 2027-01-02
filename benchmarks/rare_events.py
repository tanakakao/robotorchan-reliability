"""Paired, fixed-budget Phase 6 comparison. See docs/benchmark-plan.md."""

import csv
import json
import math
import platform
import random
import statistics as stats
import subprocess
from pathlib import Path

import torch
from design_point import reference

from robotorchan_reliability import (
    EvaluationBudget,
    ImportanceSampling,
    LineSampling,
    MonteCarlo,
    ReliabilityProblem,
    SobolQMC,
)

ROOT = Path(__file__).parent
SEEDS = range(6000, 6128)
N = 4096
BATCH = 1024
LINES = 64


def tail(beta):
    return math.erfc(beta / math.sqrt(2)) / 2


CASES = {
    "tilted4": (lambda x: 4 - 0.96 * x[:, 0] - 0.28 * x[:, 1], tail(4), [[3.84, 1.12]]),
    "linear5": (lambda x: 5 - x[:, 0], tail(5), [[5, 0]]),
    "linear6": (lambda x: 6 - x[:, 0], tail(6), [[6, 0]]),
    "two_tails": (lambda x: 5 - x[:, 0].abs(), 2 * tail(5), [[-5, 0], [5, 0]]),
    "quadratic": (lambda x: 3 - x[:, 0] + 0.2 * x[:, 1] ** 2, reference(0.4, 16384), [[3, 0]]),
}


def trials():
    for name, (g, _, centers) in CASES.items():
        problem = ReliabilityProblem(2, g, transform=lambda u: u)
        for seed in SEEDS:
            opts = dict(seed=seed, batch_size=BATCH)
            for method in (
                MonteCarlo(n_samples=N, **opts),
                SobolQMC(n_scrambles=8, points_per_scramble=512, **opts),
                ImportanceSampling(
                    n_samples=N, centers=torch.tensor(centers, dtype=torch.double), **opts
                ),
                LineSampling(
                    n_lines=LINES,
                    direction=torch.tensor([1.0, 0.0], dtype=torch.double),
                    grid_steps=15,
                    bisections=48 // len(centers),
                    **opts,
                ),
            ):
                r = method.run(problem, budget=EvaluationBudget(max_true=N))
                d = r.diagnostics
                row = dict(
                    case=name,
                    seed=seed,
                    method=r.estimator,
                    status=r.status,
                    error=d.get("error", ""),
                    n_true=r.n_true,
                    n_surrogate=r.n_surrogate,
                    calls=r.stats.true_calls,
                    cost=r.stats.cost,
                    seconds=r.wall_time_seconds,
                    failures=d.get("n_failures"),
                    crossings=d.get("n_crossings"),
                    ess=d.get("effective_sample_size"),
                    event_ess=d.get("event_effective_sample_size"),
                    se=d.get("standard_error"),
                    root_bound=d.get("root_bound"),
                    interval=d.get("interval_method"),
                )
                if r.pf is not None:
                    lo, hi = d["confidence_interval"].tolist()
                    row.update(pf=r.pf.item(), lower=lo, upper=hi)
                yield row


def summarize(group, truth):
    ok = [r for r in group if r["status"] == "success"]
    if len(ok) != len(SEEDS):
        return dict(passed=False, failed=len(SEEDS) - len(ok))
    values = [r["pf"] for r in ok]
    errors = [p - truth for p in values]
    coverage = stats.mean(r["lower"] <= truth <= r["upper"] for r in ok)
    valid = all(
        0 < r["n_true"] == r["cost"] <= N and r["n_surrogate"] == 0 and r["upper"] > 0 for r in ok
    )
    sd = stats.stdev(values)
    bias = stats.fmean(errors)
    method = ok[0]["method"]
    ratio = None
    if method in ("line_sampling", "importance_sampling"):
        if method == "line_sampling" and ok[0]["case"] in ("linear5", "linear6", "two_tails"):
            valid &= max(map(abs, errors)) < 1e-6 * truth
        else:
            ratio = math.sqrt(stats.fmean(r["se"] ** 2 for r in ok)) / sd if sd else 0
            valid &= 0.5 <= ratio <= 2 and abs(bias) <= 4 * sd / math.sqrt(len(ok))
        valid &= coverage >= (0.95 if method == "line_sampling" else 0.85)
    return dict(
        passed=valid,
        failed=0,
        bias=bias,
        relative_bias=bias / truth,
        rmse=math.sqrt(stats.fmean(e**2 for e in errors)),
        mean_pf=stats.fmean(values),
        pf_quartiles=stats.quantiles(values, method="inclusive"),
        coverage=coverage,
        mean_width=stats.fmean(r["upper"] - r["lower"] for r in ok),
        zero_rate=values.count(0) / len(ok),
        mean_cost=stats.fmean(r["cost"] for r in ok),
        se_to_sd=ratio,
        mean_ess=stats.fmean(r["ess"] for r in ok) if ok[0]["ess"] else None,
        mean_event_ess=stats.fmean(r["event_ess"] or 0 for r in ok) if ok[0]["ess"] else None,
    )


def paired(is_rows, line_rows, truth):
    """IS minus line sampling, paired by outer seed."""
    diffs = []
    for a, b in zip(is_rows, line_rows, strict=True):
        assert a["seed"] == b["seed"]
        if a["status"] != "success" or b["status"] != "success":
            return None
        diffs.append(abs(a["pf"] - truth) - abs(b["pf"] - truth))
    rng = random.Random(19)
    boot = [stats.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(2000)]
    q = stats.quantiles(boot, n=40, method="inclusive")
    return dict(mean=stats.fmean(diffs), bootstrap_95=[q[0], q[-1]])


def main():
    torch.set_num_threads(1)
    rows = list(trials())
    with (ROOT / "rare_events.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        platform=platform.platform(),
        torch=torch.__version__,
        python=platform.python_version(),
        device="cpu",
        threads=1,
        dtype="float64",
        batch_size=BATCH,
        budget=N,
        seeds=[SEEDS.start, SEEDS.stop - 1],
        scrambles=8,
        lines=LINES,
        confidence_level=0.95,
        radius=8,
        grid_steps=15,
        direction=[1, 0],
    )
    results = {}
    passed = True
    for name, (_, truth, centers) in CASES.items():
        groups = {
            key: [r for r in rows if r["case"] == name and r["method"] == key]
            for key in ("monte_carlo", "scrambled_sobol", "importance_sampling", "line_sampling")
        }
        summaries = {k: summarize(g, truth) for k, g in groups.items()}
        results[name] = dict(
            truth=truth,
            centers=centers,
            bisections=48 // len(centers),
            methods=summaries,
            paired_mae_is_minus_line=paired(
                groups["importance_sampling"], groups["line_sampling"], truth
            ),
        )
        passed &= all(s["passed"] for s in summaries.values())
    report = json.dumps(dict(metadata=meta, results=results), allow_nan=False, indent=2)
    (ROOT / "rare_events.json").write_text(report + "\n")
    print(report)
    if not passed:
        raise SystemExit("Phase 6 gate failed. Inspect rare_events.csv.")


if __name__ == "__main__":
    main()
