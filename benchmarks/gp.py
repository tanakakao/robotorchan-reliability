"""Phase 8 held-out calibration and sampling study with the audited upstream."""

import csv
import json
import math
import platform
import statistics
import subprocess
from pathlib import Path
from time import perf_counter

import botorch
import gpytorch
import torch
from robotorchan.models import SingleTaskGP
from torch.distributions import Uniform

from robotorchan_reliability import (
    BoTorchSurrogate,
    EvaluationBudget,
    Evaluator,
    GaussianCopula,
    GPFailureProbability,
    ReliabilityProblem,
)

ROOT = Path(__file__).parent
SEEDS = range(8000, 8020)
LAW = Uniform(torch.tensor(0.0, dtype=torch.double), torch.tensor(1.0, dtype=torch.double))
TRANSFORM = GaussianCopula([LAW]).to_physical
GRID = (torch.arange(4096, dtype=torch.double)[:, None] + 0.5) / 4096


def linear(x):
    return 0.73 - x[..., 0]


CASES = {
    "linear": (linear, 0.27),
    "two_tails": (lambda x: (x[..., 0] - 0.1) * (0.9 - x[..., 0]), 0.20),
    "heteroscedastic": (linear, 0.27),
    "narrow": (lambda x: 0.5 - 1 / (1 + ((x[..., 0] - 0.43) / 0.01) ** 2), 0.02),
}


def trial(name, seed, problem):
    row = dict(case=name, seed=seed, status="failed", error="", n_true=0, n_surrogate=0)
    start = perf_counter()
    try:
        train = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed).draw_base2(
            4, dtype=torch.double
        )
        ev = Evaluator(problem, budget=EvaluationBudget(max_true=16))
        y = ev.evaluate(train)[:, None]
        row["n_true"] = ev.stats.n_true
        if name == "heteroscedastic":
            sd = 0.02 + 0.1 * train
            noise = torch.randn(
                y.shape, dtype=y.dtype, generator=torch.Generator().manual_seed(seed + 100)
            )
            y = y + sd * noise
            variance = sd.square()
        else:
            variance = torch.full_like(y, 1e-6)
        fit_start = perf_counter()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 200)
            model = SingleTaskGP(train, y, train_Yvar=variance)
            model.fit()
        row["fit_seconds"] = perf_counter() - fit_start
        surrogate = BoTorchSurrogate(model.eval())
        row["lengthscale"] = model.covar_module.lengthscale.item()
        valid = torch.rand(
            512, 1, dtype=torch.double, generator=torch.Generator().manual_seed(seed + 500)
        )
        with torch.no_grad():
            method = GPFailureProbability(
                n_samples=256, n_paths=1024, seed=seed + 300, path_seed=seed + 400, batch_size=256
            )
            result = method.run(
                problem,
                surrogate=surrogate,
                validation_points=valid,
                budget=EvaluationBudget(max_true=512, max_surrogate=768),
            )
            d = result.diagnostics
            row["n_true"] += result.n_true
            row["n_surrogate"] += result.n_surrogate
            if result.status != "success":
                raise RuntimeError(d["error"])
            grid = Evaluator(
                problem,
                surrogate=lambda x: surrogate.predict(x).failure_probability,
                budget=EvaluationBudget(max_surrogate=len(GRID)),
            )
            grid_pf = torch.cat(
                [grid.evaluate(x, source="surrogate") for x in GRID.split(256)]
            ).mean()
            row["n_surrogate"] += grid.stats.n_surrogate
            lo, hi = d["integration_interval"].tolist()
            row.update(
                status=result.status,
                pf=result.pf.item(),
                log_pf=d["log_pf"].item(),
                warning=d.get("warning", ""),
                plugin=d["plugin_pf"].item(),
                grid_pf=grid_pf.item(),
                path_mean=d["joint_pf_samples"].mean().item(),
                path_sd=d["joint_pf_samples"].std().item(),
                integration_se=d["integration_standard_error"].item(),
                lower=lo,
                upper=hi,
                **{k: v.item() for k, v in d.items() if k.startswith("validation_")},
            )
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row.update(seconds=perf_counter() - start, cost=row["n_true"] + row["n_surrogate"])
    return row


def summarize(name, rows, truth):
    failed = sum(r["status"] != "success" for r in rows)
    if failed:
        return dict(passed=False, failed=failed, truth=truth)
    stats = {
        k: statistics.fmean(r[k] for r in rows)
        for k in rows[0]
        if k.startswith("validation_")
        or k in ("pf", "plugin", "grid_pf", "path_mean", "path_sd", "integration_se")
    }
    grid_mae = statistics.fmean(abs(r["grid_pf"] - truth) for r in rows)
    valid = all(r["n_true"] == 528 and r["n_surrogate"] == 4864 for r in rows)
    discrepancy = stats["pf"] - stats["grid_pf"]
    path_gap = stats["path_mean"] - stats["pf"]
    valid &= abs(discrepancy) < 0.03 and abs(path_gap) < 0.01
    if name in ("linear", "two_tails"):
        valid &= grid_mae < 0.025
    return dict(
        passed=valid,
        failed=failed,
        truth=truth,
        means=stats,
        grid_mae=grid_mae,
        zero_estimates=sum(r["pf"] == 0 for r in rows),
        integration_bias=discrepancy,
        path_gap=path_gap,
        pf_rmse=math.sqrt(statistics.fmean((r["pf"] - truth) ** 2 for r in rows)),
        pf_quartiles=statistics.quantiles([r["pf"] for r in rows], method="inclusive"),
        grid_inclusion=statistics.mean(r["lower"] <= r["grid_pf"] <= r["upper"] for r in rows),
        interval_width=statistics.fmean(r["upper"] - r["lower"] for r in rows),
    )


def main():
    torch.set_num_threads(1)
    meta = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        upstream="e0e9e33f916c583689b0339ec31466754d5769a4",
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        gpytorch=gpytorch.__version__,
        botorch=botorch.__version__,
        threads=1,
        device="cpu",
        dtype="float64",
        seed_start=SEEDS.start,
        repeats=len(SEEDS),
        train=16,
        integration=256,
        paths=1024,
        validation=512,
        grid=len(GRID),
        confidence_level=0.95,
    )
    rows = []
    results = {}
    for name, (margin, truth) in CASES.items():
        problem = ReliabilityProblem(1, margin, transform=TRANSFORM)
        group = [trial(name, seed, problem) for seed in SEEDS]
        rows.extend(group)
        results[name] = summarize(name, group, truth)
        print(name, results[name], flush=True)
    with (ROOT / "gp.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    report = dict(metadata=meta, results=results)
    (ROOT / "gp.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not all(s["passed"] for s in results.values()):
        raise SystemExit("Phase 8 gate failed. Inspect gp.csv.")


if __name__ == "__main__":
    main()
