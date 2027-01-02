"""Paired Phase 9 fixed-budget study. See docs/benchmark-plan.md."""

import csv
import json
import math
import platform
import random
import statistics as stats
import subprocess
from pathlib import Path
from time import perf_counter

import botorch
import gpytorch
import torch
from gp import CASES, SEEDS, TRANSFORM
from robotorchan.models import SingleTaskGP

from robotorchan_reliability import (
    AKMCS,
    BoTorchSurrogate,
    EvaluationBudget,
    Evaluator,
    GPFailureProbability,
    ReliabilityProblem,
)

ROOT = Path(__file__).parent
POLICIES = ("random", "sobol", "fixed", "u", "eff", "sur")
ACTIVE = ("u", "eff", "sur")
DISTANCE = 0.002


def designs(seed):
    engine = torch.quasirandom.SobolEngine(1, scramble=True, seed=seed)
    initial = engine.draw_base2(4, dtype=torch.double)
    pool = torch.rand(
        128, 1, dtype=torch.double, generator=torch.Generator().manual_seed(seed + 600)
    )
    valid = torch.rand(
        512, 1, dtype=torch.double, generator=torch.Generator().manual_seed(seed + 500)
    )
    z = torch.randn(24, 1, dtype=torch.double, generator=torch.Generator().manual_seed(seed + 100))
    return engine, initial, pool, valid, z


def variance(case, x):
    return (0.02 + 0.1 * x).square() if case == "heteroscedastic" else torch.full_like(x, 1e-6)


def fit_gp(case, seed, x, y, z):
    var = variance(case, x)
    if case == "heteroscedastic":
        y = y + var.sqrt() * z[: len(x)]
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.manual_seed(seed + 200)
        model = SingleTaskGP(x, y, train_Yvar=var)
        model.fit()
    return BoTorchSurrogate(model.eval())


def trial(case, seed, policy, problem):
    start = perf_counter()
    row = dict(
        case=case,
        seed=seed,
        policy=policy,
        status="failed",
        error="",
        n_true=0,
        n_surrogate=0,
        fit_seconds=0.0,
        fits=0,
    )
    engine, initial, pool, valid, z = designs(seed)
    integration = GPFailureProbability(n_samples=4096, seed=seed + 300, batch_size=256)
    active = policy in ACTIVE
    points = initial

    def fit(x, y):
        nonlocal points
        points = x
        t = perf_counter()
        surrogate = fit_gp(case, seed, x, y, z)
        row["fit_seconds"] += perf_counter() - t
        row["fits"] += 1
        return surrogate

    try:
        with torch.no_grad():
            if active:
                learner = AKMCS(
                    integration=integration,
                    n_additions=8,
                    batch_size=2,
                    min_distance=DISTANCE,
                    criterion=policy,
                )
                result = learner.run(
                    problem,
                    initial_points=initial,
                    candidates=pool,
                    fit=fit,
                    observation_variance=variance(case, pool)[:, 0] if policy == "sur" else None,
                    validation_points=valid,
                    budget=EvaluationBudget(max_true=536, max_surrogate=5120),
                )
            else:
                if policy == "random":
                    extra = pool[:8]
                elif policy == "sobol":
                    extra = engine.draw(8, dtype=torch.double)
                else:
                    extra = (torch.arange(8, dtype=torch.double)[:, None] + 0.5) / 8
                points = torch.cat([initial, extra])
                ev = Evaluator(problem, budget=EvaluationBudget(max_true=24))
                y = ev.evaluate(points)
                row["n_true"] = ev.stats.n_true
                surrogate = fit(points, y[:, None])
                result = integration.run(
                    problem,
                    surrogate=surrogate,
                    validation_points=valid,
                    budget=EvaluationBudget(max_true=512, max_surrogate=4608),
                )
        row["n_true"] += result.n_true
        row["n_surrogate"] += result.n_surrogate
        d = result.diagnostics
        if result.status != "success":
            raise RuntimeError(d["error"])
        nearest = torch.cdist(points[16:], points, compute_mode="donot_use_mm_for_euclid_dist")
        nearest[torch.arange(8), torch.arange(16, 24)] = math.inf
        correct = (
            row["n_true"] == 536
            and row["n_surrogate"] == (5120 if active else 4608)
            and row["fits"] == (5 if active else 1)
            and len(torch.unique(torch.cat((points, valid)), dim=0)) == 536
            and nearest.min().item() > (DISTANCE if active else 0)
        )
        row.update(
            status=result.status,
            valid=correct,
            extra=points[16:, 0].tolist(),
            pf=result.pf.item(),
            plugin_pf=d["plugin_pf"].item(),
            integration_se=d["integration_standard_error"].item(),
            warning=d.get("selection_warning", ""),
            log_scores=d["selected_log_scores"].tolist() if "selected_log_scores" in d else None,
            interval=d["integration_interval"].tolist(),
            missed=bool(((points - 0.43).abs() > 0.01).all()) if case == "narrow" else None,
            **{k: v.item() for k, v in d.items() if k.startswith("validation_")},
        )
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    row.update(cost=row["n_true"] + row["n_surrogate"], seconds=perf_counter() - start)
    return row


def summarize(case, truth, group, baseline):
    ok = [r for r in group if r["status"] == "success"]
    if len(ok) != len(SEEDS):
        return dict(passed=False, failed=len(group) - len(ok))
    errors = [r["pf"] - truth for r in group]
    mae = stats.fmean(map(abs, errors))
    passed = all(r["valid"] for r in group) and (case not in ("linear", "two_tails") or mae < 0.04)
    paired = None
    if all(b["status"] == "success" for b in baseline):
        diffs = [abs(e) - abs(b["pf"] - truth) for e, b in zip(errors, baseline, strict=True)]
        rng = random.Random(19)
        means = [stats.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(2000)]
        q = stats.quantiles(means, n=40, method="inclusive")
        paired = dict(difference=stats.fmean(diffs), bootstrap_95=[q[0], q[-1]])
    return dict(
        passed=passed,
        failed=0,
        truth=truth,
        mae=mae,
        paired_mae_minus_random=paired,
        bias=stats.fmean(errors),
        rmse=math.sqrt(stats.fmean(e**2 for e in errors)),
        absolute_error_quartiles=stats.quantiles(list(map(abs, errors)), method="inclusive"),
        zero_estimates=sum(r["pf"] == 0 for r in group),
        missed=sum(r["missed"] for r in group) if case == "narrow" else None,
        means={
            k: stats.fmean(r[k] for r in group)
            for k in group[0]
            if k.startswith("validation_")
            or k in ("pf", "plugin_pf", "integration_se", "cost", "seconds", "fit_seconds")
        },
    )


def main():
    torch.set_num_threads(1)
    metadata = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        upstream="e0e9e33f916c583689b0339ec31466754d5769a4",
        python=platform.python_version(),
        torch=torch.__version__,
        botorch=botorch.__version__,
        gpytorch=gpytorch.__version__,
        platform=platform.platform(),
        device="cpu",
        threads=1,
        dtype="float64",
        initial=16,
        additions=8,
        pool=128,
        integration=4096,
        validation=512,
        batch_size=2,
        min_distance=DISTANCE,
        seeds=[SEEDS.start, SEEDS.stop - 1],
        bandwidth=2.0,
    )
    results = {}
    rows = []
    for name, (margin, truth) in CASES.items():
        problem = ReliabilityProblem(1, margin, transform=TRANSFORM)
        results[name] = {}
        groups = {}
        for policy in POLICIES:
            group = [trial(name, seed, policy, problem) for seed in SEEDS]
            groups[policy] = group
            rows.extend(group)
            summary = summarize(name, truth, group, groups["random"])
            results[name][policy] = summary
            print(
                name,
                policy,
                summary["passed"],
                summary.get("mae"),
                summary.get("missed"),
                [r["error"] for r in group if r["error"]][:2],
                flush=True,
            )
    with (ROOT / "active_learning.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    report = dict(metadata=metadata, results=results)
    (ROOT / "active_learning.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not all(s["passed"] for group in results.values() for s in group.values()):
        raise SystemExit("Phase 9 gate failed. Inspect active_learning.csv.")


if __name__ == "__main__":
    main()
