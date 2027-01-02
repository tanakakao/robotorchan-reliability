"""Paired Phase 10 stopping experiment. See docs/benchmark-plan.md."""

import csv
import json
import platform
import random
import statistics as stats
import subprocess
from pathlib import Path
from time import perf_counter

import botorch
import gpytorch
import torch
from active_learning import DISTANCE, designs, fit_gp
from gp import CASES, GRID, SEEDS, TRANSFORM

from robotorchan_reliability import (
    AKMCS,
    BayesianStopping,
    EvaluationBudget,
    Evaluator,
    GPFailureProbability,
    ReliabilityProblem,
    failure_mask,
)
from robotorchan_reliability.estimators.sampling import _normal_points

ROOT = Path(__file__).parent
LEVEL = 0.9
TOL = 0.01
PARAMS = dict(max_epistemic_radius=TOL, max_change=0.005, max_integration_se=0.03, patience=2)


@torch.no_grad()
def trial(case, seed, monitored):
    start = perf_counter()
    row = dict(case=case, seed=seed, monitored=monitored, status="failed", error="", valid=False)
    margin, truth = CASES[case]
    problem = ReliabilityProblem(1, margin, transform=TRANSFORM)
    _, initial, pool, valid, z = designs(seed)
    final = GPFailureProbability(
        n_samples=512, seed=seed + 300, n_paths=1024, path_seed=seed + 400, confidence_level=LEVEL
    )
    monitor = GPFailureProbability(
        n_samples=256, seed=seed + 700, n_paths=1024, path_seed=seed + 800, confidence_level=LEVEL
    )
    learner = AKMCS(
        integration=final,
        n_additions=8,
        batch_size=2,
        min_distance=DISTANCE,
        stopping=BayesianStopping(monitor=monitor, **PARAMS) if monitored else None,
    )
    surrogate = None

    def fit(x, y):
        nonlocal surrogate
        surrogate = fit_gp(case, seed, x, y, z)
        return surrogate

    try:
        result = learner.run(
            problem,
            initial_points=initial,
            candidates=pool,
            validation_points=valid,
            fit=fit,
            budget=EvaluationBudget(max_true=536, max_surrogate=2816 if monitored else 1536),
        )
        d = result.diagnostics
        row.update(
            n_true=result.n_true,
            n_surrogate=result.n_surrogate,
            fit_seconds=d["fit_seconds"],
            run_seconds=result.wall_time_seconds,
        )
        if result.pf is None and "final_gp_mean" not in d:
            raise RuntimeError(d["error"])
        pf = (result.pf if result.pf is not None else d["final_gp_mean"]).item()
        # Post-decision oracle checks, kept separate from the learner budget.
        oracle = Evaluator(
            problem,
            budget=EvaluationBudget(max_true=512, max_surrogate=len(GRID)),
            surrogate=lambda x: surrogate.predict(x).failure_probability,
        )
        u = _normal_points(512, 1, torch.Generator().manual_seed(final.seed))
        empirical = failure_mask(oracle.evaluate(u, space="standard")).double().mean().item()
        grid = (
            torch.cat([oracle.evaluate(x, source="surrogate") for x in GRID.split(256)])
            .mean()
            .item()
        )
        lo, hi = d["epistemic_interval"].tolist()
        r = d["rounds_completed"]
        stop = result.converged is True
        correct = (
            result.n_true == 528 + 2 * r
            and result.n_surrogate == 1024 + 128 * r + 256 * (r + 1) * monitored
            and oracle.stats.n_true == 512
            and oracle.stats.n_surrogate == 4096
            and (r == 4 or stop)
            and (result.pf is not None) == (stop or not monitored)
        )
        if monitored:
            bounds = d["monitor_outer_intervals"]
            means = d["monitor_pf"]
            se = d["monitor_integration_se"]
            resolved = (
                (bounds[:, 0] > 0)
                & (bounds[:, 1] < 1)
                & (se > 0)
                & (se <= 0.03)
                & ((bounds - means[:, None]).abs().amax(1) <= TOL)
            )
            passes = resolved[1:] & resolved[:-1] & (means.diff().abs() <= 0.005)
            correct = (
                correct
                and len(means) == r + 1
                and not passes[:-1].any()
                and bool(passes[-1]) == stop
            )
            row.update(
                monitor_pf=means.tolist(), monitor_outer=bounds.tolist(), monitor_se=se.tolist()
            )
        row.update(
            status=result.status,
            valid=bool(correct),
            error=d.get("error", ""),
            oracle_true=oracle.stats.n_true,
            oracle_surrogate=oracle.stats.n_surrogate,
            cost=result.stats.cost + oracle.stats.cost,
            stop=stop,
            early=stop and r < 4,
            training=16 + 2 * r,
            indices=d["selected_indices"].tolist(),
            final_gp_mean=pf,
            iid_absolute_error=abs(pf - truth),
            grid_pf=grid,
            grid_absolute_error=abs(grid - truth),
            false_stop=stop and abs(grid - truth) > TOL,
            iid_miss_at_stop=stop and abs(pf - truth) > TOL,
            zero=pf == 0,
            path_error=d["path_mean"].item() - pf,
            path_se=d["path_mean_standard_error"].item(),
            epistemic_sd=d["epistemic_standard_deviation"].item(),
            integration_se=d["integration_standard_error"].item(),
            integration_interval=d["integration_interval"].tolist(),
            empirical=empirical,
            credible_lower=lo,
            credible_upper=hi,
            width=hi - lo,
            covered=lo <= empirical <= hi,
            missed_region=bool(((d["training_points"] - 0.43).abs() > 0.01).all())
            if case == "narrow"
            else None,
            **{k: v.item() for k, v in d.items() if k.startswith("validation_")},
        )
    except Exception as exc:
        row.update(status="failed", valid=False, error=f"{type(exc).__name__}: {exc}")
    row["seconds"] = perf_counter() - start
    return row


def summarize(rows):
    if not all(r["valid"] for r in rows):
        return dict(passed=False, invalid=sum(not r["valid"] for r in rows))
    fixed, adaptive = rows[::2], rows[1::2]
    report = {}
    for label, group in [("fixed", fixed), ("monitored", adaptive)]:
        report[label] = dict(
            counts={
                k: sum(bool(r[k]) for r in group)
                for k in (
                    "stop",
                    "early",
                    "false_stop",
                    "iid_miss_at_stop",
                    "zero",
                    "covered",
                    "missed_region",
                )
            },
            means={
                k: stats.fmean(r[k] for r in group)
                for k in (
                    "training",
                    "n_true",
                    "n_surrogate",
                    "fit_seconds",
                    "seconds",
                    "cost",
                    "grid_absolute_error",
                    "iid_absolute_error",
                    "path_error",
                    "epistemic_sd",
                    "path_se",
                    "integration_se",
                    "width",
                    "validation_coverage",
                    "validation_false_safe_fraction",
                    "validation_pf_error",
                )
            },
            grid_error_quartiles=stats.quantiles(
                [r["grid_absolute_error"] for r in group], method="inclusive"
            ),
        )
    pairs = list(zip(fixed, adaptive, strict=True))
    matched = all(b["indices"] == a["indices"][: len(b["indices"])] for a, b in pairs)
    diffs = [b["grid_absolute_error"] - a["grid_absolute_error"] for a, b in pairs]
    rng = random.Random(19)
    boot = [stats.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(2000)]
    q = stats.quantiles(boot, n=40, method="inclusive")
    passed = matched and all(abs(v["means"]["path_error"]) < 0.005 for v in report.values())
    report.update(
        passed=passed,
        prefix_matched=matched,
        paired_mae_change=stats.fmean(diffs),
        bootstrap_95=[q[0], q[-1]],
    )
    return report


def main():
    torch.set_num_threads(1)
    metadata = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        upstream="e0e9e33f916c583689b0339ec31466754d5769a4",
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        gpytorch=gpytorch.__version__,
        botorch=botorch.__version__,
        device="cpu",
        dtype="float64",
        threads=1,
        seeds=[SEEDS.start, SEEDS.stop - 1],
        level=LEVEL,
        n_paths=1024,
        monitor=256,
        integration=512,
        validation=512,
        pool=128,
        batch_size=2,
        min_distance=DISTANCE,
        initial=16,
        additions=8,
        bootstrap_seed=19,
        bootstrap_samples=2000,
        **PARAMS,
    )
    rows = []
    results = {}
    for case, (_, truth) in CASES.items():
        group = [trial(case, seed, monitored) for seed in SEEDS for monitored in (False, True)]
        rows.extend(group)
        results[case] = dict(truth=truth, **summarize(group))
        print(
            case,
            results[case]["passed"],
            [r["error"] for r in group if not r["valid"]][:2],
            flush=True,
        )
    with (ROOT / "stopping.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "stopping.json").write_text(
        json.dumps(dict(metadata=metadata, results=results), indent=2, allow_nan=False) + "\n"
    )
    if not all(v["passed"] for v in results.values()):
        raise SystemExit("Phase 10 gate failed. Inspect stopping.csv.")


if __name__ == "__main__":
    main()
