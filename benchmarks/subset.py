"""Fixed Phase 7 independent-repetition experiment. Run outside CI."""

import csv
import json
import math
import platform
import statistics as stats
import subprocess
from pathlib import Path

import torch
from rare_events import CASES

from robotorchan_reliability import EvaluationBudget, ReliabilityProblem, SubsetSimulation

ROOT = Path(__file__).parent
SEEDS = range(7000, 7032)
OPTIONS = dict(
    n_samples=2000,
    min_chains=200,
    n_replicates=8,
    max_levels=20,
    batch_size=1024,
    proposal_scale=0.5,
    confidence_level=0.95,
)
BUDGET = EvaluationBudget(max_true=289600)


def trial(case, problem, seed):
    method = SubsetSimulation(seed=seed, **OPTIONS)
    r = method.run(problem, budget=BUDGET)
    info = r.diagnostics
    row = dict(
        case=case,
        seed=seed,
        status=r.status,
        error=info.get("error", ""),
        converged=r.converged,
        n_true=r.n_true,
        n_surrogate=r.n_surrogate,
        calls=r.stats.true_calls,
        cost=r.stats.cost,
        seconds=r.wall_time_seconds,
        completed=info["completed_replicates"],
    )
    for key in (
        "replicate_seeds",
        "replicate",
        "threshold",
        "n_selected",
        "n_chains",
        "accepted",
        "stuck_chains",
    ):
        row[key] = info[key].tolist()
    if r.pf is None:
        return row
    chains = info["n_chains"]
    proposals = method.n_samples - chains[chains > 0]
    valid = (
        r.converged
        and r.n_true == int((method.n_samples - chains).sum()) == r.stats.cost
        and r.n_surrogate == 0
        and r.pf.item() > 0
    )
    products = []
    for i in range(method.n_replicates):
        subset = info["replicate"] == i
        thresholds = info["threshold"][subset]
        counts = info["n_selected"][subset]
        valid &= bool(thresholds[-1] == 0 and (thresholds.diff() < 0).all())
        valid &= chains[subset].tolist() == [0, *counts[:-1].tolist()]
        products.append(math.prod(c / method.n_samples for c in counts.tolist()))
    valid &= products == info["replicate_pf"].tolist()
    valid &= math.isclose(r.pf.item(), stats.fmean(products), rel_tol=1e-13)
    valid &= math.isclose(
        info["standard_error"], stats.stdev(products) / math.sqrt(len(products)), rel_tol=1e-12
    )
    lo, hi = info["confidence_interval"].tolist()
    row.update(
        valid=valid,
        products=products,
        pf=r.pf.item(),
        se=info["standard_error"],
        lower=lo,
        upper=hi,
        acceptance=sum(row["accepted"]) / int(proposals.sum()),
        min_acceptance=info["acceptance_rates"].min().item(),
        levels=len(chains) / method.n_replicates,
    )
    return row


def summarize(rows, truth):
    failed = sum(r["status"] != "success" for r in rows)
    if failed:
        return dict(passed=False, failed=failed, truth=truth)
    seeds = [s for r in rows for s in r["replicate_seeds"]]
    values = [r["pf"] for r in rows]
    bias = stats.fmean(values) / truth - 1
    sd = stats.stdev(values)
    rms_se = math.sqrt(stats.fmean(r["se"] ** 2 for r in rows))
    ratio = rms_se / sd if sd else 0
    return dict(
        passed=all(r["valid"] for r in rows)
        and len(set(seeds)) == len(seeds)
        and abs(bias) <= 0.15
        and 0.5 <= ratio <= 2,
        failed=failed,
        truth=truth,
        mean_pf=stats.fmean(values),
        relative_bias=bias,
        pf_quartiles=stats.quantiles(values, method="inclusive"),
        rmse=math.sqrt(stats.fmean((p - truth) ** 2 for p in values)),
        zero_rate=values.count(0) / len(values),
        sd=sd,
        rms_se=rms_se,
        se_to_sd=ratio,
        reference_inclusion=stats.mean(r["lower"] <= truth <= r["upper"] for r in rows),
        mean_width=stats.fmean(r["upper"] - r["lower"] for r in rows),
        mean_acceptance=stats.fmean(r["acceptance"] for r in rows),
        min_acceptance=min(r["min_acceptance"] for r in rows),
        mean_levels=stats.fmean(r["levels"] for r in rows),
        mean_cost=stats.fmean(r["cost"] for r in rows),
    )


def main():
    torch.set_num_threads(1)
    metadata = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        torch=torch.__version__,
        python=platform.python_version(),
        platform=platform.platform(),
        device="cpu",
        dtype="float64",
        threads=1,
        max_true=BUDGET.max_true,
        seeds=[SEEDS.start, SEEDS.stop - 1],
        **OPTIONS,
    )
    rows = []
    results = {}
    for name, (g, truth, _) in CASES.items():
        problem = ReliabilityProblem(2, g, transform=lambda u: u)
        group = [trial(name, problem, seed) for seed in SEEDS]
        rows.extend(group)
        results[name] = summarize(group, truth)
        print(name, results[name], flush=True)
    with (ROOT / "subset.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    report = dict(metadata=metadata, results=results)
    (ROOT / "subset.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not all(s["passed"] for s in results.values()):
        raise SystemExit("Phase 7 gate failed. Inspect subset.csv.")


if __name__ == "__main__":
    main()
