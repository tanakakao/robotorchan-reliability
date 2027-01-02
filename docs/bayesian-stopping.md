# Bayesian failure probability and stopping

## Worked example

Install the [audited upstream](upstream-audit.md#reproduce). This example
estimates Pf = 0.27 for a uniform input on [0,1]. It uses U to select
batches, checks convergence after each fit and reserves a separate final
integration design. Tolerances are absolute probability differences.

```python
import torch
from robotorchan.models import SingleTaskGP
from robotorchan_reliability import (
    AKMCS,
    BayesianStopping,
    BoTorchSurrogate,
    EvaluationBudget,
    GPFailureProbability,
    ReliabilityProblem,
)

problem = ReliabilityProblem(1, lambda x: 0.73 - x[:, 0], transform=torch.special.ndtr)
initial = torch.quasirandom.SobolEngine(1, scramble=True, seed=8000).draw_base2(
    4, dtype=torch.double
)
pool = torch.rand(128, 1, generator=torch.Generator().manual_seed(8600), dtype=torch.double)


def fit(x, y):
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.manual_seed(8200)
        model = SingleTaskGP(x, y, train_Yvar=torch.full_like(y, 1e-6))
        model.fit()
    return BoTorchSurrogate(model.eval())


monitor = GPFailureProbability(
    n_samples=256, seed=8700, n_paths=1024, path_seed=8800, confidence_level=0.90
)
rule = BayesianStopping(
    monitor=monitor,
    max_epistemic_radius=0.01,
    max_change=0.005,
    max_integration_se=0.03,
    patience=2,
)
method = AKMCS(
    integration=GPFailureProbability(
        n_samples=512, seed=8300, n_paths=1024, path_seed=8400, confidence_level=0.90
    ),
    n_additions=8,
    batch_size=2,
    min_distance=0.002,
    stopping=rule,
)
with torch.no_grad():
    result = method.run(
        problem,
        initial_points=initial,
        candidates=pool,
        fit=fit,
        budget=EvaluationBudget(max_true=24, max_surrogate=2304),
    )
d = result.diagnostics
print(result.status, result.n_true, result.n_surrogate)
if result.pf is None:
    print(d["error"])
else:
    print(result.pf.item(), d["epistemic_interval"].tolist())
    print(d["integration_standard_error"].item(), d["path_mean_standard_error"].item())
    print(d["monitor_pf"].tolist())
```

## Which uncertainty is which?

Condition on the data and the fitted hyperparameters. For a random latent
function G, define P(G) = Eₓ 1[G(X) ≤ 0]. On an independent fixed grid
x₁,…,xₙ the functional is Pₙ(G) = Σᵢ 1[G(xᵢ) ≤ 0]/n. Its posterior mean
mₙ is the average of the Gaussian marginal failure probabilities qᵢ.
The reported `pf` uses this analytic conditional expectation. For joint
draws G₁,…,Gₛ the S fractions Pₙ(Gⱼ) are IID conditional on this grid
and fitted GP. Keep the same grid within each draw, including all
cross-site dependence. See [joint sampling](gp.md#three-distinct-quantities)
for input shapes, noise handling and the single-batch restriction.

| Quantity | Meaning |
|---|---|
| `epistemic_interval` | Empirical central credible interval for Pₙ(G) on the realized grid |
| `epistemic_standard_deviation` | Sample SD of the S path fractions |
| `path_mean`, `path_mean_standard_error` | Sample average of those fractions and its estimated simulation SE, SD/√S |
| `integration_standard_error` | Sample SD of the n marginal probabilities divided by √n, for integration of the posterior mean |
| `integration_interval` | IID Hoeffding interval for the integrated model expectation |
| `validation_pf_error` | Signed mean of q(x) − 1[g(x) ≤ 0] on separate noiseless held-out points |

The last row measures discrepancy on the validation design. It estimates
model bias under representative independent sampling. A small discrepancy
can hide errors of opposite signs. Also examine coverage and false-safe
fraction. None of the intervals accounts for model misspecification.
The posterior interval describes a finite grid. To assess grid sensitivity,
repeat with independent, larger integration designs. The SE of mₙ does
not describe the integration error of each individual path. Adding it in
quadrature to the path SD has no general justification.

For example, with X and Z independent standard normals and G(x) = Z − x,
P(G) = Φ(−Z) is uniform on [0,1]. The posterior SD tends to 1/√12 as the
grid grows, while the integration SE scales as 1/√(12n). In the
[two-site test](../tests/test_gp.py), identical marginal failure probabilities
of 1/2 give a path fraction of either 0 or 1 for perfectly correlated sites.
Perfect anticorrelation gives 1/2 on every path.

### Finite path counts

At level c set t = (1 − c)/2. Sort the S fractions, discard floor(St)
values at each end and take the two remaining extremes. This retains
at least c of the empirical mass, respects ties and avoids interpolating
between impossible counts. One draw has no sample SD or estimated SE.

For an additional simulation check use the two-sided
Dvoretzky–Kiefer–Wolfowitz inequality. With probability at least c over
the S paths, the empirical and conditional CDFs differ uniformly by at
most ε = √[log(2/(1 − c))/(2S)]. `path_cdf_error_bound` reports ε.
For `epistemic_outer_interval` discard floor(S(t − ε)) at each end when
ε < t. Each strict outside tail then has true conditional mass at most
t on that event. If ε ≥ t, report [0,1] and `path_warning`. This is a
fixed-fit bound on path simulation error. It gives no simultaneous
coverage over repeated checks or guarantee for physical failure.

## When the learner stops

By default [AKMCS](active-learning.md) runs to a fixed budget. With
`stopping=BayesianStopping(...)`, the initial fit and every completed
batch use the same monitor seeds, including the fit at the cap. Keep
these seeds distinct from both final seeds, data generation, fitting and
validation. Common inputs reduce variation in successive differences.
The monitoring GP design must resolve the outer interval tails. For
example, 1024 paths suffice at 90% and 4096 at 95%.

Within the last `patience` fits (at least two), require all of the following.

1. Each outer interval lies strictly inside (0,1). Both endpoints are
   within `max_epistemic_radius` of that fit's analytic grid mean.
2. Each estimated input integration SE is positive and no larger than
   `max_integration_se`. Constant probabilities give no empirical measure
   of integration error. A represented zero cannot trigger convergence.
3. Every successive absolute change of the grid mean is at most
   `max_change`.

Read `monitor_pf`, `monitor_outer_intervals` and `monitor_integration_se`
in fit order. These are model-based checks. They may reject a valid
rare-event model or accept a confidently wrong one. The independent
final integration may give a different estimate or interval. It has no
role in deciding when to stop.

For R completed acquisition batches, monitoring adds (R+1) times the
monitor grid size in surrogate points. Reserve the maximum at the outset,
including [ordinary acquisition and final costs](active-learning.md#selection-and-accounting).
Each path reuses the same posterior evaluation. The dense joint solve
takes O(n³) work plus O(Sn²) to draw paths. Use modest grids. Report
actual charges even on failures.

A passed check followed by successful final integration gives
`converged=True`. At the addition cap without convergence the independent
final evaluation still runs for diagnosis. The result has
`status="not_converged"`, `pf=None` and `diagnostics["final_gp_mean"]`.
Pool exhaustion can prevent this final step. An insufficient upfront
budget returns `budget_exhausted` without spending. A failed model or
validation call returns `failed` even after a positive check.

## Paired stopping benchmark

Run `python benchmarks/stopping.py` with the audited upstream. See the
[frozen plan](benchmark-plan.md#phase-10-fixed-design), [trial CSV](../benchmarks/stopping.csv)
and [summary JSON](../benchmarks/stopping.json). Each row below compares
20 monitored trials with 20 paired fixed-budget U trials. The baseline
used 24 training sites. Both methods shared the same initial designs,
observation errors, candidate pools and final reporting seeds.

| Case | Stops | Early | False stops / stops | Mean training sites | Grid MAE fixed | Grid MAE monitored | 90% grid coverage monitored |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear | 20 | 20 | 0/20 | 18.0 | 0.000059 | 0.000074 | 20/20 |
| Two tails | 20 | 20 | 0/20 | 18.1 | 0.000547 | 0.001187 | 20/20 |
| Heteroscedastic | 0 | 0 | undefined | 24.0 | 0.021836 | 0.021836 | 19/20 |
| Narrow | 8 | 5 | 4/8 | 23.3 | 0.014783 | 0.014798 | 2/20 |

Stops include checks passed at the final fit. Early stops occurred
before the 24-site cap. All 32 nonconverged monitored trials are retained
in the last four columns. The grid MAE uses a separate 4096-point midpoint
approximation of the integrated GP mean against analytic truth. Its
discretization error remains. A false stop means this absolute error
exceeded 0.01 on a declared convergence. The four narrow false stops
(seeds 8001, 8011, 8017 and 8018) all had a training hit. Their model
probabilities ranged from 0.03277 to 0.04753 against 0.02. Two stopped
early. Across all 20 narrow trials the monitored designs missed the
region entirely six times, with three numerical zero estimates at the cap.

Coverage compares the final empirical credible interval with the physical
failure fraction **on exactly the same 512 sites**. Each fraction was
evaluated only after the stopping decision. Narrow-region undercoverage
and false stops show that a tight GP posterior can be wrong. The fitted
model may place the boundary incorrectly even after observing failures.
For these examples, check independent labels and vary designs before
relying on an early stop.

The separate IID reporting estimate differed from exact Pf by more than
0.01 in 10/20 linear stops, 8/20 two-tail stops and 5/8 narrow stops.
The monitor permits integration SE up to 0.03. It cannot enforce a
0.01 total error target. In the worked example the learner stopped with
18 true and 1152 surrogate evaluations. The final mean was 0.26367 and
the 90% empirical interval collapsed to a single fraction, 135/512.
The input integration SE was still 0.01949. Increasing the path count
alone cannot resolve this input sampling error.

All 160 runs matched the planned budgets and selection prefixes. The
mean path discrepancy in each group was below 0.00029 in absolute value.
The 80 monitored runs saved 252 training evaluations in total. Monitoring
took extra surrogate work, raising mean surrogate points from 1536 to
1664 for linear and 2816 for heteroscedastic trials. The JSON reports
paired bootstrap intervals for grid MAE changes (2000 seed resamples,
seed 19). These 20-seed comparisons characterize this design only.
