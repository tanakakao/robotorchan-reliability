# Active learning for failure boundaries

The [README example](../README.md#learn-the-failure-boundary) starts with
BoTorch. This example fits the audited [robotorchan model](upstream-audit.md)
on every round. It draws physical candidate sites independently of the
final Monte Carlo sample. The true margin is deterministic.

```python
import torch
from robotorchan.models import SingleTaskGP
from robotorchan_reliability import (
    AKMCS,
    BoTorchSurrogate,
    EvaluationBudget,
    GPFailureProbability,
    ReliabilityProblem,
)

problem = ReliabilityProblem(
    1, lambda x: (x[:, 0] - 0.1) * (0.9 - x[:, 0]), transform=torch.special.ndtr
)
initial = torch.quasirandom.SobolEngine(1, scramble=True, seed=31).draw_base2(4, dtype=torch.double)
pool = torch.rand(128, 1, generator=torch.Generator().manual_seed(32), dtype=torch.double)


def fit(x, y):
    with torch.random.fork_rng(devices=[]), torch.enable_grad():
        torch.manual_seed(33)
        model = SingleTaskGP(x, y, train_Yvar=torch.full_like(y, 1e-6))
        model.fit()
    return BoTorchSurrogate(model.eval())


method = AKMCS(
    integration=GPFailureProbability(n_samples=4096, seed=34, batch_size=256),
    n_additions=8,
    criterion="sur",
    batch_size=2,
    min_distance=0.002,
)
with torch.no_grad():
    result = method.run(
        problem,
        fit=fit,
        initial_points=initial,
        candidates=pool,
        observation_variance=pool.new_full((len(pool),), 1e-6),
        budget=EvaluationBudget(max_true=24, max_surrogate=4608),
    )
if result.pf is None:
    raise RuntimeError(result.diagnostics["error"])
d = result.diagnostics
print(result.pf.item(), d["plugin_pf"].item(), result.n_true, result.n_surrogate)
print(pool[d["selected_indices"]].tolist())
assert result.n_true == 24 and result.n_surrogate == 4608
```

Here X is uniform on [0,1] and exact Pf is 0.2. The GP uses a small
training variance and the same future observation variance for SUR.
Pass known variances in squared physical margin units. The training callback
is responsible for the GP's noise model. Supplying observation_variance
only changes SUR scores. Omit it for noiseless future observations.

## Learning functions

Use the same inclusive event G ≤ 0 as in the [GP guide](gp.md). All three
functions accept a GaussianPrediction and return one score per site.
Let μᵢ and σᵢ denote the latent posterior mean and standard deviation.
Sites with zero variance have known signs and are excluded from selection.

### U-function

Minimize Uᵢ = |μᵢ| / σᵢ. With positive variance the probability of a wrong
sign under the GP is Φ(−Uᵢ). The deterministic limit has U = +∞, including
μ = 0 where the inclusive event is certain. The default criterion is
`"u"`. A small minimum U locates ambiguity on the finite candidate pool.
A large minimum U cannot rule out a missed component.

### Expected feasibility

With `criterion="eff"`, maximize E[(kσᵢ − |Gᵢ|)₊]. The dimensionless
bandwidth k defaults to 2. The expectation has the units of the margin.
It is zero for zero variance. For a = |μ|/σ, l = −a − k and r = k − a,
integrate the two linear pieces against the standard normal law to obtain

```text
EFF/σ = −l [Φ(−a) − Φ(l)] + r [Φ(r) − Φ(−a)] + φ(l) + φ(r) − 2φ(a).
```

Use erfc for lower tails. When a − k ≥ 8 or k < 0.01, cancellation or
underflow can dominate this expression. Instead, factor out φ(a − k)
and integrate each half from its nearer edge using 32 Gauss–Legendre
nodes. For large a − k, truncate each half after a distance of 48/(a − k)
if shorter than k. The relative density has then fallen by at least
exp(−48). A nonpositive result for a nondeterministic site in the
central formula raises a numerical error.

### Stepwise uncertainty reduction

With `criterion="sur"`, maximize the expected decrease in the average
variance of the **pointwise failure indicators**. This objective differs
from the variance of an integrated Pf, which also involves cross-site
indicator covariances. Fit parameters remain fixed during the one-step
lookahead. The actual refit can change them.

The full physical pool of M sites defines an equally weighted empirical
input law. Include all sites in the integral even if some are ineligible
for selection. For standalone scoring request
`surrogate.predict(pool, include_covariance=True)`. Let C be the latent
covariance and τⱼ² the independent future Gaussian observation variance.
The score for observing Yⱼ is

```text
Δⱼ = (1/M) Σᵢ Var[P(Gᵢ ≤ 0 | Yⱼ)]
   = (1/M) Σᵢ [Φ₂(aᵢ, aᵢ; rᵢⱼ) − Φ(aᵢ)²]
aᵢ = −μᵢ/σᵢ
rᵢⱼ = Cᵢⱼ² / [σᵢ² (σⱼ² + τⱼ²)].
```

The first equality follows from total variance. For the second, consider
two conditionally independent realizations of Gᵢ given the same Yⱼ. Their
unconditional correlation is rᵢⱼ. The probability that both fail gives
the second moment of the conditional probability. Deterministic sites
or zero observation variance *including latent variance* contribute zero.

Integrate the derivative of the bivariate normal CDF with respect to
correlation (Plackett's identity) from zero to r. Substituting t = sin θ
gives a smooth integral of exp(−a²/(1 + sin θ))/(2π) from 0 to asin(r).
We use 16-node Gauss–Legendre quadrature with θ = asin(r)(1 − u²)
for u in [0,1] to concentrate nodes near the larger integrand values.
At perfect correlation use Φ(a)Φ(−a) directly. Roundoff above one up to
√ε is treated as perfect correlation. Larger violations fail. Fixed-order
quadrature has no uniform accuracy guarantee in extreme tails. This method
requires O(M²) covariance storage and O(M³) work for the positive
semidefinite check. Use moderate pools and compare sizes. See the
[research survey](research-survey.md) for AK-MCS, EFF and SUR references.

## Selection and accounting

- Supply CPU float64 physical inputs [n,d] for training and [M,d] for
  candidates. Include only feasible sites. A representative pool from the
  physical input law is especially important for SUR. Repeated rows count
  with multiplicity in the empirical law but can only be acquired once.
- The callback receives all accumulated inputs and true margins [n,1]
  and returns a fitted BoTorchSurrogate in evaluation mode. No hidden true
  evaluations should occur in this callback. The caller seeds candidate
  generation and any stochastic fitting, and keeps previous data fixed.
- Select the best available score, then remove that site and neighbors
  within min_distance in physical Euclidean units. This applies across
  batches and against the initial design. Exact duplicates are always
  excluded. Ties use the first eligible row. Choose compatible input scales.
  Scores are held fixed within a batch. This spacing heuristic evaluates
  one-step gains. The last batch may be shorter.
- AKMCS compares EFF and SUR in log space. Use `log=True` to request
  the same natural-log scores from either function. Zero variance gives
  −∞. A selected gain that underflows upon conversion to ordinary units
  triggers `selection_warning`. Check `selected_log_scores` and inspect
  coverage of the failure region.
- Let N be the initial size, A the additions, B the acquisition batch size,
  R = ceil(A/B), V the validation size and I the integration size. A complete
  run costs N + A + V true and R M + I + V surrogate points. The combined
  budget is checked before dispatch. An undersized pool can return
  not_converged after earlier costs, without partially evaluating the
  missing batch. Model errors return failed. Inspect stats and error.
- The method implements fixed-budget adaptive Kriging with a fresh final
  MC design. Result pf is the integrated posterior mean. The traditional
  mean-sign classification fraction is plugin_pf. The independent sample
  avoids reusing the selection pool for error estimates. Validation sites
  must be held out from both training and candidate sets. Successful
  completion has converged=None. No U cutoff or accuracy certificate is
  implied. See [Bayesian stopping](bayesian-stopping.md) for optional monitoring.
- Diagnostics include training_points, training_margins, selected_indices
  in pool order of acquisition, selected_scores in original criterion
  units, rounds_completed and fit_seconds. Integration and validation
  diagnostics retain their [Phase 8 semantics](gp.md).

## Paired benchmark

Run `python benchmarks/active_learning.py` with the audited upstream and
the GP extra. The [plan](benchmark-plan.md#phase-9-fixed-design) fixes the
seeds, noise pairing, reference solutions and gates. See the [trial CSV](../benchmarks/active_learning.csv)
and [summary JSON](../benchmarks/active_learning.json) for timings,
calibration, paired intervals and model versions. All 480 trials passed
the budget, separation and accuracy checks. Each trial uses 16 common
Sobol sites plus eight additions, 512 separate noiseless validation sites
and 4096 IID integration inputs. The three active policies each use four
batches of two and five fits. The three baselines fit once. Including
validation, each trial charges 536 true points and 5120 surrogate points
for active methods or 4608 for baselines.

Mean absolute error of the integrated posterior mean over 20 paired
seeds per problem, with exact Pf in the column headings, was as follows.

| Additions | Linear 0.27 | Two tails 0.20 | Noisy linear 0.27 | Narrow 0.02 | Narrow misses | Narrow zero estimates |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0.004550 | 0.006168 | 0.027142 | 0.020021 | 9 | 2 |
| Sobol | 0.004561 | 0.006168 | 0.028814 | 0.017595 | 6 | 0 |
| Fixed midpoints | 0.004548 | 0.006276 | 0.027167 | 0.020876 | 0 | 0 |
| U | 0.004566 | 0.006042 | 0.023074 | 0.014020 | 6 | 3 |
| EFF | 0.004566 | 0.006042 | 0.023551 | 0.014479 | 6 | 3 |
| SUR | 0.004563 | 0.005999 | 0.022898 | 0.015169 | 7 | 4 |

A miss means all 24 training points lie outside [0.42, 0.44]. The fixed
midpoint 0.4375 always falls inside by construction. Even a training hit
can leave the width poorly resolved. A zero estimate means the integrated
GP probability was numerically zero. It cannot establish safety.

For the narrow problem, the paired 95% bootstrap intervals for the MAE
difference against random were [−0.010261, −0.001294] for U,
[−0.009746, −0.001193] for EFF and [−0.009340, −0.000150] for SUR.
On each other problem all three intervals included zero. These exploratory
intervals use 2000 paired resamples without multiplicity correction. The
nominal 95% latent intervals covered only 83.33%, 84.43% and 82.95% of
held-out narrow margins for U, EFF and SUR respectively. The fractions
of all held-out sites classified safe despite failure were 0.46%, 0.46%
and 0.51%. Integration error alone misses this model risk.

An initial run at `8cb206d` ranked gains in ordinary units. Underflow
produced zero-gain ties in 39 trials, including all 20 linear EFF trials.
Repeating the same design at `e9d9340` with log ranking changed the chosen
sites in those 39 trials. Narrow EFF MAE fell from 0.01914 to 0.01448.
The CSV retains the warnings for conversion back to ordinary units.
All recorded log scores were finite. A separate [quadrature test](../tests/test_learning_functions.py)
checks SUR at 40 standard deviations with four noise levels against
numerical integration to within 0.001 in log units.
