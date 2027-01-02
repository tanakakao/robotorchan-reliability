# Gaussian process failure probability

Use a GP when the physical margin is expensive. The estimate depends on the
training data, hyperparameters and model assumptions. A true evaluation
calls the physical limit state. A surrogate evaluation queries the fixed
GP at one input. A draw from that GP is never counted as a new observation.

## Fit and check an upstream model

Follow the [pinned installation](upstream-audit.md#reproduce) for robotorchan.
The [BoTorch-only example](../README.md#optional-gaussian-process-surrogate)
works without robotorchan. Training is explicit. Use a separate budget for
training and count those observations when comparing workflows.

```python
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

x = torch.linspace(0, 1, 12, dtype=torch.double)[:, None]
problem = ReliabilityProblem(
    1,
    lambda x: 0.73 - x[..., 0],
    transform=GaussianCopula([Uniform(x[0, 0], x[-1, 0])]).to_physical,
)
training = Evaluator(problem, budget=EvaluationBudget(max_true=len(x)))
y = training.evaluate(x)[:, None]
with torch.random.fork_rng(devices=[]):
    torch.manual_seed(20)
    model = SingleTaskGP(x, y, train_Yvar=torch.full_like(y, 1e-4))
    model.fit()
surrogate = BoTorchSurrogate(model.eval())
valid = torch.rand(128, 1, dtype=x.dtype, generator=torch.Generator().manual_seed(21))
method = GPFailureProbability(n_samples=256, seed=22, n_paths=512, path_seed=23)
with torch.no_grad():
    result = method.run(
        problem,
        surrogate=surrogate,
        validation_points=valid,
        budget=EvaluationBudget(max_true=128, max_surrogate=384),
    )
if result.status != "success":
    raise RuntimeError(result.diagnostics["error"])
d = result.diagnostics
print(result.pf.item(), d["plugin_pf"].item(), d["integration_standard_error"].item())
print(d["joint_pf_samples"].std().item(), d["validation_coverage"].item())
assert training.stats.n_true + result.n_true == 140 and result.n_surrogate == 384
```

The example uses known training variance to regularize the fit. Use the
actual measurement variances when known. Fit the signed margin in physical
coordinates, with the same input convention and threshold as the problem.
Use a scalar callable g(x) with any fixed design already bound. Models in
training mode, model batches, multiple outputs, explicit design vectors and
non-Gaussian posterior wrappers are unsupported. No automatic output
selection, conversion to another device or refitting occurs.

## Three distinct quantities

For a physical input x the adapter calls
`model.posterior(x, observation_noise=False)` on CPU float64 [n,d] points.
It requires an unbatched scalar GPyTorchPosterior, reads the public
covariance operator's diagonal before GPyTorch's variance floor and maps
the [n,1] mean to [n]. GaussianPrediction holds these latent moments.
The event concerns the latent margin, excluding future measurement noise.

1. **Integrated posterior mean**. Let μᵢ and vᵢ be the GP mean and variance
   at xᵢ = T(uᵢ) for independent standard normal uᵢ. For vᵢ > 0,
   qᵢ = Φ(−μᵢ/√vᵢ). At vᵢ = 0 use 1[μᵢ ≤ 0]. The result's pf is the mean
   of qᵢ. The implementation uses log_ndtr and reports `log_pf` via
   logsumexp, including when ordinary probabilities underflow. Inspect
   warnings and bounds at zero. A zero estimate cannot establish safety.
2. **Plug-in fraction**. `plugin_pf` is the fraction of μᵢ ≤ 0. It ignores
   model uncertainty. For G(X) = 1 − X + Z with X and Z independent standard
   normals and Z a common uncertain offset, the integrated probability is
   Φ(−1/√2) but the plug-in probability is Φ(−1).
3. **Joint path fractions**. With n_paths > 0, `joint_pf_samples` contains
   the fraction of nonpositive margins for each joint latent realization
   on the same integration sites. They approximate model uncertainty on
   that finite grid. The mean of these fractions should approach the
   integrated estimate as the number of paths grows. Their spread and
   the input integration error have different meanings. The
   [Bayesian guide](bayesian-stopping.md) describes empirical credible
   intervals, path sampling uncertainty and adaptive stopping.

The local input generator uses [the MC convention](sampling.md). The
path generator requires its own distinct 32-bit seed. With n_paths = 0
marginal predictions can be batched. With paths enabled all integration
points must fit in one batch. For direct use,
`surrogate.predict(x, n_paths=S, path_seed=23).samples` has shape [S,n].
No independent draws across sites or chunks are substituted.

For a joint covariance C = QΛQᵀ use a dense spectral root Q√Λ, multiplying
one standard normal vector per path. This supports singular Gaussian laws
without adding artificial observation noise. Conditioning can subtract
nearly equal matrices. Reject asymmetry or negative eigenvalues exceeding
√ε max |Cᵢⱼ| in magnitude, where ε is float64 machine epsilon. Within this
roundoff tolerance symmetrize C and set negative eigenvalues to zero.
Negative marginal variances always fail. Exactly deterministic coordinates
retain their means. The dense calculation needs O(n³) time for the root
and O(n² + Sn) storage. Repeated eigenvalues can make eigenvector derivatives
ill-conditioned. Use the analytic marginal expectation for gradients.
The discrete path and plug-in indicators have no pathwise gradient. The
example explicitly disables gradients for inference.

## Uncertainty and validation

For a fixed trained GP the IID integration SE is the sample SD of qᵢ
divided by √n. Scale the probabilities by their maximum before computing
the SD to avoid squaring tiny unscaled values. `integration_interval`
intersects [0,1] with the estimate ± √(log(2/α)/(2n)), a Hoeffding bound
for independent [0,1] values with α = 1 − confidence_level. This interval
targets the integrated GP expectation. It excludes surrogate bias and is
not a credible interval or a guarantee for the physical probability.

By default there are zero true calls. Passing `validation_points` explicitly
requests noiseless true evaluations on a separate physical [m,d] tensor.
The caller must keep this design separate from training and tuning. The
run charges m true and n + m surrogate points, regardless of path count.
A complete budget check precedes dispatch. A callback failure charges the
attempted batch. An unsuccessful run has no probability. Success indicates
completion of a fixed design and uses converged=None.

Validation scores have prefix `validation_`. Coverage measures the fraction
of true margins inside central Gaussian intervals at confidence_level.
RMSE uses the mean margin. Brier score compares qᵢ to the observed binary
event. Misclassification compares the plug-in event to the observed event.
The false-safe fraction divides missed failures by **all** validation points.
The signed validation_pf_error is the average predicted failure probability
minus the observed failure fraction on the same sites. NLPD averages (log(2πvᵢ) + (gᵢ − μᵢ)²/vᵢ)/2. Omit it if any predicted
variance is zero. These are pointwise diagnostics. They cannot establish
joint calibration or exclude a missed failure region.

## Reproducible checks

Run `python -m pytest -q tests/test_gaussian_prediction.py tests/test_gp.py tests/test_upstream.py`
and `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/gp.py`.
See the [fixed design](benchmark-plan.md#phase-8-fixed-design), [raw trials](../benchmarks/gp.csv)
and [summary](../benchmarks/gp.json). Each case used 20 fitted models,
16 training sites, 256 integration points, 1024 paths and 512 held-out
points per model. Grid MAE uses a separate 4096-point midpoint rule to
measure absolute error against the analytic reference with less input
sampling error. Nominal marginal coverage is 95%.

| Case | Exact Pf | Mean integrated Pf | Grid MAE | Coverage | Brier | Mean NLPD |
|---|---:|---:|---:|---:|---:|---:|
| Linear | 0.27 | 0.26977 | 0.00010 | 100% | 0.00010 | −6.41 |
| Two tails | 0.20 | 0.19661 | 0.00176 | 99.50% | 0.00094 | −6.16 |
| Heteroscedastic training noise | 0.27 | 0.28743 | 0.03186 | 94.34% | 0.02168 | −2.07 |
| Narrow region | 0.02 | 0.02475 | 0.02320 | 88.52% | 0.02129 | 247.69 |

The largest absolute **case-average** difference between the joint path
mean and the marginal integral was 2.05e−5 or less. Good numerical agreement
does not validate the model. In the narrow case the true failure region
is [0.42,0.44]. Five of 20 fitted GPs gave a represented Pf of zero, with
finite log estimates below −1400. The poor log scores and undercoverage
expose overconfidence despite a modest average probability discrepancy.
This case should remain in subsequent active-learning comparisons.
