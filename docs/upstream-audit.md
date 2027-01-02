# Phase 1 public API audit

Inspected 2027-01-01 UTC. Baseline [reliability main](https://github.com/tanakakao/robotorchan-reliability/tree/577838ae42d2130eef633f500ac2261440f0b8a5)
contained AGENTS.md and six planning documents, no package or CI.
[robotorchan main](https://github.com/tanakakao/robotorchan/tree/047f260cd6910b70917e6398c322eb52e1f768ae)
was fetched and checked again with git ls-remote. Source imports below are
relative to robotorchan unless qualified. The version string 0.1.0 alone
does not identify this revision. PyPI returned 404 for robotorchan.

## Reproduce

After the [core install](../README.md), run

```sh
python -m pip install -e ".[dev,gp]" "robotorchan @ git+https://github.com/tanakakao/robotorchan.git@e0e9e33f916c583689b0339ec31466754d5769a4"
python -m pip check
python -m pytest -q tests/test_upstream.py
```

[These executable examples](../tests/test_upstream.py) use CPU double
precision, seeds 31 (paired MC), 11 (predictive integration and constrained
search), 27 (joint curve draws), 15 (Sobol sensitivity) and 72 (Phase 2 correlated sampling). The GP examples
use default hyperparameters without fitting. They check contracts, with no
claim about predictive accuracy. No private imports or runtime modifications.

## Compatibility and ownership

| Area | Public symbols and evidence | Decision and boundary |
|---|---|---|
| Scalar GP | Ran models.SingleTaskGP in eval mode as a botorch.models.model.Model with posterior(X, observation_noise=False). | Optional native GP. Keep the trailing output axis for BoTorch and select scalar outputs explicitly. Separate measurement noise. |
| BO and constraints | Ran botorch.acquisition.analytic.LogExpectedImprovement with input gradients and optim.optimize_acqf using its BoTorch backend with a linear x ≥ 0.75 constraint. Inspected acquisition.make_continuous_constraint_bridge, which validates output ownership on a heterogeneous model and returns the bound residual. | Reuse optimizer and bridges where applicable. Distinguish candidate constraints from outcome constraints. Phase 17 owns Pf(d) − target and independent feasibility validation. |
| AL | Ran acquisition.qStraddle (mean over q of βσ − abs(μ − target)). Inspected acquisition.qBoundaryVariance. Ran uq.FunctionalVarianceReduction with uq.smooth_risk_coefficients. | Reuse baselines. Reduction uses frozen coefficients for a linearized upper risk, q=1, noisy candidate variance and latent covariance. Neither score supplies AK-MCS stopping or exact SUR. |
| Sampling and propagation | Ran uq.sample_inputs with Normal. Source supports scalar Normal/Uniform sequences, Independent vectors and unbatched MultivariateNormal. Scrambled QMC requires powers of two, normal quantiles use epsilon clamps. Inspected uq.analytic_gp_propagate for Gaussian inputs and restricted RBF models. | Optional sampler for compatible integration studies with documented tail truncation. Moments alone cannot determine arbitrary failure events. Core uses PyTorch distributions directly for GP independence. |
| Thresholds and IS | Ran uq.threshold_probability with a callable, proposal and Gaussian predictive mode. uq.RiskResult reports probability, SE, interval and ESS. IID binary uses Wilson, predictive and ordinary Gaussian IS use normal intervals with special degenerate cases. | Reuse for cross-checks on continuous margins. upper=False means **strict** g < 0. A seeded boundary tie changes the count. Predictive risk averages marginal Gaussian probabilities. It gives no posterior credible band for Pf. No gradient contract under no_grad. |
| Sensitivity | Ran sensitivity.sobol_indices on two independent uniforms. Inspected sensitivity.posterior_sobol_indices. | Reuse independent-input sensitivity. A GP mean analysis, posterior path sensitivity and dependent-input reliability are different quantities. |
| Curves | Ran functional.FunctionalData, functional.make_functional_output_gp and functional.coordinate_posterior. Two designs × three nodes yield joint 6×6 covariance and [8,2,3] draws. Out-of-range queries raise. Inspected functional.iter_curve_marginals. | Adapt joint draws for grid crossings in Phase 15. Never multiply marginal probabilities or split dependent nodes into independent batches. |
| MF and cost | Ran botorch.models.cost.AffineFidelityCostModel with workflow.CostBudget.reserve/settle. Inspected functional.make_functional_output_gp(data_fidelity=...) and benchmarks/physics/mfbo.py use of botorch.acquisition.cost_aware.InverseCostWeightedUtility. | Reuse ledger for optional sequential workflows. Fidelity column normalized to [0,1] with target 1. Phase 16 must validate bias and count true calls separately. No MF training claimed. |
| Calibration and plots | Ran models.classification.reliability.max_probability_reliability and visualization.prepare_calibration_data. Inspected visualization.plot_calibration. | Maximum class confidence and empirical marginal interval coverage are diagnostics. Neither certifies failure probabilities or simultaneous bands. Plotting optional. |
| Discovery and workflow | Ran discovery.list_components("analysis") and located threshold_probability. Inspected discovery.describe_component and workflow.evaluate_components(ProblemSpec). | Reuse discovery metadata for optional selection. Check actual model capabilities at runtime. No parallel registry. |

## Dependency evidence

[Upstream metadata](https://github.com/tanakakao/robotorchan/blob/047f260cd6910b70917e6398c322eb52e1f768ae/pyproject.toml)
and [CI](https://github.com/tanakakao/robotorchan/blob/047f260cd6910b70917e6398c322eb52e1f768ae/.github/workflows/ci.yml)
use Python ≥3.11 (CI 3.11–3.13), torch ≥2.4,<2.16 and botorch ≥0.18.1,<0.19.
The upper torch bound reflects upstream's documented torch.jit.script
compatibility issue with linear_operator 0.6.1. We keep those bounds and
pin CPU torch 2.8.0 for the reference run. Observed PyPI releases
[torch 2.16.0](https://pypi.org/project/torch/2.16.0/) and
[BoTorch 0.19.0](https://pypi.org/project/botorch/0.19.0/) fall outside them.
Tested Python 3.12.14, torch 2.8.0+cpu (BSD-style with bundled notices),
BoTorch 0.18.1 (MIT), [GPyTorch 1.16](https://pypi.org/project/gpytorch/1.16/)
(MIT), linear_operator 0.6.2 and robotorchan 0.1.0 (BSD-3-Clause).
No claim of testing every resolver combination. Re-audit before updating
the integration SHA, especially event direction and shape assumptions.

## Phase 3 recheck — 2027-01-02 UTC

Updated the reproduction command and CI to [robotorchan main
9b2ffef](https://github.com/tanakakao/robotorchan/tree/9b2ffef3100dd5e1a2cfd838872787358e16fbea).
The dependency ranges, Python CI matrix, public CostBudget and UQ threshold
semantics remain unchanged from the Phase 1 audit. Study trial inspection and
visualization updates do not supply pointwise reliability accounting.
All previous integration checks passed before adding Phase 3.

The additional test evaluates the latent posterior mean of models.SingleTaskGP
on two points with gradients and a true limit state on one point. At unit
prices of 0.25 and 5 respectively, workflow.CostBudget.record accepts the
aggregate charge of 5.5, leaving 0.5 from an initial 6. The upstream workflow
ledger supports pending experiments and records overspending. The core
requires hard point and cost limits before dispatch, including without GP
dependencies. It leaves reservation and settlement to orchestration.

## Phase 4 recheck — 2027-01-02 UTC

Upstream main remains `9b2ffef3100dd5e1a2cfd838872787358e16fbea`. Its
dependency bounds and CI matrix are unchanged. On a continuous normal
margin with no sampled ties, the integration test compares 1024 points
(seed 109) with uq.threshold_probability using upper=False. Counts match
exactly, standard errors agree and the Wilson endpoints agree within 1e−14.
The core needs inclusive ties, exact one-sided endpoint bounds, explicit
budget accounting and independent scramble errors. It reuses PyTorch's
public Generator, special.ndtri and quasirandom.SobolEngine directly, with
no dependency on upstream GP imports or private helpers.

## Phase 5 recheck — 2027-01-02 UTC

Upstream main remains `9b2ffef3100dd5e1a2cfd838872787358e16fbea`. Dependency
bounds and CI are unchanged. No HLRF search or Breitung correction was found
in its source. The public sensitivity.local_sensitivity accepts deterministic
callables and returns detached first derivatives. We use it as an optional
cross-check with both autograd and central differences on the composed
standard-space margin (absolute tolerance 1e−10). The GP-independent core
uses torch.autograd.grad with create_graph=True so SORM can differentiate
through the input transform and the margin without repeating model calls.

## Phase 6 recheck — 2027-01-02 UTC

Upstream main remains `9b2ffef3100dd5e1a2cfd838872787358e16fbea`.
Dependency bounds and CI are unchanged. Checked public
`robotorchan.uq.threshold_probability` with target N(0,1), proposal N(3,1),
margin 3 − x, upper=False, 2048 IID draws and seed 79. Probability, standard
error and weight ESS agree within 1e−12 relative tolerance with no event
ties. See tests/test_upstream.py. The upstream API requires a single
Gaussian proposal and tests a strict inequality. No line sampler was found.
Our GP-independent implementation needs Gaussian mixtures, inclusive events,
evaluation budgets and explicit endpoint diagnostics. It shares the core
sampler with MC and QMC. No third-party solver or private API is used.

## Phase 7 recheck — 2027-01-02 UTC

Upstream main remains `9b2ffef3100dd5e1a2cfd838872787358e16fbea`. Python,
torch and BoTorch bounds and the CPU matrix are unchanged. Inspected the
exports in robotorchan.uq and searched the source for subset simulation,
conditional MCMC and pCN. No public subset simulator was found.
`uq.sample_inputs` supplies the initial IID comparison. For both replicate
seeds from seed 99, the 32nd smallest margin 5 − x of 256 standard normals
matches our first threshold within 1e−13. See tests/test_upstream.py.
Conditional chains need their own generator state, rejection accounting
and repeated-state handling. Public PyTorch operations suffice.

## Phase 8 recheck — 2027-01-02 UTC

Updated CI and the installation command to [robotorchan main
e0e9e33](https://github.com/tanakakao/robotorchan/tree/e0e9e33f916c583689b0339ec31466754d5769a4).
Compared with 9b2ffef, the changes cover Study control, scheduling,
visualization and an additional CI benchmark. The GP and UQ APIs, dependency
bounds and Python matrix remain compatible. The previous 277 tests passed
on this revision before adding the adapter.

- `models.SingleTaskGP` inherits BoTorch's posterior and delegates its
  public fit() to native marginal likelihood optimization. The benchmark
  uses that API. The adapter requires an unbatched single-output model
  and a Gaussian GPyTorchPosterior. It uses the distribution's public
  covariance operator to retain exact zeros before any variance floor.
- Compared 512 uniform inputs at seed 303 on 0.7 − x against
  `uq.threshold_probability(..., predictive=True, upper=False)`. Latent
  integrated probability and input standard error agreed within 1e−12.
  That API handles strict thresholds, has no inclusive zero-variance
  contract and supplies no joint draws or true-model budget.
- Compared 95% pointwise marginal coverage against
  `visualization.prepare_calibration_data` on four held-out points.
  It agrees with our tensor score. The core needs no plotting package.
- Tested native BoTorch both on its own and through the upstream model.
  See [GP tests](../tests/test_gp.py) and [integration tests](../tests/test_upstream.py).

## Phase 9 recheck — 2027-01-02 UTC

Upstream main remains `e0e9e33f916c583689b0339ec31466754d5769a4`.
The dependency bounds and Python CI matrix are unchanged. Checked public
active learning exports and implementations. For positive latent SD and
q = 1, target 0, the upstream qStraddle score equals σ(β − U). The new
integration test checks this identity at 37 sites with β = 2 within 1e−12.
Straddle and U can rank sites differently when σ changes. The upstream
FunctionalVarianceReduction targets a fixed linear functional. Applying
it to frozen smooth risk coefficients would linearize the failure event.
Our SUR target is the expected reduction in average **indicator variance**.
It requires the joint latent covariance and observation noise at proposed
sites. The benchmark uses public robotorchan.models.SingleTaskGP.fit()
for each refit. The adapter and optional CI checks also support native
BoTorch models without installing robotorchan.

## Phase 10 recheck — 2027-01-02 UTC

Upstream main remains `e0e9e33f916c583689b0339ec31466754d5769a4`.
Checked Python 3.11–3.13 CI, torch and BoTorch bounds, uq exports,
uncertainty scenarios and [uq.reliability](https://github.com/tanakakao/robotorchan/blob/e0e9e33f916c583689b0339ec31466754d5769a4/src/robotorchan/uq/reliability.py).
In predictive mode threshold_probability averages Gaussian tail
probabilities with sampling diagnostics. Its RiskResult has no distribution
of the integral across joint functions. The uncertainty namespace supplies
input perturbations. Neither provides this posterior stopping rule.
Reuse public SingleTaskGP.fit(), eval() and latent posterior() via the
Phase 8 adapter, with the existing correlated path sampler. No dependency
or CI matrix change is needed. The new checks run in the existing core,
BoTorch-only and pinned integration jobs.

## Phase 11 recheck — 2027-01-02 UTC

Rechecked main `e0e9e33f916c583689b0339ec31466754d5769a4`, uq exports,
the implementations of sample_inputs and threshold_probability, dependency
bounds and the Python 3.11–3.13 CPU matrix. Upstream sample_inputs
supports a joint MultivariateNormal. threshold_probability reduces a
scalar response or one selected output and tests a strict inequality.
No public series, parallel or k-out-of-n reducer was found in uq.
[The integration test](../tests/test_upstream.py) uses the same 1024
correlated inputs and confirms equality of event counts for series and
parallel with strict scalar min/max tests when there are no ties. The
local inclusive event is required for boundary mass. The system module
uses torch.vmap for custom row functions and introduces no dependency.
