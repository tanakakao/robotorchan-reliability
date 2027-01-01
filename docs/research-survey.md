# Phase 1 research and comparison

Accessed 2027-01-01 UTC. See the [upstream audit](upstream-audit.md) for
robotorchan and BoTorch. We checked author, year and title against the linked
records. The sources include secondary bibliographies. Crossref, PMLR's web
host and arXiv returned proxy HTTP 403, so this is not a full-text review.
No third-party implementation was copied.

## Prior work and decisions

| Work and checked record | Assumptions and consequence for this package |
|---|---|
| [Hasofer & Lind (1974), Exact and invariant second moment code format](https://github.com/openturns/openturns/blob/341c30998bfd08ac7ca485bdbabbcc9d9edf9588/python/doc/theory/reliability_sensitivity/reliability_index.rst) | In standard normal space the closest point on a plane gives the exact distance. Use the sign of the origin margin for generalized β. Nonlinear FORM needs residual and stationarity checks. |
| [Breitung (1984), Asymptotic approximations for multinormal integrals](https://github.com/pystra/pystra/blob/88bf3f77133977537cc44dcaf195772586cdab15/docs/source/references.rst) | Local curvature correction is asymptotic. Defer SORM and reject invalid curvature factors. |
| [Au & Beck (2001), Estimation of small failure probabilities in high dimensions by subset simulation](https://doi.org/10.1016/S0266-8920(01)00019-4) | Conditional sampling trades rarity for correlated chains. Use independent repetitions and dependence-aware diagnostics. |
| [Echard, Gayton & Lemaire (2011), AK-MCS](https://doi.org/10.1016/j.strusafe.2011.01.002) | U ranks pointwise sign ambiguity via abs(μ)/σ. Handle zero variance explicitly. A finite candidate pool may miss rare regions. |
| [Bichon et al. (2008), Efficient global reliability analysis for nonlinear implicit performance functions](https://doi.org/10.2514/1.34321) | Expected feasibility integrates improvement inside a boundary band. Specify bandwidth and units when comparing with dimensionless U. |
| [Bect et al. (2012), Sequential design of computer experiments for the estimation of a probability of failure](https://github.com/cran/KrigInv/blob/9b0ed56488c213f0187e1ef0a762cb542aa0165f/man/max_infill_criterion.Rd) | SUR uses expected residual uncertainty over the input law. Compare against local learning at fixed evaluation budgets, including integration cost. |
| [Du & Chen (2004), Sequential optimization and reliability assessment method for efficient probabilistic design](https://github.com/l-brevault/RBDO_OT/blob/6ed1ad5128b7ec80f942e5b2c1257755b230e596/RBDO_analytical_case.ipynb) | SORA alternates design and reliability updates. Independently evaluate final feasibility even if subproblems converge. |
| [Kaplan & Meier (1958), Nonparametric estimation from incomplete observations](https://github.com/sebp/scikit-survival/blob/7c855168cbb19f5714870968b5589806ab95f67e/sksurv/nonparametric.py) | Product-limit reference for independent right censoring. Avoid parametric tail extrapolation from this estimate. |
| [Astudillo & Frazier (2019), Bayesian optimization of composite functions](https://github.com/mlresearch/v97/blob/eeb8217bdeb61a87119cd63621a094361b0aafa7/_posts/2019-05-24-astudillo19a.md) | Apply known nonlinear objectives sample-wise to expensive vector outputs. The mean curve can miss threshold crossings. |
| [Maddox et al. (2021), Bayesian optimization with high-dimensional outputs](https://github.com/pytorch/botorch/blob/7e173c954356df75aee16b435b4c496267adfe4f/docs/papers.md) | Preserve dependence in joint output draws. Validate grid refinement and computational cost before scaling. |

The Au, Echard and Bichon titles, authors, years and DOIs were checked in
[UQpy's bibliography](https://github.com/SURGroup/UQpy/blob/5b50c3db3a2b5c52f796e58e6f0bf31360731cdf/docs/source/bibliography.bib).

## External reference implementations

Release and license metadata from the linked PyPI records on the access date.
Examples exercise a subset of each library. These are external checks only,
with no dependency on these packages at runtime or in the default test suite.

| Library | Public entry points exercised | Scope, uncertainty and decision |
|---|---|---|
| [OpenTURNS 1.28](https://pypi.org/project/openturns/1.28/) LGPL-3.0-or-later | openturns.Normal, SymbolicFunction, ThresholdEvent, AbdoRackwitz, FORM | Joint standard Gaussian, explicit ≤ event. Design-point probability approximation. Independent optimizer reference for Phase 5. |
| [PySTRA 2.1.0](https://pypi.org/project/pystra/2.1.0/) GPL-3.0-or-later | pystra.StochasticModel, Normal, LimitState, FORM.run | Independent normal marginals here. Result includes convergence and evaluation counts. Use for external checks in Python ≥3.12. |
| [UQpy 4.2.1](https://pypi.org/project/UQpy/4.2.1/) MIT | UQpy.distributions.Normal, UQpy.reliability.FORM.run with PythonModel and RunModel | Marginals and optional physical or latent correlation. Finite-difference HLRF, iteration and gradient tolerances. Its torch ~=2.2.2 conflicts with upstream. Isolate. |
| [reliability 0.9.0](https://pypi.org/project/reliability/0.9.0/) LGPL-3.0 | reliability.Fitters.Fit_Weibull_2P | Right-censored parametric Weibull fit. Phase 13 reference for scale and shape, no parameter coverage claim from four observations. |
| [lifelines 0.30.3](https://pypi.org/project/lifelines/0.30.3/) MIT | lifelines.KaplanMeierFitter.fit, predict | Nonparametric survival under independent censoring. Phase 13 reference for risk-set bookkeeping. |
| [UQLab](https://www.uqlab.com/) | MATLAB active-learning comparison deferred | Official site blocked (403). Current release, license, algorithm settings and numerical results unverified. [UQ[py]Lab 1.0.2](https://pypi.org/project/uqpylab/1.0.2/) is an authenticated cloud client. No remote analysis or redistribution. |

## Deterministic comparison

Run on CPython 3.12.14, Linux CPU, double precision. Use separate virtual
environments for the two blocks. The second program loads its own margin
by module name, so run it from examples/.

```sh
python -m pip install openturns==1.28 pystra==2.1.0 reliability==0.9.0 lifelines==0.30.3
python examples/compare_form.py
```

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.2.2
python -m pip install UQpy==4.2.1 setuptools==80.10.2
cd examples
python uqpy_form.py
```

For independent standard normal x,y take g = 3 − (x+y)/√2.
The projection has variance 1 and the reference is erfc(3/√2)/2.
No random seed, surrogate, training, posterior or sampling interval applies.
With default solver tolerances and origin initialization, both scripts require
absolute Pf error below 1e−8. Counts are each library's evaluation counter or
instrumented margin rows for UQpy. Derivative accounting differs. This is a
deterministic check, not a cost ranking or a statistical benchmark.

| Method | Pf | Absolute error (approx.) | Evaluations |
|---|---:|---:|---:|
| linear_normal | 0.001349898031630094 | <1e-17 | 0 |
| OpenTURNS FORM | 0.0013498990602039019 | 1.03e-9 | 7 |
| PySTRA FORM | 0.001349898031626388 | 3.71e-15 | 12 |
| UQpy FORM | 0.001349898031629731 | 3.65e-16 | 10 |

For failures at 1,3,4 and censoring at 2, KM S(3) = (3/4)(1/2) = 0.375
and lifelines returned 0.37500000000000006. Weibull scale 3.18966335
and shape 2.59851381 were positive (smoke test only).

Initial attempts exposed three compatibility issues. PySTRA renamed Form
to FORM, OpenTURNS required a two-dimensional starting point, and UQpy
imported deprecated pkg_resources. The scripts and setup above incorporate
the fixes. The UQpy environment still emits a deprecation warning.
