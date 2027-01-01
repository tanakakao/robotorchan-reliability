# Research survey: starting bibliography and audit protocol

This is a preliminary literature map, not a completed current-version literature or API audit. Phase 1 must verify bibliographic metadata, licenses, current releases, public APIs and reproducible examples. Record URL, access date, version/commit, algorithm assumptions, and reuse decision. Do not copy implementation without license review.

| Topic | Foundational reference / starting point | Development relevance |
|---|---|---|
| FORM | Hasofer & Lind (1974), Exact and invariant second-moment code format | Standard normal design point |
| SORM | Breitung (1984), Asymptotic approximations for multinormal integrals | Curvature correction and limits |
| Subset simulation | Au & Beck (2001), Estimation of small failure probabilities in high dimensions by subset simulation | Conditional sampling and chain dependence |
| AK-MCS | Echard, Gayton & Lemaire (2011), AK-MCS: an active learning reliability method combining Kriging and Monte Carlo Simulation | U-learning and stopping |
| EFF | Bichon et al. (2008), Efficient global reliability analysis for nonlinear implicit performance functions | Expected feasibility |
| SUR | Bect et al. (2012), Sequential design of computer experiments for the estimation of a probability of failure | Stepwise uncertainty reduction |
| RBDO | Du & Chen (2004), Sequential optimization and reliability assessment method for efficient probabilistic design | Decoupled optimization comparison |
| Survival | Kaplan & Meier (1958), Nonparametric estimation from incomplete observations | Right censoring |
| Composite BO | Astudillo & Frazier (2019), Bayesian optimization of composite functions | Nonlinear curve and reliability objectives |
| High-dimensional output BO | Maddox et al. (2021), Bayesian optimization with high-dimensional outputs | Joint functional posterior |

## Comparison targets
- OpenTURNS: https://openturns.github.io/ — distributions, transformations, FORM/SORM, simulation, system events.
- UQpy: https://uqpyproject.readthedocs.io/ — sampling, reliability and surrogate methods.
- UQLab: https://www.uqlab.com/ — active-learning reliability and UQ; MATLAB ecosystem, compare concepts and licensing.
- PySTRA: https://github.com/pystra/pystra — structural reliability reference.
- reliability: https://reliability.readthedocs.io/ — lifetime distribution fitting.
- lifelines: https://lifelines.readthedocs.io/ — survival and censoring.
- BoTorch: https://botorch.org/ — native GP, posterior, acquisition and optimizer contracts.
- robotorchan: https://github.com/tanakakao/robotorchan — audit UQ, sensitivity, GP, functional GP, AL, constraints, cost-aware/MF, calibration, discovery, workflow and visualization.

Phase 1 deliverable: feature matrix with exact public symbols and executable minimal examples; distinguish native, adapter, optional dependency, new implementation and deferred. Compare numerical accuracy, evaluation budgets, uncertainty semantics, supported distributions and license. No claim of missing competitor functionality until checked. Prioritize reuse of existing distribution/sampling/UQ components where semantics match; reliability-specific event estimation and design logic belong here.
