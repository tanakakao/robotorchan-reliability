# Subset simulation

Use this method for small probabilities when suitable importance centers
or line directions are hard to specify. The [README](../README.md#subset-simulation-without-known-design-points)
shows a complete run. Supply a deterministic, row-local scalar
[problem](core.md) with an explicit transform T from independent standard
normals. Model inputs have shape [batch,d] and margins [batch]. Use CPU
float64 and a 32-bit unsigned seed. The hard event is discrete and the
estimate provides no pathwise gradient.

## Nested events and conditional chains

Following [Au and Beck (2001)](https://doi.org/10.1016/S0266-8920(01)00019-4),
write G(u) = g(T(u)). For nested events Fⱼ = {G ≤ bⱼ} with decreasing
thresholds down to bₘ = 0, the chain rule gives

```text
Pf = P(F₁) × P(F₂ | F₁) × … × P(Fₘ | Fₘ₋₁).
```

Start each replicate with N = n_samples IID standard normals. Set b to the
larger of zero and the kth smallest margin, k = min_chains. Include **all**
K points with G ≤ b and multiply the running product by K/N. This counts
ties from rejected proposals and includes equality at failure. A positive
threshold uses the observed fraction even when K exceeds k. If b = 0,
finish the replicate. Otherwise use each selected point once as a chain
start, reusing its margin. Randomly permute the starts and distribute N − K
transitions as evenly as possible. Chain lengths including starts differ
by at most one.

Given x and innovation scale s = proposal_scale, draw an independent
Z ~ N(0,I) and propose

```text
y = √(1 − s²) x + s Z.
```

This preconditioned Crank–Nicolson (pCN) proposal preserves the standard
Gaussian law. Under that law the joint Gaussian pair (x,y) is exchangeable
because its cross-covariance is √(1 − s²) I. Restrict both states to Fⱼ
and detailed balance still holds for off-diagonal moves. Accept when
G(y) ≤ bⱼ and otherwise **repeat x**. The self-transition preserves the
conditional invariant law. Discarding rejected states would change it.
This argument is for a fixed threshold. Adaptive thresholds, shared ancestry
and short chains can introduce bias or lose disconnected regions.

## Reading a run

```python
from robotorchan_reliability import ReliabilityProblem, SubsetSimulation

problem = ReliabilityProblem(2, lambda x: 5 - x[..., 0].abs(), transform=lambda u: u)
result = SubsetSimulation(n_samples=2000, min_chains=200, seed=7000).run(problem)
if not result.converged:
    raise RuntimeError(result.diagnostics["error"])
d = result.diagnostics
for i, estimate in enumerate(d["replicate_pf"]):
    rows = d["replicate"] == i
    print(i, estimate.item(), d["threshold"][rows].tolist())
    print(d["conditional_probability"][rows].tolist())
print(d["acceptance_rates"].min().item(), d["stuck_chains"].sum().item())
```

- `replicate` is the zero-based replicate index for each completed level.
  Aligned columns give `threshold`, `n_selected`, `conditional_probability`,
  `n_chains`, `accepted` and `stuck_chains`. The last three describe the
  chains **generating** this population. All three are zero for initial
  IID levels. A stuck chain attempted at least one proposal and accepted
  none. `acceptance_rates` contains accepted/(N − n_chains) for conditional
  rows only, in order. Acceptance alone does not establish adequate mixing.
- Smaller s tends to increase acceptance but can make exploration local.
  At s = 1 the proposal is independent and often rejected at deep levels.
  Check independent seeds, population sizes, thresholds and stuck counts.
  The defaults use s = 0.5, 8 replicates and at most 20 levels including
  the initial population. Supply 2 ≤ k < N and at least two replicates.
- Each complete level costs N − n_chains true evaluations. Rejections cost
  one each. One shared budget covers all replicates. For R replicates
  and L allowed levels, R[N + (L − 1)(N − k)] suffices. Batch limits
  apply per dispatch. An interrupted level can consume evaluations without
  adding a completed row. No surrogate or fitting costs are incurred.
- Success means all products reached zero threshold. A plateau, a level
  with no accepted proposals or an exhausted level limit gives
  `not_converged`. Runtime errors and hard caps give `failed` and
  `budget_exhausted` respectively. All three statuses return pf=None,
  keeping the completed level trace. Never average only successful runs.

## Sampling error and interpretation

A local Python RNG draws distinct seeds for R independent complete runs
using CPU PyTorch generators. Inspect `replicate_seeds` and `replicate_pf`.
For products Yᵣ the reported mean and standard error are

```text
p̂ = Σ Yᵣ/R
SE = √(Σ (Yᵣ − p̂)² / [R(R−1)]).
```

The independent unit includes the random thresholds and all correlated
states. This accounts for their joint variability without treating chain
observations as IID. Identical products trigger a warning. The default 95%
Hoeffding interval intersects [0,1] with p̂ ± √(log(2/0.05)/(2R)).
It targets the expectation of the bounded replicate estimator under
independent repetitions. **It excludes bias relative to true Pf.** At R = 8
the radius is about 0.48, too wide to resolve rare probabilities. Increasing
R reduces sampling error. Increase N separately to study bias.

## Reference checks

Run `python -m pytest -q tests/test_subset.py` and, with an editable install,
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python benchmarks/subset.py`.
See the [protocol](benchmark-plan.md#phase-7-fixed-design), [raw records](../benchmarks/subset.csv)
and [summary](../benchmarks/subset.json). Each problem used 32 outer seeds,
eight products per seed, N = 2000 and k = 200. All 1280 products completed.
The SE ratio divides RMS reported SE by the observed SD of 32 estimates.
Cost counts true evaluations per eight-product estimate.

| Problem | Reference | Mean Pf | Relative bias | SE ratio | Mean acceptance | Mean cost |
|---|---:|---:|---:|---:|---:|---:|
| Tilted β = 4 | 3.16712e−5 | 3.29480e−5 | +4.03% | 1.114 | 44.3% | 73,592 |
| β = 5 | 2.86652e−7 | 3.01519e−7 | +5.19% | 0.968 | 36.4% | 102,431 |
| β = 6 | 9.86588e−10 | 1.06590e−9 | +8.04% | 1.167 | 29.4% | 139,329 |
| Two tails | 5.73303e−7 | 5.96909e−7 | +4.12% | 1.053 | 33.8% | 101,920 |
| Quadratic | 8.78768e−4 | 9.03221e−4 | +2.78% | 0.999 | 49.9% | 55,373 |

All observed mean biases were positive. The exploratory
[population-size check](../benchmarks/subset_sensitivity.json) on β = 6
increased N to 8000 and k to 800. Relative bias fell to +1.46%, with
mean cost 556,220. The paired change was −6.58 percentage points with
SE 2.70 points. Run `python benchmarks/subset_sensitivity.py` after the main
benchmark. The case was selected after seeing the primary results.

In a separate environment with openturns==1.28 run
`python examples/compare_subset.py`. Its [32 products](../benchmarks/openturns_subset.json)
at β = 5 averaged 3.11132e−7 (SD 2.08915e−7, mean 13,937.5 evaluations).
Our 256 individual products averaged 3.01519e−7 (SD 1.06631e−7, mean
12,803.9 evaluations). The transition kernels, streams and accounting
differ. These checks provide no universal efficiency ranking.
