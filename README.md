# robotorchan-reliability

Research tools for reliability analysis. Phase 1 supplies an analytic reference
for a Gaussian half-space. No GP, model fitting or random numbers are needed.
Do not use this prototype for safety certification.

## Install and check

Use Python 3.11–3.13 in a fresh virtual environment. For the tested CPU setup run

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python -m pip install -e ".[dev]"
python -m pytest -q tests/test_linear_normal.py
ruff check .
ruff format --check .
python -m build
```

## A Gaussian load exceeding a fixed resistance

```python
import torch
from robotorchan_reliability import linear_limit_state, linear_normal

a = torch.tensor([1.0], dtype=torch.float64)
b = a.new_tensor(3.0)
result = linear_normal(a, b, torch.zeros_like(a), torch.eye(1, dtype=a.dtype))
print(result.beta.item(), result.pf.item())  # 3.0, about 0.001349898
X = a.new_tensor([[2], [3], [4]])
print(linear_limit_state(X, a, b) <= 0)  # False, True, True
```

For a nonzero vector a and X jointly normal with mean μ and positive definite
covariance Σ, the margin g = b − aᵀX is normal with mean b − aᵀμ and variance
aᵀΣa. Standardizing at zero gives **β = (b − aᵀμ) / ‖Lᵀa‖** for Σ = LLᵀ and
**Pf = P(g ≤ 0) = Φ(−β)**. This signed generalized index can be negative.
The calculation takes no model evaluations and has no sampling error.
It is an exact reference for this family only. No iterative FORM solver is involved.

Supply finite tensors on one device, all float64 (recommended) or all float32.
Use shapes `[d]` for a and μ, `[]` for b, and `[d,d]` for exactly symmetric Σ.
The evaluator maps `[...,d]` to `[...]`. Probability and log probability
retain autograd. The Boolean event is discontinuous. At extreme β, pf may round
to 0 or 1. Use log_pf for small probabilities and beta directly for the index.
Numerically invalid inputs or intermediates raise. No jitter or clipping is applied.

See [architecture](docs/architecture.md), [public API audit](docs/upstream-audit.md),
[external comparisons](docs/research-survey.md) and [status](docs/implementation-status.md).
