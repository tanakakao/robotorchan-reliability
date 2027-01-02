"""Phase 11 joint system events against exact and quadrature references."""

import math

import torch
from sampling import identity, run_study
from torch.distributions import Normal

from robotorchan_reliability import GaussianCopula, ReliabilityProblem, SystemEvent
from robotorchan_reliability.active_learning.criteria import _quadrature


def four_branch(x):
    u = (x[..., 0] + x[..., 1]) / math.sqrt(2)
    v = (x[..., 0] - x[..., 1]) / math.sqrt(2)
    base = 3 + 0.2 * v.square()
    return torch.stack((base - u, base + u, math.sqrt(2) * (3 - v), math.sqrt(2) * (3 + v)), dim=-1)


def reference():
    # Integrate only the two curved branches inside the straight boundaries.
    outside = math.erfc(3 / math.sqrt(2))

    def integrand(v):
        return (
            math.sqrt(2 / math.pi)
            * math.exp(-v * v / 2)
            * math.erfc((3 + 0.2 * v * v) / math.sqrt(2))
        )

    def simpson(n):
        h = 3 / n
        interior = math.fsum((4 if i % 2 else 2) * integrand(i * h) for i in range(1, n))
        return outside + h * (integrand(0) + interior + integrand(3)) / 3

    # Cross-check with the existing Gauss-Legendre rule, mapped onto [0,3].
    nodes, weights = _quadrature(32, torch.tensor(0.0, dtype=torch.double))
    gauss = outside + 3 * math.fsum(
        w * integrand(3 * t) for w, t in zip(weights.tolist(), nodes.tolist(), strict=True)
    )
    values = dict(simpson_2048=simpson(2048), simpson_4096=simpson(4096), gauss_32=gauss)
    if max(values.values()) - min(values.values()) > 1e-13:
        raise ArithmeticError("Inconsistent four-branch quadrature.")
    return values


def independent(n):
    return ReliabilityProblem(n, lambda x: 0.5 - x, transform=identity, n_components=n)


def main():
    torch.set_num_threads(1)
    p = math.erfc(0.5 / math.sqrt(2)) / 2
    rho = 0.5
    correlation = torch.tensor([[1, rho], [rho, 1]], dtype=torch.double)
    law = Normal(correlation.new_tensor(0.0), correlation.new_tensor(1.0))
    copula = GaussianCopula([law, law], latent_correlation=correlation)
    pair = ReliabilityProblem(2, torch.neg, transform=copula.to_physical, n_components=2)
    joint = 0.25 + math.asin(rho) / (2 * math.pi)
    quad = reference()
    cases = {
        "series": (independent(3), 1 - (1 - p) ** 3),
        "parallel": (independent(3), p**3),
        "two_of_four": (independent(4), 4 * p**3 * (1 - p) + p**4),
        "mixed": (independent(3), p + (1 - p) * p**2),
        "correlated_series": (pair, 1 - joint),
        "correlated_parallel": (pair, joint),
        "four_branch": (
            ReliabilityProblem(2, four_branch, transform=identity, n_components=4),
            quad["simpson_4096"],
        ),
    }
    series, parallel = SystemEvent("series"), SystemEvent("parallel")
    systems = {
        "series": series,
        "parallel": parallel,
        "two_of_four": SystemEvent("k_out_of_n", k=2),
        "mixed": SystemEvent(lambda f: f[0] | (f[1] & f[2])),
        "correlated_series": series,
        "correlated_parallel": parallel,
        "four_branch": series,
    }
    run_study(cases, stem="systems", seed_start=11000, systems=systems, reference=quad)


if __name__ == "__main__":
    main()
