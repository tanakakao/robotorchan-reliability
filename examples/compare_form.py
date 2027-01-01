"""Isolated cross-checks. See docs/research-survey.md for separate environments."""

from math import erfc, sqrt

import openturns as ot
import pystra as ra
from lifelines import KaplanMeierFitter
from reliability.Fitters import Fit_Weibull_2P


def main() -> None:
    # Both solvers see the same two-dimensional half-space.
    g = ot.SymbolicFunction(["x", "y"], ["3-(x+y)/sqrt(2)"])
    inputs = ot.RandomVector(ot.Normal(2))
    response = ot.CompositeRandomVector(g, inputs)
    event = ot.ThresholdEvent(response, ot.LessOrEqual(), 0.0)
    optimizer = ot.AbdoRackwitz()
    optimizer.setStartingPoint([0.0, 0.0])
    solver = ot.FORM(optimizer, event)
    solver.run()
    ot_result = solver.getResult()
    print("OpenTURNS", ot_result.getEventProbability(), g.getEvaluationCallsNumber())

    model = ra.StochasticModel()
    for name in ("x", "y"):
        model.add_variable(ra.Normal(name, 0.0, 1.0))
    state = ra.LimitState(lambda x, y: 3 - (x + y) / sqrt(2))
    result = ra.FORM(model, state).run()
    assert result.converged
    print("PySTRA", result.failure_probability, result.n_limit_state_evaluations)
    for pf in (ot_result.getEventProbability(), result.failure_probability):
        assert abs(pf - 0.5 * erfc(3 / sqrt(2))) < 1e-8

    # Independent lifetime check with a right-censored observation at t=2.
    km = KaplanMeierFitter().fit([1, 2, 3, 4], event_observed=[1, 0, 1, 1])
    assert abs(km.predict(3) - 0.375) < 1e-12
    fit = Fit_Weibull_2P(
        failures=[1, 3, 4], right_censored=[2], show_probability_plot=False, print_results=False
    )
    assert fit.alpha > 0 and fit.beta > 0
    print("KM S(3), Weibull scale and shape", km.predict(3), fit.alpha, fit.beta)


if __name__ == "__main__":
    main()
