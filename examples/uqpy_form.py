"""Run from examples/ in a separate UQpy environment."""

from math import erfc, sqrt

from UQpy.distributions import Normal
from UQpy.reliability import FORM
from UQpy.run_model.model_execution.PythonModel import PythonModel
from UQpy.run_model.RunModel import RunModel

evaluations = 0


def margin(samples):
    global evaluations
    evaluations += len(samples)
    return 3 - samples.sum(axis=1) / sqrt(2)


if __name__ == "__main__":
    import uqpy_form

    model = PythonModel(model_script="uqpy_form.py", model_object_name="margin")
    solver = FORM(distributions=[Normal(), Normal()], runmodel_object=RunModel(model=model))
    solver.run()
    print("UQpy", solver.failure_probability[-1], uqpy_form.evaluations)
    assert abs(solver.failure_probability[-1] - erfc(3 / sqrt(2)) / 2) < 1e-8
