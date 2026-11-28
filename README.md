# Large-Scale Optimization Algorithms for Machine Learning

Independent research portfolio project for the Master 2 in Mathematics and
Applications, ACSYON track, University of Limoges. The research objective is
to compare accelerated, proximal, splitting and other numerical methods
under reproducible computational budgets.

## Implemented in phase 1

The package provides a smooth-problem interface, a common solver result
format and a matrix-free strongly convex quadratic with controlled curvature.
The example CLI reports the spectrum endpoints, the residual at the
analytical reference and the objective gap at zero. Algorithm comparisons
are scheduled in the [roadmap](ROADMAP.md).

## Quick start

Requires Python 3.11 or later.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python main.py --help
python main.py --problem quadratic --dimension 100000 --condition-number 10000
python -m pytest -v
ruff check .
~~~

With Python 3.12, one OpenBLAS thread and seed 42, the example produced a
reference gradient norm of approximately $2.53\times10^{-12}$. The two
stored Hessian factors use 1.60 MB in total. This counts the stored factors
only and differs from process peak memory.

The tests check the analytical reference against SciPy on small dense
instances, verify gradients by centered differences, exercise invalid
inputs and validate the matrix-free representation at 100,000 variables.
The [CI configuration](.github/workflows/ci.yml) targets Python 3.11 and 3.12.

## Source layout

- [Common solver contracts](src/optimization/interfaces.py)
- [Quadratic application and reference solve](src/optimization/problems/quadratic.py)
- [Mathematical foundations](docs/mathematical_foundations.md)
- [Validation suite](tests/test_quadratic.py)

A single random Householder reflection gives a controlled family of
eigenbases. The current validation is synthetic and does not establish
performance for general dense, sparse or machine-learning models.
