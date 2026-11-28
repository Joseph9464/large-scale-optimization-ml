# Large-Scale Optimization Algorithms for Machine Learning

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](pyproject.toml)
[![Pytest workflow](https://img.shields.io/badge/Tests-Pytest-3776AB)](.github/workflows/ci.yml)
[![MIT license](https://img.shields.io/badge/License-MIT-29704C)](LICENSE)

Independent research portfolio project by **ALLAGBE Obafèmi Joseph**,
a Master 2 student in Mathematics and Applications in the ACSYON track at
the University of Limoges. The library compares
numerical methods under explicit assumptions, oracle budgets and numerical
references.

[Scientific report](docs/report.pdf) · [Recruiter brief](docs/recruiter_brief.pdf) ·
[Executed notebooks](notebooks) · [Experimental data](results)

## Methods and problems

| Family | Implemented methods |
| --- | --- |
| First order | Gradient descent, Armijo, Heavy Ball, strongly convex Nesterov, Triple Momentum |
| Composite | Proximal gradient / ISTA, FISTA, soft thresholding, box projection |
| Splitting | Scaled ADMM and Douglas–Rachford for dense squared loss with L1 |
| Quasi-Newton | BFGS and L-BFGS with backtracking |
| Stochastic | SGD, mini-batch SGD, momentum SGD, SVRG and Adam |

The models include matrix-free SPD quadratics with a prescribed spectrum,
Ridge and LASSO, stable L1/L2 logistic regression and DCT-domain image
reconstruction. Dense and CSR regression share the same loss definitions.
L1 objectives use composite methods. The stochastic solvers use smooth
finite-sum objectives. Optimization loops are implemented with NumPy and
SciPy primitives. CVXPY and SciPy optimizers provide external references.

## Installation and quick start

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python main.py --help
python main.py --problem quadratic --algorithm triple_momentum --dimension 1000 --condition-number 100
python main.py --problem ridge --algorithm lbfgs --sparse
python main.py --problem lasso --algorithm fista
python main.py --problem logistic --algorithm svrg --sample-budget 10000
python -m pytest -v
ruff check .
~~~

The CLI accepts a seed, iteration or sample-gradient budget, tolerance
and optional JSON output containing the solution and convergence history.
Running it without an algorithm displays the quadratic reference diagnostics.
The GitHub Actions workflow targets Python 3.11 and 3.12.

## Reproduce the experiments

~~~bash
python -m pip install -e '.[dev,experiments,notebooks]'
OPENBLAS_NUM_THREADS=1 python experiments/benchmark.py
OPENBLAS_NUM_THREADS=1 python experiments/imaging.py
python experiments/plot.py
latexmk -pdf -outdir=/tmp/optimization-report docs/report.tex
~~~

On Python 3.12, pass -c requirements.txt to the installation command
to use the direct package versions from the reference runs. The notebooks
can be rerun with a Jupyter kernel from the project environment.
For Overleaf, retain the docs and results directory structure and select
docs/report.tex as the main file.

## Results

- At condition number 1,000 after 1,200 gradient queries, gradient descent
  has a median objective gap of 0.132. Heavy Ball, Nesterov and Triple
  Momentum reach the floating-point precision regime on this test family.
- Median LASSO KKT residuals range from 9.56e-10 to 3.75e-9 across four
  methods. The numerical reference uses CVXPY and Clarabel.
- On public Wisconsin Diagnostic Breast Cancer splits, at batch 16 and
  step 0.02, mean held-out F1 is 0.954 for SGD, 0.970 for momentum,
  0.946 for SVRG and 0.974 for Adam. These values describe one grid slice.
- The scaling experiment performs 50 updates at up to 100,000 variables.
  The two Hessian factors take 1.60 MB at the largest size.
- In the synthetic masked image study, ISTA and FISTA achieve 22.26 dB
  mean PSNR versus 12.50 dB for zero filling, and 0.394 versus 0.187 mean SSIM.

![Conditioning comparison](results/figures/conditioning.png)

[PNG and PDF figures](results/figures) · [Full protocol](docs/experimental_protocol.md)

## Structure and scope

Core problem definitions, optimizer loops and proximal operators are under
src/optimization. Experiment scripts write the tables and figures, and tests
check gradients, stationarity, known minimizers, sparse data and budgets.

See the [mathematical foundations](docs/mathematical_foundations.md),
[algorithm reference](docs/algorithm_reference.md), [literature](docs/literature_review.md),
[learning guide](docs/learning_guide.md), [interview preparation](docs/interview_preparation.md)
and [portfolio copy](docs/portfolio.md).

The benchmark uses three seeds, a structured Hessian family and relatively
small regression reference instances. Runtime includes objective monitoring,
while sample-gradient counts exclude monitoring. Traced memory is not
process RSS. The Triple Momentum recurrence is numerically tested, with
external verification against the original paper still pending because of
network restrictions. Neural networks are an optional future extension.
