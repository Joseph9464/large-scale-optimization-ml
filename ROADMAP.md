# Research roadmap

| Phase | Scope | Validation gate |
| --- | --- | --- |
| 1 | Package, solver contracts and controlled quadratics | Check gradients, analytic optimum, spectral bounds and matrix-free execution |
| 2 | Gradient descent, Armijo, Heavy Ball, Nesterov and Triple Momentum | Verify the original Triple Momentum recurrence and parameters; compare under shared gradient budgets |
| 3 | Dense and sparse Ridge and LASSO, projections, ISTA and FISTA | Compare with references, check the proximal map and KKT residuals |
| 4 | ADMM, Douglas–Rachford, BFGS and L-BFGS | Check splitting residuals, reference solutions and memory limits |
| 5 | L1/L2 logistic regression and stochastic optimizers | Verify stable gradients, seed reproducibility and comparable sample-gradient budgets |
| 6 | Conditioning, convergence, tuning and scaling benchmarks | Archive measured figures and repeated runs with recorded environment and stopping rules |
| 7 | Image inverse problems and optional neural extension | Verify reconstruction metrics; document the scope of convex guarantees |
| 8 | Executed notebooks, scientific report, interview guide and portfolio | Reproduce the evidence and compile the final documents |

**Phase 1 implemented.** Scientific priority goes to accelerated, proximal
and splitting methods. Future experiments report iterate errors, objective
gaps, and computational budgets separately.
