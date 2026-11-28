# Experimental protocol

Use one OpenBLAS thread and the three seeds 7, 42 and 91. All methods
within each instance start at zero. The environment JSON records the
runtime and CPU. The CSV files retain runs separately.

- **Conditioning.** Dimension 100, strong convexity 1, condition numbers
  10 through 10,000. Give every method up to 1,200 full gradients.
  Values of the historical gap near machine precision are limited by
  cancellation and are floored in log plots. Final gaps use the spectral
  squared-error expression. Final iterate distance is also recorded.
- **LASSO.** Dense 120 by 40 seeded designs, three regularization levels.
  Compare up to 200 updates with an independent CVXPY/Clarabel reference
  under tight requested tolerances. Record KKT residuals and count entries
  exceeding $10^{-6}$. An update comparison is descriptive across methods
  due to different oracle and factorization costs. Wall times include
  splitting factorization, and exclude reference computation.
- **Logistic.** Public Wisconsin Diagnostic Breast Cancer data bundled
  with scikit-learn. A stratified 75/25 split and training-only
  standardization precede fitting. The SciPy reference must pass a
  stationarity check. All methods get up to four training passes worth of
  sample gradients. The two steps and three batch sizes are a fixed grid.
  No test-based hyperparameter selection is used. The full objective is
  monitored every update, and this monitoring costs additional time and
  data access. Sample-gradient budgets exclude monitoring. The estimated
  variance is trace covariance at initialization divided by batch size,
  rather than an estimate of SVRG variance throughout training.
- **Scaling.** Use 50 matrix-free updates at dimension 100 through
  100,000 and condition number 100. Time a solve separately from its
  traced-memory run. Exclude input creation; tracemalloc reports Python
  and tracked allocations, rather than peak process RSS. Dense BFGS
  is restricted to small dimensions.
- **Imaging.** Three synthetic 64-by-64 phantoms share a ground truth
  and independently sampled masks/noise with standard deviation 0.12.
  Compare zero filling with 100 ISTA/FISTA updates at L1 weight 0.085.
  Clip reconstructed images only for display and metrics. Use the
  ground truth and range one for PSNR and SSIM.

The results have three seeds and support descriptive comparisons.
Optimization settings were fixed as bounded illustrative grids. The
cost of exploratory code development is not part of runtime measurements.
