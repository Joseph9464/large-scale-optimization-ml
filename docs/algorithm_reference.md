# Algorithm reference

Let $C_g$ be the cost of one full gradient, $C_f$ the cost of one
objective evaluation, $d$ the dimension, and $m$ the L-BFGS memory.
The code stores scalar histories in addition to the working memory below.

| Method | Update and scope | Per update and working memory |
| --- | --- | --- |
| GD | $x^+=x-\alpha\nabla f(x)$, $\alpha=1/L$; convex descent bound in the foundations | $C_g+C_f+O(d)$; $O(d)$ |
| Armijo GD | Try step 1, halve until $f(x-\alpha g)\le f(x)-10^{-4}\alpha\|g\|^2$; bounded search and a numerical-failure status | $C_g+qC_f+O(qd)$ for $q$ trials; $O(d)$ |
| Heavy Ball | $x^+=x+\beta(x-x^-)-\alpha\nabla f(x)$, spectral tuning $\alpha=4/(\sqrt L+\sqrt\mu)^2$, $\beta=((\sqrt L-\sqrt\mu)/(\sqrt L+\sqrt\mu))^2$; quadratic analysis only | $C_g+C_f+O(d)$; $O(d)$ |
| Nesterov | $y=x+\beta(x-x^-)$ then $x^+=y-\nabla f(y)/L$, $\beta=(\sqrt L-\sqrt\mu)/(\sqrt L+\sqrt\mu)$; smooth strongly convex functions | $C_g+C_f+O(d)$; $O(d)$ |
| Triple Momentum | One gradient at an extrapolated query, distinct internal state and reported iterate below | $C_g+C_f+O(d)$; $O(d)$ |
| Proximal GD / ISTA | $x^+=\operatorname{prox}_{g/L}(x-\nabla f(x)/L)$; reads a supplied Lipschitz bound | $C_g+C_f$ plus proximal cost; $O(d)$ with L1 |
| FISTA | Apply the same prox at extrapolated $y$; update $t^+=(1+\sqrt{1+4t^2})/2$, $y^+=x^++(t-1)(x^+-x)/t^+$ | Same oracle cost as ISTA; $O(d)$ with L1 |
| ADMM | $x^+=\operatorname{prox}_{f/\rho}(z-u)$, $z^+=\operatorname{prox}_{g/\rho}(x^++u)$, $u^+=u+x^+-z^+$ | $O(d^2)+C_f$ for cached dense factors; $O(d^2)$ after Cholesky setup |
| Douglas–Rachford | $x=\operatorname{prox}_{f/\rho}(s)$, $z=\operatorname{prox}_{g/\rho}(2x-s)$, $s^+=s+z-x$ | Same dense setup and solve cost as ADMM |
| BFGS | Direction $-H_k g$; Armijo search, then inverse rank-two secant update when $s^\top y>0$ and passes the guard | $O(d^2)+C_g+qC_f$; $O(d^2)$ |
| L-BFGS | Use the last $m$ curvature pairs in two loops, starting inverse scale $s^\top y/y^\top y$ | $O(md)+C_g+qC_f$; $O(md)$ |
| SGD / mini-batch | Uniformly sample with replacement; subtract step times the average gradient, batch one gives SGD | $B$ sample gradients; $O(d)$ optimizer state |
| Momentum SGD | $v^+=0.9v+g_B$, $x^+=x-\alpha v^+$ | $B$ sample gradients; $O(d)$ |
| SVRG | Compute a snapshot full gradient every $\max(1,\lfloor N/B\rfloor)$ updates; subtract the paired batch correction | $2B$ sample gradients plus $N$ per refresh; $O(d)$ |
| Adam | Exponential first and second moments with weights 0.9 and 0.999, bias correction, denominator $\sqrt{\hat v}+10^{-8}$ | $B$ sample gradients; $O(d)$ |

All table rows represent one loop iteration or update. Gradient-based
stopping checks the oracle point, and proximal stopping checks the map
at the current query. The recorded proximal residual does not assert
stationarity at the extrapolated FISTA state. Splitting assumes closed
convex objectives and a solution, and the implementation uses dense
Cholesky factors. BFGS uses Armijo and a curvature guard rather than a
Wolfe search. The usual local superlinear theory requires additional
conditions and is not asserted for this implementation. Fixed-step SGD,
momentum and Adam are finite-budget baselines, without a convergence
claim under these configurations.

## Triple Momentum

Use $\rho=1-\sqrt{\mu/L}$ and set
$\alpha=(1+\rho)/L$, $\beta=\rho^2/(2-\rho)$,
$\gamma=\rho^2/[(1+\rho)(2-\rho)]$, and
$\delta=\rho^2/(1-\rho^2)$. Initialize $\xi_{-1}=\xi_0$. For each
step query $y_k=\xi_k+\gamma(\xi_k-\xi_{k-1})$, then compute
$\xi_{k+1}=\xi_k+\beta(\xi_k-\xi_{k-1})-\alpha\nabla f(y_k)$.
Report $x_{k+1}=\xi_{k+1}+\delta(\xi_{k+1}-\xi_k)$.
The separate extrapolations matter and are checked numerically.

The cited Triple Momentum analysis concerns smooth strongly convex
unconstrained objectives and known valid $L,\mu$. Its linear iterate
rate is expressed in $\rho$; a distance bound $C\rho^k$ gives a
function-gap bound $(LC^2/2)\rho^{2k}$ by smoothness. The plotted
line anchored at the empirical initial objective illustrates the
slope only. Heavy Ball's optimally tuned quadratic behavior is not
a proof of global performance on the whole smooth strongly convex class.
The source URL was inaccessible from the current environment, so the
original paper still needs independent source verification.
