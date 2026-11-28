# Mathematical foundations

## Controlled strongly convex quadratics

Let $v\in\mathbb{R}^n$ be a unit vector, let $H=I-2vv^\top$, and
let $D=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$ with all
$\lambda_i>0$. Since $H^\top=H$ and $H^2=I$, the matrix $Q=HDH$ is
symmetric positive definite and has the same spectrum as $D$. For
$n\ge2$, the generator spaces eigenvalues geometrically between
$\mu$ and $L=\kappa\mu$. For $n=1$, necessarily $\kappa=1$.

Use $f(x)=\frac12x^\top Qx-b^\top x$. The gradient is $Qx-b$. Its
Lipschitz constant is $L$ because the spectral norm of $Q$ is $L$.
For any $x,y$ the exact Taylor expansion gives

$$
f(y)-f(x)-\nabla f(x)^\top(y-x)=\tfrac12 (y-x)^\top Q(y-x)
\in [\tfrac{\mu}{2}\lVert y-x\rVert^2,\tfrac{L}{2}\lVert y-x\rVert^2].
$$

The lower bound proves $\mu$-strong convexity, and the upper bound
is the quadratic case of the descent lemma. The first-order condition
$Qx^*=b$ has the unique solution $x^*=HD^{-1}Hb$. The code evaluates
the gap using $\frac12\lVert D^{1/2}H(x-x^*)\rVert^2$ to avoid
subtracting nearly equal objective values. This also bounds the
iterate error from both sides by setting $x=x^*$ in the Taylor formula.

Multiplication by $Q$ uses two reflections and one diagonal scaling.
Both time and represented Hessian storage are $O(n)$, excluding
temporary arrays and the linear term. One random reflection makes the
operator generally non-diagonal in the coordinate basis. It samples a
restricted family of eigenbases, rather than Haar-random orthogonal
matrices. The phase 1 diagnostic validates the representation and
reference; algorithmic convergence experiments begin in phase 2.

## Descent and strong convexity

For an $L$-Lipschitz gradient, integrate
$\langle\nabla f(x+t h)-\nabla f(x),h\rangle\le Lt\|h\|^2$
from zero to one. This gives
$f(x+h)\le f(x)+\langle\nabla f(x),h\rangle+L\|h\|^2/2$.
With $x^+=x-\nabla f(x)/L$, the decrease is at least
$\|\nabla f(x)\|^2/(2L)$. Convexity gives
$f(x)-f^*\le\langle\nabla f(x),x-x^*\rangle$. Combining the two
inequalities and expanding the squared distance proves
$f(x^+)-f^*\le L(\|x-x^*\|^2-\|x^+-x^*\|^2)/2$.
Summation and monotonicity give the last-iterate bound
$L\|x_0-x^*\|^2/(2k)$ for $k\ge1$.
For $\mu$-strong convexity, minimizing the quadratic lower model gives
$\|\nabla f(x)\|^2\ge2\mu(f(x)-f^*)$ and a function-value contraction
of at most $1-\mu/L$. This bound does not say the distance contracts by
the same factor.

## Composite optimization and optimality

Write $F=f+g$ with $f$ smooth convex and $g$ proper closed convex.
The subdifferential $\partial g(x)$ consists of slopes $s$ satisfying
$g(y)\ge g(x)+s^\top(y-x)$. Optimality requires
$0\in\nabla f(x)+\partial g(x)$. For LASSO, a nonzero coordinate
requires $\nabla_j f=-\lambda\operatorname{sgn}(x_j)$ and a zero
coordinate requires $|\nabla_j f|\le\lambda$.

The proximal map $\operatorname{prox}_{\tau g}(u)$ minimizes
$g(x)+\|x-u\|^2/(2\tau)$. For $g(x)=\lambda\|x\|_1$ the problem
separates. Solving the positive and negative regions, and checking the
subgradient interval at zero, gives
$\operatorname{sgn}(u_j)(|u_j|-\tau\lambda)_+$.
The indicator of a closed convex box instead gives its Euclidean
projection by clipping. A convex subdifferential is monotone because
adding its two support inequalities yields
$\langle s_x-s_y,x-y\rangle\ge0$. The proximal map is its resolvent
$(I+\tau\partial g)^{-1}$.

ISTA minimizes the upper quadratic model of $f$ plus $g$. Its
three-point inequality, combined with convexity and summed over
iterations, gives an $O(1/k)$ objective guarantee for step $1/L$.
FISTA extrapolates with $t_{k+1}^2-t_{k+1}=t_k^2$; the estimate
sequence weights the objective error by $t_k^2$, yielding $O(1/k^2)$
under the same convexity and smoothness assumptions. This is a bound on
the objective, with no per-iteration monotonicity requirement.

## Duality, ADMM and Douglas–Rachford

For $\min f(x)+g(z)$ subject to $x=z$, the dual function is the
infimum of the Lagrangian and is a lower bound by weak duality.
The Fenchel dual can be written
$\max_y -f^*(-y)-g^*(y)$. A relative-interior qualification suffices
for strong duality in this convex finite-dimensional setting.
Adding $\rho\|x-z\|^2/2$ to the Lagrangian and scaling the multiplier
by $\rho$ yields alternating proximal minimizations and the residual
update $u\leftarrow u+x-z$. ADMM tracks both consensus $x-z$ and
$\rho(z-z_{\rm old})$. Douglas–Rachford instead composes reflected
resolvents, with a fixed-point residual $\|z-x\|$ for its two proximal
outputs. Its auxiliary variable need not converge to a minimizer of
the objective, which is why the code returns a proximal output.

## Finite sums and variance reduction

For uniform random index $i$, $\nabla f_i(x)$ is unbiased for the
empirical gradient. A batch of $B$ independent draws divides the
covariance by $B$. SVRG uses the same index in
$\nabla f_i(x)-\nabla f_i(\tilde x)+\nabla f(\tilde x)$.
The differences cancel in expectation, and cancel sample-wise when
$x=\tilde x$. Linear convergence results require a smooth finite sum,
strong convexity of the average, and a suitable step and snapshot length.
The experiment measures tuned finite-budget outcomes and does not
extrapolate convex rates to other objectives.
