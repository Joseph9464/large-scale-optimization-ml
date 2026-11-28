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
