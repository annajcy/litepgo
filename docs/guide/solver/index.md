# Nonlinear solvers

Newton and preconditioned L-BFGS minimize a scalar energy with hard fixed DOFs. Gauss–Newton minimizes the
squared norm of a response. All three methods use analytic derivatives. Newton requires an explicit `convergence` policy;
Gauss–Newton requires a positive finite `gradient_tolerance`.

## Module architecture

The module contains three nonlinear algorithms and one differentiable equilibrium
wrapper. Each algorithm consumes an abstract energy/response and delegates sparse
systems to [linalg](../linalg/index.md). `StaticEquilibriumResponse` calls Newton for the
state and uses exact stiffness solves for Jacobians and JVP/VJP products.

```mermaid
flowchart TB
  accTitle: Nonlinear solver interfaces and delegated linear solves
  accDescr: Newton consumes Energy and Gauss-Newton consumes a residual Response. StaticEquilibriumResponse builds an Energy, invokes Newton, and uses exact stiffness for sensitivities. All sparse factorizations are delegated to linalg.
  energy["Energy and fixed DOFs"] --> newton["newton_solve"]
  energy --> lbfgs["lbfgs_solve"]
  lbfgs -->|projected preconditioner| linear
  residual["Residual Response"] --> gauss["gauss_newton_solve"]
  factory["Energy and force-response factories"] --> equilibrium["StaticEquilibriumResponse"]
  equilibrium -->|forward state| newton
  newton -->|Hessian systems| linear["linalg SparseSolver"]
  gauss -->|damped normal systems| linear
  equilibrium -->|exact stiffness sensitivity| linear
```

Arrows identify supplied inputs or delegated solves. The module does not own
geometry or materials; callers build those through model factories. Native code
is in `src/core/solver/`; Python uses `litepgo.solver`. The
[inverse-problem guide](inverse.md) explains how state and force derivatives form
an observation Jacobian.

## Read this module

| Topic | Read |
| --- | --- |
| Minimize an Energy with fixed DOFs and feasible steps | [Constrained Newton](newton.md) |
| Minimize an Energy with limited-memory updates | [Preconditioned L-BFGS](lbfgs.md) |
| Fit a residual Response with damped normal equations | [Gauss–Newton](gauss-newton.md) |
| Differentiate a solved state and its reactions | [Equilibrium sensitivities](equilibrium.md) |
| Select observations, parameters and an outer optimizer | [Inverse-problem workflow](inverse.md) |

A small gradient is a stationarity criterion. Check the returned status before
using a state or parameter vector as a converged result.

## Inertia for an implicit Euler step

For a step of duration $h>0$, let $u_n$ and $v_n$ be the accepted generalized
displacement and velocity. The trial displacement $u$ uses the same DOF
ordering as both vectors and the [assembled mass matrix](../fem/index.md).
Each entry of $v_n$ is the time derivative of the corresponding coefficient
of $u_n$. In a Hex Hermite element this includes the physical spatial
derivative slots as well as the vertex values.

The internal C++ class `solver::detail::InertiaEnergy(M, u_n, v_n, h)`
contributes the inertial potential $E_I$ to the displacement objective.

$$
r=(u-u_n)-h v_n,\qquad
E_I(u)=\frac{1}{2h^2}r^T M r,\qquad
\nabla E_I=\frac{M r}{h^2},\qquad
\nabla^2 E_I=\frac{M}{h^2}.
$$

The integrator owns the full mass matrix and caches its scaling for the most
recent step size. Each inertia term holds a snapshot of the previous state. Supply a finite symmetric positive-semidefinite mass
with both triangles stored. Zero-mass modes are allowed. The projected
Hessian equals the exact sparse Hessian because the mass is positive
semidefinite. Definiteness is a property of the supplied mass and is
assumed by this internal term.

For a potential $\Pi_{n+1}$, minimizing $E_I(u)+\Pi_{n+1}(u)$ on the free
DOFs gives the implicit Euler displacement. After accepting the solution,
the time integrator computes $v_{n+1}=(u_{n+1}-u_n)/h$. With inertia alone,
the predictor $u_n+h v_n$ has zero energy and gradient.

### Taking one step

In C++, include `<litepgo/solver/implicit_euler.hpp>` and link `litepgo::solver`.
Construct `solver::ImplicitEuler integrator(M)` once. Pass the full generalized
state and a potential evaluated at the end-of-step time. Newton starts at the
accepted displacement and applies the supplied `DofReduction`. Held entries
keep their displacement and receive zero next velocity. Pass an empty fixed-DOF
list for a freely moving body.

```cpp
solver::DynamicState state{u0, v0};
auto result = integrator.step(potential, fixed, state, dt, options, linear_solver,
                              solver::AbsoluteConvergence(1e-10));
if (result.next) {
    state = std::move(*result.next);
    t += dt;
}
```

Python uses the same state and result types. The following undamped spring
has $m=2$, $k=8$, $u_0=1$, $v_0=2$, and $h=1/4$. The exact solution of the
discrete step is $u_1=(u_0+h v_0)/(1+h^2 k/m)=1.2$ and
$v_1=v_0-h k u_1/m=0.8$.

```python
import numpy as np
from scipy.sparse import csc_matrix
from litepgo import dof, energy, solver

integrator = solver.ImplicitEuler(csc_matrix([[2.]]))
spring = energy.QuadraticEnergy(csc_matrix([[8.]]))
state = solver.DynamicState(u=np.array([1.]), v=np.array([2.]))
result = integrator.step(spring, dof.DofReduction(1, []), state, 0.25,
                         options=solver.NewtonOptions(),
                         convergence=solver.AbsoluteConvergence(1e-12))
assert result.next is not None
np.testing.assert_allclose(result.next.u, [1.2])
np.testing.assert_allclose(result.next.v, [0.8])
```

Python also accepts the Newton keywords `solver=` and `on_iteration=`.
`result.newton` carries the Newton status, last iterate, and diagnostics.
Its energy is the incremental objective $E_I+\Pi_{n+1}$. Only
`NewtonStatus.Converged` produces a next state. On other statuses the input
state is available for retry and `result.next` is empty. Invalid inputs or
energy-evaluation exceptions propagate to the caller. Time and loading are
owned by the caller, who can rebuild a time-dependent potential for a new
end time after reducing the step size.

## Choose a sparse backend

The [linalg module](../linalg/index.md) defines `SparseSolver`, the analyze/factorize/solve
lifecycle, and the automatic or explicit backend choices. Newton accepts a
caller-selected sparse solver; Gauss–Newton has a native overload taking one.
The nonlinear algorithms manage symbolic analysis and numerical retries.

A forward solve may use projected or shifted Hessians for a useful descent
direction. [Equilibrium sensitivities](equilibrium.md) instead use the exact,
unshifted free stiffness through `StaticEquilibriumResponse`.
