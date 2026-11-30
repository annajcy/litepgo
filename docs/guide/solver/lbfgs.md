# Preconditioned L-BFGS

`lbfgs_solve` minimizes a scalar `Energy` at fixed load. It returns the last
accepted state and counts accepted updates. Fixed DOFs retain their initial values.

```python
from litepgo import solver

options = solver.LBFGSOptions(max_iterations=300, line_search=solver.ArmijoLineSearch())
result = solver.lbfgs_solve(energy, fixed, x0, options=options, tolerance=1e-5)
```

The absolute tolerance applies to the infinity norm of the free gradient,
including at the initial point and the last allowed update. The two-loop
recursion keeps up to `history_size` displacement/gradient pairs (default 12).
Its initial inverse action solves against the projected free Hessian plus
`diagonal_shift` times the identity (default 0.01). Every `refresh_interval`
accepted updates (default 50) the solver refactors that matrix. A change of
sparse pattern at refresh also triggers a new symbolic analysis.

`max_coordinate_step` (default 0.02) caps the direction before the feasibility
query. The line search operates inside that bound. The default Armijo policy
compares the measured energy change with the required decrease. If a proposed
direction fails the descent test, the solver clears its history and tries the
preconditioned negative gradient.

`result.status` distinguishes convergence, exhausted iteration budget, failed
preconditioning, lack of descent and an exhausted feasible step. The result
also contains energy, free gradient norm and four wall-clock timings in seconds
for preconditioner refreshes, direction construction, CCD, and line search
including the accepted gradient. These timers exclude initialization, callbacks
and history bookkeeping. An optional `on_iteration(i, residual, trials)`
callback reports each line search and its trial decisions. Each solve starts
with empty history.

Run the [spring relaxation example](../../examples/solvers/lbfgs-springs.md) in C++ or Python to check the free residual against an analytic equilibrium.
