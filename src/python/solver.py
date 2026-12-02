"""Nonlinear solvers, mirroring src/core/solver.

Newton checks initial feasibility before convergence, including with all DOFs
fixed. NewtonOptions.max_coordinate_step bounds movement in solver coordinates
before the feasible-step query; its default is infinity. The required convergence policy sees a readonly scalar snapshot before Hessian
assembly and again after computing a direction. Direction fields are None in
the first phase. AbsoluteConvergence and CombinedConvergence run natively; Python callbacks run at most
twice per iteration and must not mutate solver state.

Gauss-Newton accepts a Response and uses sparse damped normal equations for damped steps.
Jacobian patterns are updated at current iterates; symbolic analysis is reused
while the structure is unchanged. Trials evaluate only the residual vector.

StaticEquilibriumResponse(num_parameters, fixed, initial, options, make_energy, make_response, *, convergence)
returns equilibrium displacement and its direct parameter Jacobian. make_energy(p)
returns the total Energy. The parameter Jacobian of make_response(u) must equal
the parameter derivative of the total energy gradient at fixed u. A fixed load
can be omitted from that response. Use the total energy gradient for reactions.
The response keeps all callbacks alive and exposes them to Python's cyclic
garbage collector.
Fixed DOFs and values must be parameter-independent.
Each evaluate(p) returns independent state; first value/product use solves from
initial. Its jvp and vjp use directional and adjoint solves without forming the
state Jacobian. The converged state and exact unshifted stiffness factorization
are reused by subsequent derivatives of that evaluation. Parameter products delegate to the returned Response; only its
default product implementations require an explicit parameter Jacobian.
Nonconverged equilibria raise ValueError. See examples/fem/fitting/volume_equilibrium_material_fit.py.

"""

from litepgo._core import solver as _native

ConvergenceState = _native.ConvergenceState
AbsoluteConvergence = _native.AbsoluteConvergence
CombinedConvergence = _native.CombinedConvergence
LineSearchPolicy = _native.LineSearchPolicy
MonotoneLineSearch = _native.MonotoneLineSearch
ArmijoLineSearch = _native.ArmijoLineSearch
NewtonOptions = _native.NewtonOptions
NewtonStatus = _native.NewtonStatus
NewtonStep = _native.NewtonStep
NewtonResult = _native.NewtonResult
newton_solve = _native.newton_solve

__all__ = ["ConvergenceState", "AbsoluteConvergence", "CombinedConvergence", "NewtonOptions", "NewtonStatus", "NewtonStep", "NewtonResult", "newton_solve"]
__all__ += ["LineSearchPolicy", "MonotoneLineSearch", "ArmijoLineSearch"]

DynamicState = _native.DynamicState
ImplicitEuler = _native.ImplicitEuler
ImplicitEulerStepResult = _native.ImplicitEulerStepResult
__all__ += ["DynamicState", "ImplicitEuler", "ImplicitEulerStepResult"]

LBFGSOptions = _native.LBFGSOptions
LBFGSStatus = _native.LBFGSStatus
LBFGSResult = _native.LBFGSResult
lbfgs_solve = _native.lbfgs_solve
__all__ += ["LBFGSOptions", "LBFGSStatus", "LBFGSResult", "lbfgs_solve"]

GaussNewtonOptions = _native.GaussNewtonOptions
GaussNewtonStatus = _native.GaussNewtonStatus
GaussNewtonResult = _native.GaussNewtonResult
gauss_newton_solve = _native.gauss_newton_solve

__all__ += ["GaussNewtonOptions", "GaussNewtonStatus", "GaussNewtonResult", "gauss_newton_solve"]

StaticEquilibriumResponse = _native.StaticEquilibriumResponse

__all__ += ["StaticEquilibriumResponse"]
