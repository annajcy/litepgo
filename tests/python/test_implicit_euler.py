import numpy as np
import pytest
from scipy.sparse import csc_matrix

from litepgo import dof, energy, linalg, solver


def test_undamped_spring_and_retry():
    M = csc_matrix([[2.]])
    integrator = solver.ImplicitEuler(M)
    M.data[:] = 0  # The integrator owns its mass.
    spring = energy.QuadraticEnergy(csc_matrix([[8.]]))
    state = solver.DynamicState(u=np.array([1.]), v=np.array([2.]))
    fixed = dof.DofReduction(1, [])
    convergence = solver.AbsoluteConvergence(1e-12)
    failed = integrator.step(spring, fixed, state, .25, options=solver.NewtonOptions(max_iterations=0),
                             convergence=convergence)
    assert failed.next is None and failed.newton.status == solver.NewtonStatus.MaxIterations

    iterations = []
    step = integrator.step(spring, fixed, state, .25, options=solver.NewtonOptions(),
                           solver=linalg.AutoSparseSolver(), on_iteration=iterations.append,
                           convergence=lambda info: info.gradient_norm < 1e-12)
    assert step.newton.status == solver.NewtonStatus.Converged and iterations
    assert iterations[0].iteration == 0
    np.testing.assert_allclose(step.next.u, [1.2])
    np.testing.assert_allclose(step.next.v, [.8])
    np.testing.assert_array_equal(state.u, [1.])
    np.testing.assert_array_equal(state.v, [2.])


def test_full_mass_with_held_dof():
    M = np.array([[2., 1.], [1., 3.]])
    K = np.array([[4., -1.], [-1., 2.]])
    u, v = np.array([.25, -.5]), np.array([1., -.25])
    dt = .125
    integrator = solver.ImplicitEuler(csc_matrix(M))
    spring = energy.QuadraticEnergy(csc_matrix(K))
    state = solver.DynamicState(u, v)
    kwargs = dict(options=solver.NewtonOptions(), convergence=solver.AbsoluteConvergence(1e-12))
    result = integrator.step(spring, dof.DofReduction(2, [0]), state, dt, **kwargs)
    A = M + dt**2 * K
    rhs = M @ (u + dt * v)
    expected = np.array([u[0], (rhs[1] - A[1, 0] * u[0]) / A[1, 1]])
    np.testing.assert_allclose(result.next.u, expected)
    np.testing.assert_allclose(result.next.v, (expected - u) / dt)
    with pytest.raises(ValueError):
        integrator.step(spring, dof.DofReduction(1, []), state, dt, **kwargs)
    for bad in (0., -1., np.nan, np.inf):
        with pytest.raises(ValueError):
            integrator.step(spring, dof.DofReduction(2, []), state, bad, **kwargs)
