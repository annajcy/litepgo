import numpy as np
import pytest
from scipy.sparse import csc_matrix, eye
from litepgo import dof, energy, solver


def test_fixed_coordinates_and_last_update_convergence():
    model = energy.QuadraticEnergy(csc_matrix([[2., 1.], [1., 3.]]), np.zeros(2))
    fixed = dof.DofReduction(2, [1])
    x = np.array([0., 1.])
    settings = solver.LBFGSOptions(max_iterations=1, max_coordinate_step=np.inf, diagonal_shift=0.)
    result = solver.lbfgs_solve(model, fixed, x, options=settings, tolerance=1e-12)
    assert result.status == solver.LBFGSStatus.Converged and result.iterations == 1
    np.testing.assert_allclose(result.x, [-.5, 1.], atol=1e-13)
    np.testing.assert_array_equal(x, [0., 1.])
    assert result.energy == pytest.approx(model.evaluate(result.x).value)
    assert result.gradient_norm <= 1e-12


def test_all_fixed_or_zero_budget_returns_initial_state():
    model = energy.QuadraticEnergy(eye(2, format='csc'), np.ones(2))
    for held, status, norm in [([], solver.LBFGSStatus.MaxIterations, 1.),
                               ([0, 1], solver.LBFGSStatus.Converged, 0.)]:
        result = solver.lbfgs_solve(model, dof.DofReduction(2, held), np.zeros(2),
                                    options=solver.LBFGSOptions(max_iterations=0), tolerance=1e-8)
        assert result.status == status and result.iterations == 0
        assert result.gradient_norm == norm and result.energy == 0.


class LimitedEnergy(energy.FixedPatternEnergy):
    def __init__(self, feasible):
        super().__init__(eye(1, format='csc'))
        self.feasible = feasible
        self.bounds = []
        self.refreshes = 0

    def feasible_step(self, x, dx):
        self.bounds.append(dx[0])
        return self.feasible if dx[0] else 1.

    def eval_values(self, u, grad, hessian):
        return .5*u[0]**2, u.copy() if grad else None, np.eye(1) if hessian else None

    def eval_projected_values(self, u, grad, hessian):
        self.refreshes += 1
        return self.eval_values(u, grad, hessian)


def test_cap_before_ccd_refreshes_and_callback():
    model = LimitedEnergy(.5)
    options = solver.LBFGSOptions(max_iterations=5, history_size=2, refresh_interval=2, max_coordinate_step=.1)
    trials = []
    def report(i, residual, steps):
        options.max_iterations = 1  # takes effect on the next solve
        trials.append((i, residual, steps[-1].decision))
    result = solver.lbfgs_solve(model, dof.DofReduction(1, []), np.ones(1),
                                options=options, tolerance=0., on_iteration=report)
    assert result.status == solver.LBFGSStatus.MaxIterations and result.iterations == 5
    np.testing.assert_allclose(model.bounds, [0.] + [-.1]*5)
    assert model.refreshes == 3
    assert [i for i, _, _ in trials] == list(range(5))
    assert all(decision == 'accepted' for _, _, decision in trials)
    assert result.x[0] == pytest.approx(.75)


def test_zero_ccd_cap_preserves_last_accepted_state():
    result = solver.lbfgs_solve(LimitedEnergy(0.), dof.DofReduction(1, []), np.ones(1),
                                options=solver.LBFGSOptions(), tolerance=1e-8)
    assert result.status == solver.LBFGSStatus.StepTooSmall and result.iterations == 0
    assert result.x[0] == 1. and result.gradient_norm == 1.


@pytest.mark.parametrize('options', [dict(history_size=0), dict(refresh_interval=0),
                                     dict(diagonal_shift=-1.), dict(max_iterations=-1),
                                     dict(max_coordinate_step=float('nan'))])
def test_invalid_options(options):
    with pytest.raises(ValueError, match='invalid options'):
        solver.lbfgs_solve(LimitedEnergy(1.), dof.DofReduction(1, []), np.ones(1),
                           options=solver.LBFGSOptions(**options), tolerance=1e-5)


def test_two_loop_directions_match_dense_inverse_bfgs_with_changing_pattern():
    H = np.array([[3., .5], [.5, 7.]])
    models = []
    directions = []

    class Quad(energy.FixedPatternEnergy):
        def __init__(self):
            super().__init__(csc_matrix(H))

        def feasible_step(self, x, dx):
            if np.any(dx):
                directions.append(dx.copy())
            return 1.

        def eval_values(self, x, grad, hessian):
            return .5 * x @ H @ x, H @ x if grad else None, H if hessian else None

        def eval_projected_values(self, x, grad, hessian):
            # Switch the factor's sparse pattern on each refresh.
            P = np.eye(2) * 10
            if len(models) % 2:
                P[0, 1] = P[1, 0] = .2
            models.append(P)
            return .5*x @ H @ x, H @ x, csc_matrix(P)

    accepted = []
    x0 = np.array([1., -2.])
    settings = solver.LBFGSOptions(max_iterations=5, history_size=2, refresh_interval=1,
                                   diagonal_shift=.01, max_coordinate_step=np.inf)
    result = solver.lbfgs_solve(Quad(), dof.DofReduction(2, []), x0, options=settings, tolerance=0.,
                                on_iteration=lambda i, residual, trials: accepted.append(trials[-1].alpha))
    assert result.iterations == len(directions) == len(models) == 5
    x = x0.copy()
    history = []
    for P, d, alpha in zip(models, directions, accepted):
        inverse = np.linalg.inv(P + settings.diagonal_shift*np.eye(2))
        for dx, dg in history[-2:]:
            rho = 1. / (dx @ dg)
            V = np.eye(2) - rho * np.outer(dx, dg)
            inverse = V @ inverse @ V.T + rho * np.outer(dx, dx)
        np.testing.assert_allclose(d, -inverse @ (H @ x), atol=1e-14)
        step = alpha*d
        x += step
        history.append((step, H @ step))
    np.testing.assert_allclose(x, result.x, atol=1e-14)
