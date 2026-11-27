"""Precision diagnostics must not replace convergence or feasibility outcomes."""
from litepgo.solver import AbsoluteConvergence
import numpy as np
import pytest
import scipy.sparse as sp
from litepgo import dof, energy, solver

EPS = np.finfo(float).eps

class Scalar(energy.FixedPatternEnergy):
    def __init__(self, mode='floor', bound=1.):
        super().__init__(sp.eye(1, format='csc'))
        self.mode, self.bound = mode, bound

    def eval_values(self, x, need_gradient, need_hessian):
        if self.mode == 'quartic':
            v, g, h = x[0]**4/4, x[0]**3, 3*x[0]**2
        elif self.mode == 'oscillation':
            # Emulate a bounded deterministic gradient rounding error atop a quadratic.
            v, g, h = 1e6 + .5e12*x[0]**2, 1e12*(x[0] + (.25*EPS if x[0]>=0 else -.25*EPS)), 1e12
        elif self.mode == 'noisy_energy':
            h = 5e4
            r = x[0]-1.-5e-9
            # The energy evaluation has a small discontinuous rounding error.
            v, g = 2445. + .5*h*r*r + (6e-11 if x[0] > 1. else 0.), h*r
        else:
            h = -1e12 if self.mode == 'indefinite' else 1e12
            r = (x[0]-1.)-(0.4*EPS if self.mode in ('floor', 'indefinite') else .25)
            v, g = .5*h*r*r, h*r
        return v, np.array([g]) if need_gradient else None, np.array([[h]]) if need_hessian else None

    def feasible_step(self, x, dx):
        return 1. if not np.any(dx) else self.bound


def run(model, x=1., tolerance=1e-5, **kw):
    opts = dict(max_iterations=100, project_hessian=False,
                detect_precision_stagnation=True, precision_coordinate_scale=1.)
    opts.update(kw)
    steps=[]
    result=solver.newton_solve(model,dof.DofReduction(1,[]),np.array([x]),solver.NewtonOptions(**opts),on_iteration=steps.append, convergence=solver.AbsoluteConvergence(tolerance))
    return result,steps


def test_unrepresentable_full_step_is_precision_not_convergence():
    r,steps=run(Scalar())
    assert r.status==solver.NewtonStatus.PrecisionStagnation
    assert r.gradient_norm>1e-5 and r.linear_backward_error<1e-12
    assert r.scaled_direction_norm<=128*EPS and r.precision_stagnation_steps==1
    assert r.x[0]==1. and r.iterations==0 and steps[-1].step==0.


def test_opt_in_preserves_old_outcome():
    r,_=run(Scalar(),detect_precision_stagnation=False)
    assert r.status==solver.NewtonStatus.StepTooSmall


@pytest.mark.parametrize(('bound', 'policy', 'accepts'), [
    (1., None, True),
    (.5, None, False),
    (1., solver.ArmijoLineSearch(), False),
    (1., solver.ArmijoLineSearch(.75), False),
    (.5, solver.ArmijoLineSearch(), False),
])
def test_gradient_fallback_respects_feasibility_and_sufficient_decrease(bound, policy, accepts):
    result, steps = run(Scalar('noisy_energy', bound=bound), line_search=policy)
    if accepts:
        assert result.status == solver.NewtonStatus.Converged
        assert result.iterations == 1
        assert steps[0].step == 1. and steps[0].used_gradient_fallback
        assert not steps[-1].used_gradient_fallback
    else:
        assert result.status == solver.NewtonStatus.StepTooSmall
        assert not any(step.used_gradient_fallback for step in steps)


def test_roundoff_oscillation_uses_multiple_full_steps():
    r,_=run(Scalar('oscillation'),x=0.)
    assert r.status==solver.NewtonStatus.PrecisionStagnation
    assert r.precision_stagnation_steps==3 and r.iterations>=3


@pytest.mark.parametrize('bound',[0.,1e-20])
@pytest.mark.parametrize('mode',['floor','regular'])
def test_ccd_restriction_is_not_precision(bound,mode):
    r,_=run(Scalar(mode,bound))
    assert r.status==solver.NewtonStatus.StepTooSmall


def test_coordinate_cap_is_not_precision():
    r,_=run(Scalar('regular'),max_coordinate_step=1e-20)
    assert r.status==solver.NewtonStatus.StepTooSmall


def test_shifted_direction_is_not_precision():
    r,steps=run(Scalar('indefinite'))
    assert any(step.diagonal_shifts>0 for step in steps)
    assert r.status!=solver.NewtonStatus.PrecisionStagnation


def test_projected_direction_is_not_precision():
    r,_=run(Scalar(),project_hessian=True)
    assert r.status==solver.NewtonStatus.StepTooSmall


def test_normal_convergence_has_priority():
    r,_=run(Scalar('regular'))
    assert r.status==solver.NewtonStatus.Converged and r.x[0]==1.25
    r,_=run(Scalar(),tolerance=1e-3)
    assert r.status==solver.NewtonStatus.Converged and r.iterations==0


def test_tiny_but_improving_steps_continue_to_convergence():
    r,_=run(Scalar('quartic'),x=1e-15,tolerance=1e-60)
    assert r.status==solver.NewtonStatus.Converged and r.iterations>3


@pytest.mark.parametrize('scale',[0.,-1.,np.inf,np.nan])
def test_invalid_scale_is_rejected(scale):
    with pytest.raises(ValueError,match='precision_coordinate_scale'):
        run(Scalar(),precision_coordinate_scale=scale)


@pytest.mark.parametrize('budget', [1, 100])
def test_real_ipc_ccd_restriction_is_not_precision(budget):
    from litepgo import contact, mesh
    positions = np.array([[0., 0., 0.], [10., 0., 0.], [0., 10., 0.],
                          [2., 2., .5], [6., 2., 4.5], [2., 6., 4.5]])
    surface = mesh.TriangleMesh(positions, np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32))
    barrier = contact.IPCContactEnergy(surface, contact.IPCContactOptions(dhat=.1), contact.SpatialHash())
    x = positions.ravel(); target = x.copy(); target[11] = -.5
    potential = energy.WeightedSumEnergy([(energy.QuadraticEnergy(sp.eye(18, format='csc'), -target), 1.),
                                          (barrier, .001)])
    fixed = dof.DofReduction(18, [i for i in range(18) if i != 11])
    steps = []
    result = solver.newton_solve(potential, fixed, x,
        solver.NewtonOptions(max_iterations=budget,
                             project_hessian=False, detect_precision_stagnation=True),
        on_iteration=steps.append, convergence=AbsoluteConvergence(1e-8))
    assert 0 < steps[0].feasible_step < 1
    assert result.status == (solver.NewtonStatus.MaxIterations if budget == 1 else solver.NewtonStatus.Converged)
    assert result.x[11] > 0


def test_configurable_gradient_fallback_direction_limit():
    assert solver.MonotoneLineSearch().gradient_fallback_direction_limit == np.sqrt(EPS)
    for limit, expected in [(1e-9, False), (1e-8, True)]:
        _, steps = run(Scalar('noisy_energy'), line_search=solver.MonotoneLineSearch(gradient_fallback_direction_limit=limit))
        assert steps[0].used_gradient_fallback == expected
    for invalid in (-1., np.nan, np.inf):
        with pytest.raises(ValueError, match='gradient_fallback_direction_limit'):
            solver.MonotoneLineSearch(gradient_fallback_direction_limit=invalid)


@pytest.mark.parametrize(('c1', 'expected_alpha'), [(1e-4, 1.), (.75, .5)])
def test_armijo_checks_ambiguous_trials_including_backtracks(c1, expected_alpha):
    class OffsetQuadratic(Scalar):
        def eval_values(self, x, need_gradient, need_hessian):
            value = np.ldexp(1., 54) + .5 * x[0] ** 2
            return value, x.copy() if need_gradient else None, np.eye(1) if need_hessian else None

    _, steps = run(OffsetQuadratic(), max_iterations=1, line_search=solver.ArmijoLineSearch(c1))
    step = steps[0]
    assert step.step == expected_alpha and step.used_gradient_fallback
    trials = step.line_search_trials
    assert trials[-1].decision == 'accepted_simpson'
    assert trials[-1].simpson_change == pytest.approx(-expected_alpha + .5 * expected_alpha**2)
    if expected_alpha < 1:
        assert trials[0].decision == 'simpson_insufficient'


def test_armijo_accepts_descent_with_increasing_residual():
    class OffsetCubic(Scalar):
        def eval_values(self, x, need_gradient, need_hessian):
            t = x[0]
            return (2.**54 + (t + .5*t*t + t**3),
                    np.array([1 + t + 3*t*t]) if need_gradient else None,
                    np.array([[1 + 6*t]]) if need_hessian else None)

    result, steps = run(OffsetCubic(), x=0., max_iterations=1, line_search=solver.ArmijoLineSearch())
    assert result.x[0] == -1.  # The gradient grows from 1 to 3.
    trial = steps[0].line_search_trials[0]
    assert trial.decision == 'accepted_simpson'
    assert trial.simpson_change == pytest.approx(-1.5)


def test_armijo_checks_small_apparent_decrease_before_acceptance():
    class FalseDecrease(Scalar):
        def eval_values(self, x, need_gradient, need_hessian):
            # A small biased energy difference hides a rising residual at the full trial.
            offset = 2.**54
            value = offset - (4. if x[0] < .5 else 0.)
            grad = np.array([1. - 4. * (1. - x[0])**2]) if need_gradient else None
            return value, grad, np.eye(1) if need_hessian else None

    result, steps = run(FalseDecrease(), line_search=solver.ArmijoLineSearch(max_trials=1))
    assert result.status == solver.NewtonStatus.StepTooSmall
    trial = steps[0].line_search_trials[0]
    assert trial.energy_change < trial.change_bound and trial.decision == 'simpson_insufficient'


@pytest.mark.parametrize(('ulps', 'accepted'), [(8, False), (512, True)])
def test_armijo_observed_plate_margin(ulps, accepted):
    # Scalar replay of the s=0.24875 full trial's slope, endpoint force and
    # measured energy difference. It isolates the comparison from shell assembly.
    g0, g1 = .0011429389285728675, 5.211466813648258e-8
    direction = -2.124665114706548e-10 / g0
    baseline, measured_change = 28600., 1.4406396076083183e-9

    class Replay(Scalar):
        def eval_values(self, x, need_gradient, need_hessian):
            t = x[0] / direction
            value = baseline + t * measured_change
            gradient = np.array([g0 + t * (g1 - g0)]) if need_gradient else None
            hessian = np.array([[-g0 / direction]]) if need_hessian else None
            return value, gradient, hessian

    policy = solver.ArmijoLineSearch(energy_noise_ulps=ulps, max_trials=1)
    result, steps = run(Replay(), x=0., line_search=policy)
    trial = steps[0].line_search_trials[0]
    assert trial.energy_change == measured_change
    assert steps[0].used_gradient_fallback == accepted
    if accepted:
        assert result.status == solver.NewtonStatus.Converged
        assert trial.simpson_change == pytest.approx(-1.06238e-10, rel=1e-4)
    else:
        assert result.status == solver.NewtonStatus.StepTooSmall
        assert trial.decision == 'insufficient_decrease'


@pytest.mark.parametrize('policy', [solver.ArmijoLineSearch, solver.MonotoneLineSearch])
def test_overflowing_trial_backtracks_but_invalid_start_is_an_error(policy):
    class Exponential(Scalar):
        def eval_values(self, x, need_gradient, need_hessian):
            with np.errstate(over='ignore'):
                exp_x = np.exp(x[0])
            return (exp_x - 800*x[0], np.array([exp_x - 800]) if need_gradient else None,
                    np.array([[exp_x]]) if need_hessian else None)

    result, steps = run(Exponential(), x=0., line_search=policy())
    assert result.status == solver.NewtonStatus.Converged
    assert steps[0].step == 1/128
    assert steps[0].line_search_evaluations == 8
    assert steps[0].line_search_trials[0].decision == 'nonfinite_trial'
    assert result.x[0] == pytest.approx(np.log(800))

    result, steps = run(Exponential(), x=0., line_search=policy(max_trials=1))
    assert result.status == solver.NewtonStatus.StepTooSmall
    assert result.x[0] == 0. and steps[0].line_search_evaluations == 1
    with pytest.raises(energy.NonfiniteEnergy):
        run(Exponential(), x=799., line_search=policy())


def test_nonfinite_simpson_midpoint_rejects_full_trial():
    class OffsetQuadratic(Scalar):
        def eval_values(self, x, need_gradient, need_hessian):
            value = np.inf if x[0] == .5 else 2.**54 + .5*x[0]**2
            return value, x.copy() if need_gradient else None, np.eye(1) if need_hessian else None

    _, steps = run(OffsetQuadratic(), x=1., max_iterations=1, line_search=solver.ArmijoLineSearch())
    assert [(trial.alpha, trial.decision) for trial in steps[0].line_search_trials] == [
        (1., 'nonfinite_trial'), (.5, 'nonfinite_trial'), (.25, 'accepted_simpson')]
