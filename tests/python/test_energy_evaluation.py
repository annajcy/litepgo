"""Lazy scalar evaluations, borrowing bindings, and PSD projection contracts."""
import gc
import weakref

import numpy as np
import pytest
import scipy.sparse as sp
from litepgo import energy


class Counted(energy.FixedPatternEnergy):
    def __init__(self, matrix):
        self.matrix = np.asarray(matrix, dtype=float)
        self.calls = []
        super().__init__(sp.csc_matrix(self.matrix))

    def eval_values(self, x, need_gradient, need_hessian):
        self.calls.append((need_gradient, need_hessian))
        return (.5 * x @ self.matrix @ x,
                self.matrix @ x if need_gradient else None,
                self.matrix if need_hessian else None)


def test_lazy_input_copy_joint_cache_and_result_ownership():
    model = Counted(np.eye(2))
    x = np.array([1., 2.])
    e = model.evaluate(x)
    x[:] = 9
    assert model.calls == []
    H = e.hessian()
    g = e.gradient()
    assert e.value == 2.5
    assert model.calls == [(True, True)]
    H.data[:] = 100
    g[:] = 100
    np.testing.assert_array_equal(e.hessian().toarray(), np.eye(2))
    np.testing.assert_array_equal(e.gradient(), [1., 2.])
    np.testing.assert_array_equal(e.projected_hessian().toarray(), np.eye(2))
    assert model.calls == [(True, True)]
    assert e.num_dofs == 2
    for name in ('eval', 'eval_value', 'eval_gradient', 'eval_hessian', 'max_feasible_step'):
        assert not hasattr(model, name)
    assert not hasattr(energy, 'HessianKind')


def test_value_only_and_interleaved_evaluations():
    model = Counted(np.eye(2))
    a, b = model.evaluate(np.ones(2)), model.evaluate(np.full(2, 2.))
    assert a.value == 1.
    assert model.calls == [(False, False)]
    assert b.value == 4.
    np.testing.assert_array_equal(a.gradient(), [1., 1.])
    np.testing.assert_array_equal(b.gradient(), [2., 2.])
    assert a.value == 1.


@pytest.mark.parametrize('wrap', [lambda m: m,
    lambda m: energy.WeightedSumEnergy([(m, 2.)]),
    lambda m: energy.AffineMappedEnergy(m, np.eye(2))])
def test_binding_keeps_borrowed_model_and_children_alive(wrap):
    leaf = Counted(np.eye(2))
    model = wrap(leaf)
    ref = weakref.ref(leaf)
    e = model.evaluate(np.ones(2))
    del model, leaf
    gc.collect()
    assert ref() is not None
    e.hessian()
    e.gradient()
    e.projected_hessian()
    assert ref().calls == [(True, True)]
    del e
    gc.collect()
    assert ref() is None


def test_default_projection_can_fill_exact_pattern():
    H = np.array([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
    model = Counted(H)
    e = model.evaluate(np.ones(3))
    P = e.projected_hessian().toarray()
    vals, vecs = np.linalg.eigh(H)
    np.testing.assert_allclose(P, (vecs * np.maximum(vals, 0)) @ vecs.T, atol=1e-14)
    assert P[0, 2] != 0
    np.testing.assert_array_equal(e.hessian().toarray(), H)
    assert model.calls == [(True, True)]


def test_projected_override_does_not_overwrite_exact_cache():
    class Fast(Counted):
        def eval_projected_values(self, x, need_gradient, need_hessian):
            self.calls.append(('projected', need_gradient, need_hessian))
            return (.5 * x @ self.matrix @ x, self.matrix @ x, np.eye(2))
    model = Fast(np.diag([-2., 3.]))
    e = model.evaluate(np.ones(2))
    np.testing.assert_array_equal(e.projected_hessian().toarray(), np.eye(2))
    np.testing.assert_array_equal(e.gradient(), [-2., 3.])
    assert model.calls == [('projected', True, True)]
    np.testing.assert_array_equal(e.hessian().toarray(), np.diag([-2., 3.]))
    e.projected_hessian()
    assert model.calls == [('projected', True, True), (True, True)]


def test_negative_weight_projection_uses_exact_sum():
    a = energy.QuadraticEnergy(np.diag([-2., 3.]))
    b = energy.QuadraticEnergy(np.eye(2))
    model = energy.WeightedSumEnergy([(a, 1.), (b, -1.)])
    e = model.evaluate(np.ones(2))
    np.testing.assert_array_equal(e.hessian().toarray(), np.diag([-3., 2.]))
    np.testing.assert_array_equal(e.projected_hessian().toarray(), np.diag([0., 2.]))


def test_feasible_step_checks_direction_and_default():
    model = Counted(np.eye(2))
    e = model.evaluate(np.ones(2))
    assert e.max_feasible_step(np.ones(2)) == 1.
    assert model.calls == []
    for dx in (np.zeros(1), np.full(2, np.nan)):
        with pytest.raises(ValueError):
            e.max_feasible_step(dx)


@pytest.mark.parametrize('mapped', [False, True])
def test_composites_allow_projection_fill_and_rebuild_plans(mapped):
    H = np.array([[0., 1., 0.], [1., 0., 1.], [0., 1., 0.]])
    leaf = Counted(H)
    T = np.array([[1., 0.], [0., 1.], [1., 2.]])
    model = energy.AffineMappedEnergy(leaf, T) if mapped else energy.WeightedSumEnergy([(leaf, 2.)])
    vals, vecs = np.linalg.eigh(H)
    P = (vecs * np.maximum(vals, 0)) @ vecs.T
    expected_H, expected_P = (T.T @ H @ T, T.T @ P @ T) if mapped else (2 * H, 2 * P)
    for projected_first in (True, False, True):
        e = model.evaluate(np.ones(model.num_dofs))
        if projected_first:
            np.testing.assert_allclose(e.projected_hessian().toarray(), expected_P, atol=1e-14)
        np.testing.assert_allclose(e.hessian().toarray(), expected_H, atol=1e-14)
        np.testing.assert_allclose(e.projected_hessian().toarray(), expected_P, atol=1e-14)


@pytest.mark.parametrize('projected_first', [False, True])
def test_nested_mapped_inputs_survive_mutation_and_interleaved_destruction(projected_first):
    A = np.diag([2., 3.])
    leaf = Counted(A)
    pair = energy.WeightedSumEnergy([(leaf, .75), (leaf, .25)])
    T = np.array([[1., 2., 0.], [0., 1., -1.]])
    offset = np.array([.5, -.25])
    mapped = energy.AffineMappedEnergy(pair, T, offset)
    model = energy.WeightedSumEnergy([(mapped, .6), (mapped, .4)])
    backing = np.arange(6., dtype=float)
    x = backing[::-2]  # The binding must snapshot even a non-contiguous temporary view.
    original = x.copy()
    state = model.evaluate(x)
    backing[:] = 100.
    other = model.evaluate(x)
    del model, mapped, pair, leaf, x, backing
    gc.collect()
    other.hessian()
    del other
    gc.collect()
    if projected_first:
        state.projected_hessian()
    H = state.hessian()
    expected_x = T @ original + offset
    np.testing.assert_allclose(state.gradient(), T.T @ A @ expected_x)
    np.testing.assert_allclose(H.toarray(), T.T @ A @ T)
    np.testing.assert_allclose(state.value, .5 * expected_x @ A @ expected_x)
    np.testing.assert_allclose(state.projected_hessian().toarray(), H.toarray())


class OffsetMesh(energy.MeshEnergy):
    """Two elements, one constant and one unit spring on the same DOF."""
    def __init__(self):
        from litepgo.dof import StencilDofMap
        super().__init__(StencilDofMap(1, [[0], [0]], 1), batch_size=2)
        self.calls = 0

    def eval_batch(self, ids, x, need_gradient, need_hessian):
        self.calls += 1
        spring = (np.asarray(ids) == 1).astype(float)
        values = np.where(spring, 0.5 * x[:, 0]**2, 2.0**57)
        return (values, spring[:, None] * x if need_gradient else None,
                spring[:, None] if need_hessian else None)


def test_element_changes_survive_interleaved_trials_and_derivative_requests():
    mesh = OffsetMesh()
    base, half, end = [mesh.evaluate(np.array([v])) for v in (1., .5, 0.)]
    base.projected_hessian()
    assert end.value == half.value == base.value
    half.hessian()
    calls = mesh.calls
    assert base.energy_change_to(end) == -.5
    assert base.energy_change_to(half) == -.375
    assert half.energy_change_to(end) == -.125
    assert end.energy_change_to(base) == .5
    assert end.energy_change_to(end) == 0.
    assert mesh.calls == calls


def test_nested_mapped_and_signed_weighted_energy_changes():
    mesh = OffsetMesh()
    mapped = energy.AffineMappedEnergy(mesh, np.array([[2.]]), np.array([1.]))
    scalar = Counted(np.eye(1))
    model = energy.WeightedSumEnergy([(mapped, 2.), (scalar, -1.)])
    base, end = [model.evaluate(np.array([v])) for v in (0., 1.)]
    # Mapped spring 1 -> 3, scalar spring 0 -> 1.
    assert end.value == base.value
    assert base.energy_change_to(end) == 7.5
    assert end.energy_change_to(base) == -7.5
    with pytest.raises(ValueError, match="same model"):
        base.energy_change_to(mesh.evaluate(np.zeros(1)))


@pytest.mark.parametrize(("c1", "step"), [(1e-4, 1.), (.75, .5)])
def test_armijo_uses_element_differences_even_when_totals_round_equal(c1, step):
    from litepgo import dof, solver
    mesh = OffsetMesh()
    iterations = []
    solver.newton_solve(
        mesh, dof.DofReduction(1, []), np.ones(1),
        solver.NewtonOptions(max_iterations=1, line_search=solver.ArmijoLineSearch(c1=c1)),
        convergence=solver.AbsoluteConvergence(1e-12), on_iteration=iterations.append,
    )
    assert iterations[0].step == step
    assert iterations[0].line_search_evaluations == (1 if step == 1. else 2)


def test_weighted_delta_retains_small_term_when_large_changes_cancel():
    spring = Counted(np.eye(1))
    model = energy.WeightedSumEnergy([(spring, 2.**56), (spring, 1.), (spring, -2.**56)])
    base = model.evaluate(np.zeros(1))
    end = model.evaluate(np.ones(1))
    assert base.energy_change_to(end) == .5
    assert end.energy_change_to(base) == -.5
