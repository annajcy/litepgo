import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

import litepgo
from litepgo import _core, dof, energy, mesh

from litepgo import contact  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
# The extension lives in build/<preset>/python/litepgo; the examples in build/<preset>/examples/contact.
EXAMPLES = Path(_core.__file__).parents[2] / "examples" / "contact"


def two_triangles(height):
    """Triangle A in z = 0 and triangle B pointing vertex 3 down at (2, 2, height)."""
    positions = np.array(
        [[0, 0, 0], [10, 0, 0], [0, 10, 0], [2, 2, height], [6, 2, height + 4], [2, 6, height + 4.0]]
    )
    return mesh.TriangleMesh(positions, np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32))


def central_gradient(f, x, step=1e-6):
    return np.array([(f(x + step * e) - f(x - step * e)) / (2 * step) for e in np.eye(len(x))])


def test_build_info_reports_ipc_toolkit():
    assert hasattr(contact, "IPCTKContactEnergy") == bool(litepgo.build_info()["ipc_toolkit_version"])
    if hasattr(contact, "IPCTKContactOptions"):
        assert contact.IPCTKContactOptions(dhat=1.0).use_area_weighting is True
        assert contact.IPCTKContactOptions(dhat=1.0).use_physical_barrier is False


def test_barrier_mirrors_cpp():
    surface = two_triangles(0.5)
    barrier = contact.IPCContactEnergy(surface, contact.IPCContactOptions(dhat=1.0), contact.SpatialHash())
    assert isinstance(barrier, energy.Energy)
    assert barrier.num_vertices == 6 and barrier.num_dofs == 18
    np.testing.assert_array_equal(barrier.rest_positions, surface.positions)
    assert barrier.options.dhat == 1.0 and barrier.options.min_distance == 0.0
    assert barrier.options.use_area_weighting is True
    assert barrier.options.use_physical_barrier is False

    x = surface.positions.ravel()
    assert barrier.num_active_pairs(x) == 1
    assert barrier.min_active_distance(x) == pytest.approx(0.5, abs=1e-14)
    assert barrier.evaluate(x).value > 0
    np.testing.assert_allclose(barrier.evaluate(x).gradient(), central_gradient(lambda x: barrier.evaluate(x).value, x), atol=1e-6)

    assert barrier.evaluate(x).hessian().nnz == 144
    assert np.linalg.eigvalsh(barrier.evaluate(x).projected_hessian().toarray()).min() > -1e-10


def test_barrier_rejects_infeasible_states():
    surface = two_triangles(0.5)
    with pytest.raises(ValueError):
        contact.IPCContactEnergy(surface, contact.IPCContactOptions(), contact.SpatialHash())  # dhat unset
    thick = contact.IPCContactEnergy(surface, contact.IPCContactOptions(dhat=1.0, min_distance=0.6), contact.SpatialHash())
    with pytest.raises(ValueError, match="min_distance"):
        thick.evaluate(surface.positions.ravel()).value


@pytest.mark.parametrize("backend", ["native", "toolkit"])
@pytest.mark.parametrize("minimum", [0.0, 0.2])
@pytest.mark.parametrize("area", [False, True])
def test_physical_barrier_scale_derivatives_and_distance_semantics(backend, minimum, area):
    if backend == "toolkit" and not hasattr(contact, "IPCTKContactEnergy"):
        pytest.skip("toolkit backend disabled")
    surface = two_triangles(0.5)
    options_type = contact.IPCContactOptions if backend == "native" else contact.IPCTKContactOptions
    energy_type = contact.IPCContactEnergy if backend == "native" else contact.IPCTKContactEnergy
    arguments = [contact.SpatialHash()] if backend == "native" else []
    options = options_type(dhat=.7, min_distance=minimum, use_area_weighting=area)
    raw = energy_type(surface, options, *arguments)
    options.use_physical_barrier = True
    physical = energy_type(surface, options, *arguments)
    options.use_physical_barrier = False
    assert raw.options.use_physical_barrier is False
    assert physical.options.use_physical_barrier is True
    copied = physical.options
    copied.dhat = 9.9
    copied.use_physical_barrier = False
    assert physical.options.dhat == .7
    assert physical.options.use_physical_barrier is True
    x = surface.positions.ravel()
    h = .7 * (.7 + 2 * minimum)
    scale = .7 / h**2
    snapshot = physical.contact_snapshot(x)
    assert snapshot.types == ("VF",)
    np.testing.assert_array_equal(snapshot.weights, raw.contact_snapshot(x).weights)
    assert physical.min_active_distance(x) == raw.min_active_distance(x) == .5
    assert physical.evaluate(x).value == pytest.approx(scale * raw.evaluate(x).value, rel=1e-13)
    np.testing.assert_allclose(physical.evaluate(x).gradient(), scale * raw.evaluate(x).gradient(), rtol=1e-12, atol=1e-12)
    for kind in [False, True]:
        np.testing.assert_allclose((physical.evaluate(x).projected_hessian() if kind else physical.evaluate(x).hessian()).toarray(),
                                   scale * (raw.evaluate(x).projected_hessian() if kind else raw.evaluate(x).hessian()).toarray(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(physical.evaluate(x).gradient(), central_gradient(lambda x: physical.evaluate(x).value, x), atol=1e-6)
    stiffness = 4.5
    weighted = energy.WeightedSumEnergy([(physical, stiffness)])
    s = .5**2 - minimum**2
    expected = stiffness * snapshot.weights.sum() * scale * -(s-h)**2 * np.log(s/h)
    assert weighted.evaluate(x).value == pytest.approx(expected, rel=1e-13)
    direction = np.zeros(18)
    direction[11] = -2
    assert physical.evaluate(x).max_feasible_step(direction) == raw.evaluate(x).max_feasible_step(direction)
    boundary = x.reshape(-1, 3).copy()
    boundary[3:, 2] += minimum + .7 - .5
    assert physical.evaluate(boundary.ravel()).value == pytest.approx(0, abs=1e-14)


@pytest.mark.parametrize("backend", ["native", "toolkit"])
@pytest.mark.parametrize("dhat", [1e-100, 1e100])
def test_physical_barrier_rejects_unrepresentable_normalization(backend, dhat):
    if backend == "toolkit" and not hasattr(contact, "IPCTKContactEnergy"):
        pytest.skip("toolkit backend disabled")
    surface = two_triangles(.5)
    if backend == "native":
        with pytest.raises(ValueError, match="physical barrier normalization"):
            contact.IPCContactEnergy(surface, contact.IPCContactOptions(dhat=dhat, use_physical_barrier=True),
                                     contact.SpatialHash())
    else:
        with pytest.raises(ValueError, match="physical barrier normalization"):
            contact.IPCTKContactEnergy(surface, contact.IPCTKContactOptions(dhat=dhat, use_physical_barrier=True))


@pytest.mark.parametrize("positive_side, active_dof", [(True, 0), (False, 6)])
def test_plane_penalty_value_gradient_and_fixed_hessian(positive_side, active_dof):
    penalty = contact.PlanePenaltyEnergy(3, axis=0, height=1.0, stiffness=4.0, positive_side=positive_side)
    x = np.array([0.5, 8.0, -2.0, 1.0, -4.0, 2.0, 1.5, 3.0, 0.0])
    assert penalty.evaluate(x).value == 0.5
    gradient = np.zeros(9)
    gradient[active_dof] = 4.0 * (x[active_dof] - 1.0)
    np.testing.assert_array_equal(penalty.evaluate(x).gradient(), gradient)
    diagonal = np.zeros(9)
    diagonal[active_dof] = 4.0
    np.testing.assert_array_equal(penalty.evaluate(x).hessian().toarray(), np.diag(diagonal))

    cleared = x.copy()
    cleared[active_dof] = 1.0
    assert penalty.evaluate(cleared).value == 0
    assert penalty.evaluate(cleared).hessian().nnz == 3
    np.testing.assert_array_equal(penalty.evaluate(cleared).hessian().toarray(), np.zeros((9, 9)))
    assert penalty.evaluate(cleared).max_feasible_step(x - cleared) == 1.0


def test_plane_penalty_rejects_invalid_axis():
    with pytest.raises(ValueError, match="axis"):
        contact.PlanePenaltyEnergy(1, axis=3, height=0.0, stiffness=1.0)


def test_barrier_composes_with_a_surface_kinematics():
    barrier = contact.IPCContactEnergy(two_triangles(0.5), contact.IPCContactOptions(dhat=1.0), contact.SpatialHash())
    # A is fixed by the displacement map; B's vertices take simulation vertices 0, 1, 2.
    kinematics = dof.SurfaceKinematics(barrier.rest_positions, sp.eye(18, 9, k=-9, format="csc"))
    np.testing.assert_array_equal(kinematics.displacement_map.toarray(), sp.eye(18, 9, k=-9).toarray())
    mapped = energy.AffineMappedEnergy(barrier, kinematics.displacement_map, kinematics.rest_positions.ravel())
    u = np.zeros(9)
    u[2] = -0.2
    x = barrier.rest_positions.ravel().copy()
    x[11] -= 0.2
    assert mapped.evaluate(u).value == barrier.evaluate(x).value
    np.testing.assert_array_equal(mapped.evaluate(u).gradient(), barrier.evaluate(x).gradient()[9:])


def parse_results(stdout):
    values = dict(item.split("=") for item in stdout.strip().split(", "))
    exact = ("converged", "iterations", "active pairs")
    return {key: int(value) if key in exact else float(value) for key, value in values.items()}


def test_python_box_stack_matches_cpp(tmp_path):
    executable = EXAMPLES / "tet_p1_box_stack"
    if sys.platform == "win32":
        executable = executable.with_suffix(".exe")
    if not executable.exists():
        pytest.skip(f"{executable} is not built")
    script = REPO / "examples" / "contact" / "tet_p1_box_stack.py"
    asset = REPO / "assets/box-tet.veg"
    cpp_out, py_out = tmp_path / "cpp.veg", tmp_path / "py.veg"
    cpp = subprocess.run([executable, asset, cpp_out], check=True, capture_output=True, text=True)
    py = subprocess.run([sys.executable, script, asset, py_out], check=True, capture_output=True, text=True)
    cpp_results, py_results = parse_results(cpp.stdout), parse_results(py.stdout)
    assert py_results.keys() == cpp_results.keys()
    for key, value in cpp_results.items():
        if key in ("converged", "iterations", "active pairs"):
            assert py_results[key] == value, key
        elif key == "free residual":
            assert value < 1e-8 and py_results[key] < 1e-8
        else:
            assert py_results[key] == pytest.approx(value, rel=1e-5), key
    cpp_mesh, py_mesh = mesh.read_veg(cpp_out), mesh.read_veg(py_out)
    np.testing.assert_array_equal(py_mesh.cells, cpp_mesh.cells)
    np.testing.assert_allclose(py_mesh.positions, cpp_mesh.positions, rtol=0, atol=1e-10)


@pytest.mark.skipif(not hasattr(contact, "IPCTKContactEnergy"), reason="toolkit backend disabled")
@pytest.mark.parametrize("use_area_weighting", [False, True])
@pytest.mark.parametrize("physical", [False, True])
def test_independent_native_matches_toolkit_original_sum(use_area_weighting, physical):
    # Compare independent implementations at generic closest features, including
    # repeated lower-dimensional features. Projected Hessians need not match.
    surface = two_triangles(0.5)
    native = contact.IPCContactEnergy(surface, contact.IPCContactOptions(
        dhat=3, min_distance=0.1, use_area_weighting=use_area_weighting,
        use_physical_barrier=physical), contact.SpatialHash())
    toolkit = contact.IPCTKContactEnergy(surface, contact.IPCTKContactOptions(
        dhat=3, min_distance=0.1, use_area_weighting=use_area_weighting, use_physical_barrier=physical))
    x = surface.positions.ravel().copy()
    x[12:15] += [0.3, -0.2, 0.1]
    assert native.evaluate(x).value == pytest.approx(toolkit.evaluate(x).value, rel=1e-12)
    np.testing.assert_allclose(native.evaluate(x).gradient(), toolkit.evaluate(x).gradient(), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(native.evaluate(x).hessian().toarray(), toolkit.evaluate(x).hessian().toarray(), rtol=1e-9, atol=1e-9)
    with pytest.raises(TypeError):
        contact.IPCContactEnergy(surface, contact.IPCTKContactOptions(dhat=1), contact.SpatialHash())


@pytest.mark.parametrize("backend_factory", [contact.SpatialHash, lambda: contact.SpatialHash(cell_size=0.5)])
def test_native_broad_phase_injection_and_lifetime(backend_factory):
    import gc

    surface = two_triangles(0.5)
    options = contact.IPCContactOptions(dhat=1)
    with pytest.raises(TypeError):
        contact.IPCContactEnergy(surface, options)
    with pytest.raises((TypeError, ValueError)):
        contact.IPCContactEnergy(surface, options, None)
    with pytest.raises(TypeError):
        contact.IPCContactEnergy(surface, options, [])
    backend = backend_factory()
    assert isinstance(backend, contact.BroadPhase)
    with pytest.raises(TypeError):
        contact.BroadPhase()
    with pytest.raises(TypeError):
        contact.IPCContactEnergy(surface, options, backend, [])
    energies = [contact.IPCContactEnergy(surface, options, contact.SpatialHash()),
                contact.IPCContactEnergy(surface, options, backend),
                contact.IPCContactEnergy(surface, options, broad_phase=backend)]
    del backend
    gc.collect()
    x = surface.positions.ravel()
    dx = np.zeros_like(x)
    dx[11] = -2
    for barrier in energies:
        assert barrier.evaluate(x).value == energies[0].evaluate(x).value
        np.testing.assert_array_equal(barrier.evaluate(x).gradient(), energies[0].evaluate(x).gradient())
        np.testing.assert_array_equal(barrier.evaluate(x).hessian().toarray(), energies[0].evaluate(x).hessian().toarray())
        assert barrier.evaluate(x).max_feasible_step(dx) == energies[0].evaluate(x).max_feasible_step(dx)
    del energies[1]
    gc.collect()
    assert energies[1].evaluate(x).value == energies[0].evaluate(x).value
    with pytest.raises(TypeError):
        contact.IPCContactEnergy(surface, options, broad_phase=object())
    if hasattr(contact, "IPCTKContactEnergy"):
        with pytest.raises(TypeError):
            contact.IPCTKContactEnergy(surface, contact.IPCTKContactOptions(dhat=1),
                                       broad_phase=contact.SpatialHash())


@pytest.mark.skipif(not hasattr(contact, "IPCTKContactEnergy"), reason="toolkit backend disabled")
@pytest.mark.parametrize("use_area_weighting", [False, True])
@pytest.mark.parametrize("physical", [False, True])
@pytest.mark.parametrize("positions", [
    [[0, 0, 0], [2, 0, 0], [0, 2, 0], [-0.2, -0.3, 0.4], [-1, -2, 1], [-2, -1, 1]],
    [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0.7, -0.2, 0.4], [2, -2, 1], [-2, -1, 1]],
    [[0, 0, 0], [2, 0, 0], [0, 2, 0], [0.4, 0.3, 0.4], [2, 2, 1], [-1, 2, 1]],
    [[-1, 0, 0], [1, 0, 0], [0, -4, -2], [-0.7, -0.004, 0.2], [0.8, 0.008, 0.2], [0, 4, 2]],
    [[-1, 0, 0], [1, 0, 0], [0, -4, -2], [-0.7, 0, 0.2], [0.8, 0, 0.2], [0, 4, 2]],
])
def test_analytic_features_and_mollifier_match_toolkit(positions, use_area_weighting, physical):
    surface = mesh.TriangleMesh(np.array(positions, dtype=float), np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32))
    native = contact.IPCContactEnergy(surface, contact.IPCContactOptions(
        dhat=0.7, min_distance=0.05, use_area_weighting=use_area_weighting,
        use_physical_barrier=physical), contact.SpatialHash())
    toolkit = contact.IPCTKContactEnergy(surface, contact.IPCTKContactOptions(
        dhat=0.7, min_distance=0.05, use_area_weighting=use_area_weighting, use_physical_barrier=physical))
    x = surface.positions.ravel()
    assert native.evaluate(x).value == pytest.approx(toolkit.evaluate(x).value, rel=1e-11, abs=1e-12)
    np.testing.assert_allclose(native.evaluate(x).gradient(), toolkit.evaluate(x).gradient(), rtol=1e-8, atol=1e-9)
    np.testing.assert_allclose(native.evaluate(x).hessian().toarray(), toolkit.evaluate(x).hessian().toarray(), rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("cell_size", [0, -1, float("inf"), float("nan")])
def test_spatial_hash_rejects_invalid_cell_size(cell_size):
    with pytest.raises(ValueError):
        contact.SpatialHash(cell_size)



def test_broad_phase_lifetime_with_weak_energy_back_reference():
    import gc
    import weakref

    class BroadPhase(contact.SpatialHash):
        pass

    broad = BroadPhase()
    barrier = contact.IPCContactEnergy(
        two_triangles(0.5), contact.IPCContactOptions(dhat=1.0), broad)
    broad.energy = weakref.ref(barrier)
    assert broad.energy() is barrier
    broad_ref, energy_ref = weakref.ref(broad), weakref.ref(barrier)
    del broad
    gc.collect()
    assert broad_ref() is not None
    assert barrier.evaluate(barrier.rest_positions.ravel()).value > 0
    del barrier
    gc.collect()
    assert broad_ref() is None and energy_ref() is None


@pytest.mark.parametrize('side', [False, True])
def test_plane_change_across_contact_and_below_mapped_coordinate_precision(side):
    sign = 1 if side else -1
    offset = np.array([2.**30, 0., 0.])
    plane = contact.PlanePenaltyEnergy(1, 0, offset[0] + sign, 8., positive_side=side)
    mapped = energy.AffineMappedEnergy(plane, sp.eye(3, format='csc'), offset)
    total = energy.AffineMappedEnergy(energy.WeightedSumEnergy([(mapped, .5)]), 2 * sp.eye(3, format='csc'))
    def at(u):
        return total.evaluate(np.array([sign*u, 0., 0.]))
    start, tiny, clear = at(0.), at(2.**-45), at(1.)
    assert start.value == tiny.value
    dx = 2.**-44
    expected = 2 * (dx - 2) * dx
    assert start.energy_change_to(tiny) == pytest.approx(expected, rel=1e-11, abs=0)
    assert start.energy_change_to(clear) == -2
    assert clear.energy_change_to(start) == 2


def test_plane_contact_entry_with_small_terminal_gap_after_long_travel():
    plane = contact.PlanePenaltyEnergy(1, 0, 0., 2.)
    clear = plane.evaluate(np.array([2.**56, 0., 0.]))
    inside = plane.evaluate(np.array([-1., 0., 0.]))
    assert clear.energy_change_to(inside) == 1.
    assert inside.energy_change_to(clear) == -1.


def test_opposing_plate_work_resolves_descent_at_equilibrium():
    lower = contact.PlanePenaltyEnergy(1, 0, 1., 1.)
    upper = contact.PlanePenaltyEnergy(1, 0, -1., 1., positive_side=False)
    model = energy.WeightedSumEnergy([(lower, 1.), (upper, 1.)])
    h = 2.**-28
    start = model.evaluate(np.array([h, 0., 0.]))
    end = model.evaluate(np.zeros(3))
    # Total potential is 1+u^2. The two plate forces nearly cancel.
    assert start.value == end.value
    assert start.energy_change_to(end) == -h*h
    assert end.energy_change_to(start) == h*h
