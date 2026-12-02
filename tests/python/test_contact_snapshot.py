import gc
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from litepgo import contact, mesh

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/contact"
spec = importlib.util.spec_from_file_location("snapshot_example", EXAMPLES / "contact_snapshot.py")
example = importlib.util.module_from_spec(spec)
spec.loader.exec_module(example)


@pytest.fixture(params=["native", "toolkit"])
def make_barrier(request):
    if request.param == "toolkit" and not hasattr(contact, "IPCTKContactEnergy"):
        pytest.skip("toolkit backend disabled")

    def make(surface, weighted=True, physical=False):
        kwargs = dict(dhat=.7, min_distance=.05, use_area_weighting=weighted, use_physical_barrier=physical)
        if request.param == "native":
            return contact.IPCContactEnergy(surface, contact.IPCContactOptions(**kwargs), contact.SpatialHash())
        return contact.IPCTKContactEnergy(surface, contact.IPCTKContactOptions(**kwargs))
    return make


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("physical", [False, True])
def test_snapshot_contains_complete_assembly_records(make_barrier, weighted, physical):
    surface = example.contact_scene()
    barrier = make_barrier(surface, weighted, physical)
    x = surface.positions.copy().reshape(5, 6, 3)
    x[:, 3:, 2] -= .05
    x = x.ravel()
    before = barrier.evaluate(x).value
    snapshot = barrier.contact_snapshot(x)
    assert isinstance(snapshot, contact.ContactSnapshot)
    count = len(snapshot.types)
    assert count == barrier.num_active_pairs(x)
    assert snapshot.vertex_ids.shape == (count, 4)
    assert all(getattr(snapshot, field).shape == (count,) for field in ("distances", "weights", "mollifiers"))
    np.testing.assert_array_equal(snapshot.positions.ravel(), x)
    assert set(snapshot.types) == {"VV", "VE", "VF", "EE"}
    assert snapshot.distances.min() == barrier.min_active_distance(x)
    assert np.all(snapshot.weights > 0)
    assert np.all((snapshot.mollifiers >= 0) & (snapshot.mollifiers <= 1))
    assert np.any((snapshot.mollifiers > 0) & (snapshot.mollifiers < 1))
    assert np.any(snapshot.mollifiers == 0)
    for kind, ids, mollifier in zip(snapshot.types, snapshot.vertex_ids, snapshot.mollifiers):
        n = {"VV": 2, "VE": 3, "VF": 4, "EE": 4}[kind]
        assert np.all((ids[:n] >= 0) & (ids[:n] < len(surface.positions)))
        assert np.all(ids[n:] == -1)
        assert len(set(ids[:n])) == n
        if kind != "EE":
            assert mollifier == 1
    # Snapshot weights contain geometry and group factors, independently of normalization.
    s = snapshot.distances**2 - .05**2
    h = .7 * (.7 + 2 * .05)
    reconstructed = np.sum(snapshot.weights * snapshot.mollifiers * -(s - h)**2 * np.log(s / h))
    if physical:
        reconstructed *= .7 / h**2
    assert reconstructed == pytest.approx(before, rel=1e-12)
    assert barrier.evaluate(x).value == before
    pattern = barrier.evaluate(x).hessian()
    far = x.reshape(5, 6, 3).copy()
    far[:, 3:, 2] += 20
    empty = barrier.contact_snapshot(far.ravel())
    assert empty.types == ()
    assert empty.vertex_ids.shape == (0, 4)
    assert empty.distances.shape == empty.weights.shape == empty.mollifiers.shape == (0,)
    assert barrier.min_active_distance(far.ravel()) == float("inf")
    np.testing.assert_array_equal(barrier.evaluate(x).hessian().indices, pattern.indices)
    np.testing.assert_array_equal(barrier.evaluate(x).hessian().indptr, pattern.indptr)

@pytest.mark.parametrize("empty", [False, True])
def test_snapshot_is_readonly_and_owns_its_data(make_barrier, empty):
    surface = example.contact_scene()
    barrier = make_barrier(surface)
    x = surface.positions.copy().reshape(5, 6, 3)
    if empty:
        x[:, 3:, 2] += 20
    snapshot = barrier.contact_snapshot(x.ravel())
    arrays = {name: getattr(snapshot, name) for name in
              ("positions", "vertex_ids", "distances", "weights", "mollifiers")}
    saved = {name: array.copy() for name, array in arrays.items()}
    assert isinstance(snapshot.types, tuple)
    for name, array in arrays.items():
        assert not array.flags.writeable
        with pytest.raises(ValueError):
            array.setflags(write=True)
        with pytest.raises(ValueError):
            array[...] = 0
        with pytest.raises(AttributeError):
            setattr(snapshot, name, array)
    with pytest.raises(AttributeError):
        snapshot.types = ()
    x += 1
    barrier.contact_snapshot(x.ravel())
    del snapshot, barrier, x, surface
    gc.collect()
    for name, array in arrays.items():
        np.testing.assert_array_equal(array, saved[name])


def test_snapshot_validates_input(make_barrier):
    surface = example.contact_scene()
    barrier = make_barrier(surface)
    with pytest.raises(ValueError):
        barrier.contact_snapshot(np.zeros(3))
    x = surface.positions.ravel().copy()
    x[0] = np.nan
    with pytest.raises(ValueError):
        barrier.contact_snapshot(x)


def test_mollified_ee_keeps_four_vertices_for_a_vertex_edge_closest_feature(make_barrier):
    positions = np.array([[-1, 0, 0], [1, 0, 0], [0, -4, -2],
                          [0, .004, .2], [2, .008, .2], [0, 4, 2]])
    surface = mesh.TriangleMesh(positions, np.array([[0, 1, 2], [3, 4, 5]]))
    snapshot = make_barrier(surface).contact_snapshot(positions.ravel())
    rows = [i for i, kind in enumerate(snapshot.types) if kind == "EE" and snapshot.mollifiers[i] < 1]
    assert rows
    assert any(set(snapshot.vertex_ids[i]) == {0, 1, 3, 4} for i in rows)


@pytest.mark.skipif(not hasattr(contact, "IPCTKContactEnergy"), reason="toolkit backend disabled")
@pytest.mark.parametrize("physical", [False, True])
def test_toolkit_change_matches_four_features_and_mollifier(physical):
    from litepgo import energy, tbb_thread_limit
    import scipy.sparse as sp

    surface = example.contact_scene()
    options = contact.IPCTKContactOptions(dhat=.7, min_distance=.05, use_physical_barrier=physical)
    raw = contact.IPCTKContactEnergy(surface, options)
    positions = surface.positions.ravel()
    model = energy.AffineMappedEnergy(raw, sp.eye(len(positions), format='csc'), positions)
    direction = np.random.default_rng(42).normal(size=len(positions))
    with tbb_thread_limit(1):
        origin = model.evaluate(np.zeros_like(positions))
        gradient = origin.gradient()
    with tbb_thread_limit(4):
        # An independent contact search must give the same integrated feature weights.
        assert origin.energy_change_to(model.evaluate(np.zeros_like(positions))) == 0.
        tiny = model.evaluate(1e-15 * direction)
        expected = 1e-15 * (gradient @ direction)
        assert origin.energy_change_to(tiny) == pytest.approx(expected, rel=3e-12, abs=0)
        separated = np.zeros_like(positions).reshape(5, 6, 3)
        separated[:, 3:, 2] += 20.
        for displacement in (.002 * direction, separated.ravel()):
            end = model.evaluate(displacement)
            delta = end.value - origin.value
            assert origin.energy_change_to(end) == pytest.approx(delta, rel=2e-12)
            assert end.energy_change_to(origin) == pytest.approx(-delta, rel=2e-12)


@pytest.mark.skipif(not hasattr(contact, "IPCTKContactEnergy"), reason="toolkit backend disabled")
def test_toolkit_duplicate_area_weights_are_reproducible_across_workers():
    from litepgo import tbb_thread_limit

    # All pairs of incident faces around the two tips share the same closest
    # vertices. Their unequal reference areas must add in a repeatable order.
    vertices, faces = [], []
    for count, sign in [(17, -1), (19, 1)]:
        tip = len(vertices)
        vertices.append([0., 0., sign * .01])
        angle = np.arange(count) * (2*np.pi/count)
        radius = 1 + .3*np.cos(3*angle)
        vertices.extend(zip(radius*np.cos(angle), radius*np.sin(angle), sign*(1.5 + .2*np.sin(angle))))
        faces.extend((tip, tip+1+i, tip+1+(i+1) % count) for i in range(count))
    surface = mesh.TriangleMesh(np.array(vertices), np.array(faces, dtype=np.int32))
    barrier = contact.IPCTKContactEnergy(surface, contact.IPCTKContactOptions(dhat=.04))
    x = surface.positions.ravel()
    with tbb_thread_limit(1):
        base = barrier.evaluate(x)
        ref = barrier.contact_snapshot(x)
        assert "VV" in ref.types
        base.value
    for workers in (4, 2, 4):
        with tbb_thread_limit(workers):
            other = barrier.contact_snapshot(x)
            np.testing.assert_array_equal(ref.vertex_ids, other.vertex_ids)
            np.testing.assert_array_equal(ref.weights, other.weights)
            assert base.energy_change_to(barrier.evaluate(x)) == 0
