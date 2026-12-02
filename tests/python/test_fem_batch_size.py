import numpy as np
import pytest
from litepgo import dof, fem, mesh, tbb_thread_limit
from test_fem import constant_fields, rest_fields


@pytest.mark.parametrize('batch_size', [1, 16, 64, 256])
def test_native_energy_batch_size(batch_size):
    nodes = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    topology = mesh.TetTopology(4, np.tile(np.arange(4, dtype=np.int32), (17, 1)))
    mapping = dof.VertexDofMap(topology, 3)
    args = (mapping, rest_fields(fem.InterpolatedResponse[fem.TetP1Basis], mapping, nodes.ravel()),
            constant_fields(np.eye(3), 17), constant_fields(np.array([2., 3.]), 17))
    cls = fem.VolumetricFemEnergy[fem.TetP1Basis, fem.TetCentroidQuadrature]
    x = np.arange(12) * .001
    with tbb_thread_limit(1):
        expected = cls(fem.PointwiseVolumetricAdapter[fem.NeoHookean](), *args).evaluate(x).hessian().toarray()
    with tbb_thread_limit(4):
        actual = cls(fem.PointwiseVolumetricAdapter[fem.NeoHookean](), *args, batch_size=batch_size).evaluate(x).hessian().toarray()
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match='batch size'):
        cls(fem.PointwiseVolumetricAdapter[fem.NeoHookean](), *args, batch_size=0)

    triangles = mesh.TriangleTopology(3, np.array([[0, 1, 2]], dtype=np.int32))
    stencils = mesh.make_triangle_mid_edge_stencils(triangles)
    mapping = dof.StencilDofMap(3, stencils.vertices, 3)
    rest = fem.TriangleMidEdgeRestData(nodes[:3], stencils.opposite[0])
    cls = fem.ShellFemEnergy
    args = (mapping, [rest], [.1], [np.array([2., 3.])], [np.eye(3)])
    with tbb_thread_limit(1):
        expected = cls(fem.PointwiseShellAdapter[fem.KoiterStVK](), *args).evaluate(x[:9]).hessian().toarray()
    with tbb_thread_limit(4):
        actual = cls(fem.PointwiseShellAdapter[fem.KoiterStVK](), *args, batch_size=batch_size).evaluate(x[:9]).hessian().toarray()
    np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match='batch size'):
        cls(fem.PointwiseShellAdapter[fem.KoiterStVK](), *args, batch_size=0)


def test_koiter_change_retains_membrane_and_hinge_work_at_tiny_displacement():
    X = np.array([[0., 0, 0], [1., 0, 0], [0, 1., 0], [1., 1., .4]]) + 20.
    faces = mesh.TriangleTopology(4, np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32))
    st = mesh.make_triangle_mid_edge_stencils(faces)
    mapping = dof.StencilDofMap(4, st.vertices, 3)
    rest = [fem.TriangleMidEdgeRestData(X[row], opp) for row, opp in zip(st.vertices, st.opposite)]
    model = fem.ShellFemEnergy(fem.PointwiseShellAdapter[fem.KoiterStVK](), mapping, rest, [.1]*2,
                               [np.array([1., 2.])]*2, [np.diag([1.2, .9, 1.])]*2)
    u = np.linspace(-.1, .12, 12)
    a = model.evaluate(u)
    direction = np.random.default_rng(42).normal(size=12)
    for step in (1e-15, .04):
        v = u + step * direction
        b = model.evaluate(v)
        expected = a.gradient() @ (v-u) if step < 1e-10 else b.value - a.value
        assert a.energy_change_to(b) == pytest.approx(expected, rel=5e-12, abs=0)
        assert b.energy_change_to(a) == pytest.approx(-expected, rel=5e-12, abs=0)


def test_koiter_sub_ulp_strain_from_rest():
    X = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    mapping = dof.StencilDofMap(3, [[0, 1, 2]], 3)
    rest = fem.TriangleMidEdgeRestData(X, [-1]*3)
    model = fem.ShellFemEnergy(fem.PointwiseShellAdapter[fem.KoiterStVK](), mapping, [rest], [1.],
                               [np.array([0., 1.])], [np.eye(3)])
    def at(stretch):
        u = np.zeros(9)
        u[3] = stretch
        return model.evaluate(u)
    h = 2.**-58
    # Reference area 1/2, Green strain h+h^2/2 for a uniaxial stretch.
    for p, q in [(0., h), (h, 2*h)]:
        a, b = at(p), at(q)
        expected = .5*((q + .5*q*q)**2 - (p + .5*p*p)**2)
        assert a.value == b.value == 0.
        assert a.energy_change_to(b) == pytest.approx(expected, rel=1e-14, abs=0)
        assert b.energy_change_to(a) == pytest.approx(-expected, rel=1e-14, abs=0)
