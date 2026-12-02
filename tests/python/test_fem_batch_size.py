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


@pytest.mark.parametrize('batch_size', [1, 256])
def test_koiter_change_retains_membrane_and_hinge_work_at_tiny_displacement(batch_size):
    X = np.array([[0., 0, 0], [1., 0, 0], [0, 1., 0], [1., 1., .4]]) + 20.
    faces = mesh.TriangleTopology(4, np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32))
    st = mesh.make_triangle_mid_edge_stencils(faces)
    mapping = dof.StencilDofMap(4, st.vertices, 3)
    rest = [fem.TriangleMidEdgeRestData(X[row], opp) for row, opp in zip(st.vertices, st.opposite)]
    model = fem.ShellFemEnergy(fem.PointwiseShellAdapter[fem.KoiterStVK](), mapping, rest, [.1]*2,
                               [np.array([1., 2.])]*2, [np.diag([1.2, .9, 1.])]*2, batch_size=batch_size)
    u = np.linspace(-.1, .12, 12)
    a = model.evaluate(u)
    direction = np.random.default_rng(42).normal(size=12)
    for step in (1e-15, .04):
        v = u + step * direction
        b = model.evaluate(v)
        expected = a.gradient() @ (v-u) if step < 1e-10 else b.value - a.value
        assert a.energy_change_to(b) == pytest.approx(expected, rel=5e-12, abs=0)
        assert b.energy_change_to(a) == pytest.approx(-expected, rel=5e-12, abs=0)


def test_python_mesh_energy_supports_batch_energy_change():
    from litepgo import energy

    class SpringMesh(energy.MeshEnergy):
        def eval_batch(self, ids, x, need_g, need_H):
            d = x[:, 1] - x[:, 0]
            g = np.column_stack([-d, d]) if need_g else None
            H = np.tile([[1., -1.], [-1., 1.]], (len(ids), 1)) if need_H else None
            return .5 * d * d, g, H

        def eval_energy_change_batch(self, ids, x0, x1, dx):
            d0 = x0[:, 1] - x0[:, 0]
            d1 = x1[:, 1] - x1[:, 0]
            dd = dx[:, 1] - dx[:, 0]
            return .5 * (d0 + d1) * dd

    mapping = dof.StencilDofMap(3, [[0, 1], [1, 2]], 1)
    mesh_model = SpringMesh(mapping, batch_size=1)
    offset = np.array([1e8, 1e8 + 1., 1e8 + 3.])
    model = energy.AffineMappedEnergy(mesh_model, np.eye(3), offset)
    dx = np.array([0., 2.**-40, -2.**-41])
    a = model.evaluate(np.zeros(3))
    b = model.evaluate(dx)
    expected = (1. + .5 * dx[1]) * dx[1] + (2. + .5 * (dx[2] - dx[1])) * (dx[2] - dx[1])
    assert a.value == b.value
    assert a.energy_change_to(b) == pytest.approx(expected, rel=1e-12, abs=0)


def test_python_shell_material_supports_energy_change():
    class QuadraticForms(fem.PyShellMaterial):
        num_parameters = 1

        def eval(self, ab, ab_bar, thickness, theta, *, outputs):
            k = theta[:, 0] * thickness
            d = ab - ab_bar
            n = len(ab)
            return {
                'W': .5 * k * np.sum(d * d, axis=1),
                'dW_dab': k[:, None] * d,
                'd2W_dab2': k[:, None, None] * np.eye(6),
                'd2W_dab_dtheta': (thickness[:, None] * d)[..., None],
                'd2W_dab_dabarbbar': -k[:, None, None] * np.eye(6),
            }

        def eval_energy_change(self, ab_start, ab_end, strain_start, delta_ab, ab_bar, thickness, theta):
            k = theta[:, 0] * thickness
            return k * np.sum(delta_ab * (strain_start + .5 * delta_ab), axis=1)

    X = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]) + 10.
    mapping = dof.StencilDofMap(3, [[0, 1, 2]], 3)
    rest = fem.TriangleMidEdgeRestData(X, [-1] * 3)
    material = QuadraticForms()
    assert material.supports_energy_change
    model = fem.ShellFemEnergy(material, mapping, [rest], [.2], [np.array([3.])], [np.eye(3)])
    u0 = np.zeros(9)
    du = np.zeros(9)
    du[3] = 2.**-45
    a = model.evaluate(u0)
    b = model.evaluate(u0 + du)
    forms = fem.eval_triangle_mid_edge_form_change(rest, u0.reshape(3, 3), (u0 + du).reshape(3, 3), du.reshape(3, 3))
    expected = .5 * rest.sqrt_det_a_bar * .6 * float(forms.delta_ab @ (forms.strain_start + .5 * forms.delta_ab))
    assert a.energy_change_to(b) == pytest.approx(expected, rel=1e-12, abs=0)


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


def neohookean_unit_tet(lam, mu):
    nodes = np.vstack([np.zeros(3), np.eye(3)])
    topology = mesh.TetTopology(4, np.array([[0, 1, 2, 3]], dtype=np.int32))
    mapping = dof.VertexDofMap(topology, 3)
    material = fem.PointwiseVolumetricAdapter[fem.NeoHookean]()
    model = fem.VolumetricFemEnergy[fem.TetP1Basis, fem.TetCentroidQuadrature](
        material, mapping, rest_fields(fem.InterpolatedResponse[fem.TetP1Basis], mapping, nodes.ravel()),
        constant_fields(np.eye(3), 1), constant_fields(np.array([lam, mu]), 1))
    assert material.supports_energy_change

    return model


def test_neohookean_sub_ulp_stretch_from_rest():
    model = neohookean_unit_tet(2., 3.)

    def at(stretch):
        u = np.zeros(12)
        u[3] = stretch
        return model.evaluate(u)

    h = 2.**-58
    for p, q in [(0., h), (h, 2*h)]:
        a, b = at(p), at(q)
        # The first surviving term is (mu + lambda/2) * stretch^2, times tet volume 1/6.
        expected = (3. + 2./2) * (q*q - p*p) / 6
        assert a.value == b.value == 0.
        assert a.energy_change_to(b) == pytest.approx(expected, rel=2e-14, abs=0)
        assert b.energy_change_to(a) == pytest.approx(-expected, rel=2e-14, abs=0)

def assert_tet_change(model, G0, G1, expected):
    # On the unit tet the three non-origin vertices sample the columns of grad u.
    a, b = (model.evaluate(np.r_[np.zeros(3), G.T.ravel()]) for G in (G0, G1))
    assert a.energy_change_to(b) == pytest.approx(expected, rel=2e-14, abs=0)
    assert b.energy_change_to(a) == pytest.approx(-expected, rel=2e-14, abs=0)


def test_neohookean_skew_increment_quartic_work():
    model = neohookean_unit_tet(2., 3.)
    h = 2.**-30
    G = np.array([[0., -h, 0.], [h, 0., 0.], [0., 0., 0.]])
    # J = 1+h^2, W = mu*(h^2-log J) + lambda/2*(log J)^2.
    for p, q in [(0, 1), (1, 2)]:
        assert_tet_change(model, p*G, q*G, 2.5 * (q**4-p**4) * h**4 / 6)


@pytest.mark.parametrize("lam", [0., 2.])
def test_neohookean_sub_ulp_stretch_after_half_turn(lam):
    model = neohookean_unit_tet(lam, 3.)
    G = np.diag([-2., -2., 0.])
    h = 2.**-58
    # Rotating about the stretch axis leaves the uniaxial density unchanged.
    assert_tet_change(model, G, G + np.diag([0., 0., h]), (3. + lam/2) * h*h / 6)


@pytest.mark.parametrize("lam,mu", [(2.**1000, 3.), (0., 2.**1000)])
def test_neohookean_weighted_work_survives_underflow(lam, mu):
    model = neohookean_unit_tet(lam, mu)
    h = 2.**-560
    # h*h underflows, but the weighted quadratic work is representable.
    assert_tet_change(model, np.zeros((3, 3)), np.diag([h, 0., 0.]), ((mu + lam/2) * h) * h / 6)
