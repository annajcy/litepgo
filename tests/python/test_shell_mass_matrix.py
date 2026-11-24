import numpy as np
import pytest
from scipy.sparse import isspmatrix_csc

from litepgo import fem, mesh


def triangle(indices=(0, 1, 2)):
    vertices = np.array([[4., 5., 6.], [4., 7., 6.], [4., 5., 9.]])
    return mesh.TriangleMesh(vertices, np.array([indices], dtype=np.int32))


@pytest.mark.parametrize("indices", [(0, 1, 2), (2, 1, 0)])
def test_quadratic_density_on_translated_vertical_triangle(indices):
    def density(face, X):
        assert face == 0 and X[0] == 4.
        r = (X[1] - 5.) / 2.
        return 1. + r**2

    M = fem.assemble_shell_mass_matrix(triangle(indices), thickness=1/3, density=density)
    # Area times thickness is one. Average of r^k over the face is 2/((k+1)(k+2)).
    assert isspmatrix_csc(M) and M.has_canonical_format
    assert M[::3, ::3].sum() == pytest.approx(1 + 1/6)
    assert M[3, 3] == pytest.approx(1/6 + 1/15)
    assert M[0, 3] == pytest.approx(1/12 + 1/60)


@pytest.mark.parametrize("value", [0., -1., np.inf, np.nan])
def test_invalid_density_and_thickness(value):
    with pytest.raises(ValueError, match="density"):
        fem.assemble_shell_mass_matrix(triangle(), thickness=1., density=lambda face, X: value)
    with pytest.raises(ValueError, match="thickness"):
        fem.assemble_shell_mass_matrix(triangle(), thickness=value, density=lambda face, X: 1.)


@pytest.mark.parametrize("edge,thickness,density", [
    (1e-50, 1e100, 1e300),
    (1e50, 1e-100, 1e-300),
])
def test_compensating_mass_scales(edge, thickness, density):
    surface = mesh.TriangleMesh(np.diag([edge, edge, 0.]), np.array([[0, 1, 2]], dtype=np.int32))
    M = fem.assemble_shell_mass_matrix(surface, thickness=thickness, density=lambda face, X: density)
    # edge^2 * thickness = 1 for both triangles.
    np.testing.assert_allclose(M[0, 0], density / 12, rtol=1e-13, atol=0)


def test_rejects_degenerate_rest_face():
    surface = mesh.TriangleMesh(np.zeros((3, 3)), np.array([[0, 1, 2]], dtype=np.int32))
    with pytest.raises(ValueError, match="area at face 0"):
        fem.assemble_shell_mass_matrix(surface, thickness=.1, density=lambda face, X: 1.)


def test_density_must_be_callable_even_on_empty_mesh():
    empty = mesh.TriangleMesh(np.zeros((3, 3)), np.empty((0, 3), dtype=np.int32))
    with pytest.raises(TypeError, match="callable"):
        fem.assemble_shell_mass_matrix(empty, thickness=1., density=1.)

    def no_density_samples(face, X):
        pytest.fail("empty mesh sampled density")

    M = fem.assemble_shell_mass_matrix(empty, thickness=1., density=no_density_samples)
    assert M.shape == (9, 9) and M.nnz == 0
