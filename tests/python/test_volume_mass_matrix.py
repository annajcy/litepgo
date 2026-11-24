import numpy as np
import pytest
from scipy.sparse import isspmatrix_csc

from litepgo import fem, mesh


def tet(apex=1.0):
    X = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., apex]])
    return mesh.TetMesh(X, np.array([[0, 1, 2, 3]], dtype=np.int32))


def assemble(m, density):
    return fem.assemble_volume_mass_matrix(m, basis=fem.TetP1Basis, density=density)


def test_consistent_mass():
    M = assemble(tet(), lambda cell, X: 3.)
    assert isspmatrix_csc(M)
    assert M.has_canonical_format
    np.testing.assert_allclose(M.toarray(), np.kron(np.ones((4, 4)) + np.eye(4), np.eye(3)) / 40)


@pytest.mark.parametrize("apex", [0., -1.])
def test_invalid_geometry(apex):
    with pytest.raises(ValueError, match="volume"):
        assemble(tet(apex), lambda cell, X: 1.)


def test_unsupported_basis():
    with pytest.raises(TypeError, match="TetP1Basis"):
        fem.assemble_volume_mass_matrix(tet(), basis=fem.HexQ1Basis, density=lambda cell, X: 1.0)


def test_empty_connectivity_preserves_unused_dofs():
    M = assemble(mesh.TetMesh(np.ones((2, 3)), np.empty((0, 4), dtype=np.int32)), lambda cell, X: 1.)
    assert M.shape == (6, 6)
    assert M.nnz == 0


@pytest.mark.parametrize("basis", [fem.TetP1Basis, fem.HexQ1Basis, fem.HexHermiteBasis])
@pytest.mark.parametrize("density", [3., [3.], np.array([3.]), None])
def test_density_must_be_callable(basis, density):
    m = tet() if basis is fem.TetP1Basis else mesh.HexMesh(
        CORNERS.astype(float), np.arange(8, dtype=np.int32).reshape(1, 8))
    with pytest.raises(TypeError, match="callable"):
        fem.assemble_volume_mass_matrix(m, basis=basis, density=density)


def test_tet_density_callback():
    M = assemble(tet(), lambda cell, X: 2. + X[0])
    assert M[3, 3] == pytest.approx(1 / 24)
    assert M[0, 3] == pytest.approx(7 / 360)
    assert M[::3, ::3].sum() == pytest.approx(3 / 8)


CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                    [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])


def hex_mass(vertices, density, basis=fem.HexQ1Basis):
    hex_mesh = mesh.HexMesh(vertices, np.arange(8, dtype=np.int32).reshape(1, 8))
    return fem.assemble_volume_mass_matrix(hex_mesh, basis=basis, density=density)


@pytest.mark.parametrize("density", [6., 5e307])
def test_nonaffine_hex_full_matrix(density):
    X = CORNERS.astype(float)
    X[:, 1:] *= 1 + X[:, :1]
    M = hex_mass(X, lambda cell, X: density)
    assert isspmatrix_csc(M) and M.has_canonical_format
    # Exact 1-D integrals: in x the product of two linears is weighted by (1+x)^2.
    x_mass = np.array([[8/15, 23/60], [23/60, 31/30]])
    line_mass = (np.eye(2) + 1) / 6
    x, y, z = CORNERS.T
    block = x_mass[np.ix_(x, x)] * line_mass[np.ix_(y, y)] * line_mass[np.ix_(z, z)]
    np.testing.assert_allclose(M.toarray() / density, np.kron(block, np.eye(3)), rtol=1e-13, atol=0)


def test_hex_unrepresentable_mass_entry():
    with pytest.raises(OverflowError, match="mass coefficient"):
        hex_mass(4. * CORNERS, lambda cell, X: 1e308)


def test_hex_density_callback_on_translated_nonaffine_cell():
    X = CORNERS.astype(float)
    X[:, 1:] *= 1 + X[:, :1]
    X += [5., 7., 11.]
    M = hex_mass(X, lambda cell, X: 2. + (X[0] - 5.))
    # Exact x integrals with weight (2+r)*(1+r)^2.
    x_mass = np.array([[37/30, 59/60], [59/60, 173/60]])
    line_mass = (np.eye(2) + 1) / 6
    x, y, z = CORNERS.T
    block = x_mass[np.ix_(x, x)] * line_mass[np.ix_(y, y)] * line_mass[np.ix_(z, z)]
    np.testing.assert_allclose(M.toarray(), np.kron(block, np.eye(3)), rtol=1e-13, atol=0)


@pytest.mark.parametrize("density", [0., -1., np.nan, np.inf])
def test_callback_rejects_invalid_samples(density):
    with pytest.raises(ValueError, match="density"):
        assemble(tet(), lambda cell, X: density)
    with pytest.raises(ValueError, match="density"):
        hex_mass(CORNERS.astype(float), lambda cell, X: density)
    with pytest.raises(ValueError, match="density"):
        hex_mass(CORNERS.astype(float), lambda cell, X: density, fem.HexHermiteBasis)


def test_hex_shared_face_and_unused_vertex():
    X = np.vstack([CORNERS, CORNERS[4:] + [0, 0, 2], [10, 10, 10]]).astype(float)
    cells = np.stack([np.arange(8), np.arange(4, 12)]).astype(np.int32)
    M = fem.assemble_volume_mass_matrix(mesh.HexMesh(X, cells), basis=fem.HexQ1Basis, density=lambda cell, X: 2.)
    np.testing.assert_allclose(M.diagonal()[::3], np.repeat([2/27, 6/27, 4/27, 0.], [4, 4, 4, 1]))
    v = np.tile([0., 2., 0.], len(X))
    np.testing.assert_allclose(0.5 * v @ (M @ v), 12.)


@pytest.mark.parametrize("height", [0., -1.])
def test_hex_invalid_geometry(height):
    X = CORNERS.astype(float)
    X[:, 2] *= height
    with pytest.raises(ValueError, match="Jacobian at cell 0"):
        hex_mass(X, lambda cell, X: 1.)


def test_hermite_all_slots_match_analytic_tensor_product():
    lengths = np.array([2., 3., 4.])
    M = hex_mass([5., -3., 2.] + CORNERS * lengths, lambda cell, X: 2., fem.HexHermiteBasis)
    assert isspmatrix_csc(M) and M.has_canonical_format
    # Exact integral of [left value, left slope, right value, right slope] cubic shapes.
    gram = np.array([[156, 22, 54, -13], [22, 4, 13, -3],
                     [54, 13, 156, -22], [-13, -3, -22, 4]]) / 420
    orders = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1], [1,1,0], [1,0,1], [0,1,1], [1,1,1]])
    indices = (2 * CORNERS[:, None, :] + orders).reshape(64, 3)
    block = np.full((64, 64), 2. * lengths.prod())
    for axis, length in enumerate(lengths):
        ix = indices[:, axis]
        scale = length ** (ix % 2)
        block *= gram[np.ix_(ix, ix)] * np.outer(scale, scale)
    np.testing.assert_allclose(M.toarray(), np.kron(block, np.eye(3)), rtol=1e-13, atol=0.)
    np.linalg.cholesky(M.toarray())


def test_hermite_rejects_sheared_rest_box():
    X = CORNERS.astype(float)
    X[:, 0] += 0.25 * X[:, 1]
    with pytest.raises(ValueError, match="axis-aligned"):
        hex_mass(X, lambda cell, X: 1., fem.HexHermiteBasis)


def test_hermite_propagates_density_exception():
    def density(cell, X):
        raise RuntimeError("density lookup failed")
    with pytest.raises(RuntimeError, match="density lookup failed"):
        hex_mass(CORNERS.astype(float), density, fem.HexHermiteBasis)
