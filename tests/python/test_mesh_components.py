import numpy as np
import pytest

from litepgo import mesh


@pytest.fixture(params=[(mesh.TriangleMesh, 3), (mesh.TetMesh, 4), (mesh.HexMesh, 8)])
def kind(request):
    return request.param


def test_merge_preserves_ids_even_at_identical_positions(kind):
    cls, k = kind
    xyz = np.arange(3*k, dtype=float).reshape(k, 3)
    cells = np.arange(k-1, -1, -1).reshape(1, k)
    m = cls(xyz, cells)
    empty = cls(np.empty((0, 3)), np.empty((0, k), dtype=np.int32))
    result = mesh.merge_meshes([m, empty, m])
    np.testing.assert_array_equal(result.vertex_offsets, [0, k, k, 2*k])
    np.testing.assert_array_equal(result.cell_offsets, [0, 1, 1, 2])
    np.testing.assert_array_equal(result.mesh.positions, np.vstack([xyz, xyz]))
    np.testing.assert_array_equal(result.mesh.cells, np.vstack([cells, cells+k]))
    parts = mesh.split_connected_components(result.mesh)
    assert len(parts) == 2
    for i, part in enumerate(parts):
        np.testing.assert_array_equal(part.vertex_ids, np.arange(k) + i*k)
        np.testing.assert_array_equal(part.mesh.cells, m.cells)
        np.testing.assert_array_equal(part.cell_ids, [i])
    assert mesh.split_connected_components(empty) == []


def test_split_interleaved_cells_sharing_one_vertex_and_unused_vertices(kind):
    cls, k = kind
    # Even IDs form one component via a single shared vertex. Odd IDs form another.
    a = 2*np.arange(2*k-1)
    b = 2*np.arange(k) + 1
    cells = np.array([b[::-1], a[k-1:][::-1], a[:k]])
    n = int(a[-1]) + 2
    xyz = np.arange(n*3, dtype=float).reshape(n, 3)
    pieces = mesh.split_connected_components(cls(xyz, cells))
    unused = np.setdiff1d(np.arange(n), np.concatenate([a, b]))
    expected = [(a, [1, 2]), (b, [0]), *(([v], []) for v in unused)]
    assert len(pieces) == len(expected)
    for part, (vertices, original_cells) in zip(pieces, expected):
        np.testing.assert_array_equal(part.vertex_ids, vertices)
        np.testing.assert_array_equal(part.cell_ids, original_cells)
        np.testing.assert_array_equal(part.mesh.positions, xyz[part.vertex_ids])
        np.testing.assert_array_equal(part.vertex_ids[part.mesh.cells], cells[part.cell_ids])


def test_merge_requires_nonempty_homogeneous_inputs():
    with pytest.raises(ValueError, match="at least one"):
        mesh.merge_meshes([])
    xyz = np.zeros((4, 3))
    with pytest.raises(TypeError):
        mesh.merge_meshes([mesh.TriangleMesh(xyz, np.array([[0, 1, 2]])),
                           mesh.TetMesh(xyz, np.array([[0, 1, 2, 3]]))])
