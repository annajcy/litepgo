"""Track body IDs from a pair of tetrahedra to their boundary triangles."""
import numpy as np
from litepgo import mesh


def main():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    tet = mesh.TetMesh(points, np.array([[0, 1, 2, 3]]))
    merged = mesh.merge_meshes([tet, tet])
    boundary = mesh.extract_surface_with_vertices(merged.mesh)
    body = np.searchsorted(merged.vertex_offsets[1:], boundary.vertices, side="right")
    np.testing.assert_array_equal(np.bincount(body), [4, 4])

    parts = mesh.split_connected_components(merged.mesh)
    np.testing.assert_array_equal(parts[1].cell_ids, [1])
    print(f"Bodies = {len(parts)}, upper vertex offset = {merged.vertex_offsets[1]}")


if __name__ == "__main__":
    main()
