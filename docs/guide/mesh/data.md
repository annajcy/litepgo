# Mesh data and topology

Create a mesh from position and connectivity arrays. A mesh owns geometry; a
DOF map or material model is a separate object.

## Construct and inspect a mesh

```python
import numpy as np
from litepgo import mesh

positions = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
faces = np.array([[0, 1, 2]], dtype=np.int32)
topology = mesh.TriangleTopology(3, faces)
surface = mesh.TriangleMesh(positions, topology)
assert surface.positions.shape == (3, 3)
assert surface.cells.shape == (1, 3)
```

`TriangleMesh`, `TetMesh`, and `HexMesh` correspond to cells with 3, 4, and 8
vertices. `QuadTopology` also exists for parameter-domain data. Python positions
and cell properties return independent copies: construct a new mesh to change
its coordinates. In C++, `MeshData<K>` combines a packed xyz vector and
`MeshTopology<K>`; VEG input returns a tet/hex variant.

## Merging meshes and splitting connected components

Both operations create meshes with their own geometry and connectivity. All
indices are zero-based. Python offset and ID properties return independent
one-dimensional NumPy integer arrays.

### `merge_meshes(inputs)`

Pass a nonempty sequence of `TriangleMesh`, `TetMesh`, or `HexMesh` objects
of one type. The result's `mesh` has that type. It concatenates positions and
cells in input order, preserves each cell's corner order, and retains distinct
vertex IDs even when coordinates coincide.

For `n` inputs, both offset arrays have length `n + 1`. They start at zero
and end at the total number of vertices or cells in the merged mesh.

| Field | Mapping for input mesh `i` |
| --- | --- |
| `vertex_offsets` | Local vertex `v` has merged vertex ID `vertex_offsets[i] + v`. |
| `cell_offsets` | Local cell `c` has merged cell ID `cell_offsets[i] + c`. |

An input owns the half-open range between successive offsets. For example,
two four-vertex tetrahedra with an empty mesh between them give vertex
offsets `[0, 4, 4, 8]` and cell offsets `[0, 1, 1, 2]`. Vertex 0 of the
last input becomes merged vertex 4 and its cell 0 becomes merged cell 1.
In Python, an empty sequence raises `ValueError` and mixed mesh types raise
`TypeError`. Individual meshes with zero cells are valid and contribute all
their vertices, including unused ones.

### `split_connected_components(m)`

Cells belong to the same component if a chain of cells links them through
shared vertex IDs. One shared corner suffices, including for tetrahedra.
Geometrically touching cells with disjoint IDs remain separate in the absence
of such a chain. Each unused vertex forms a one-vertex, zero-cell component.
A mesh with zero vertices yields an empty list.

The list is ordered by each component's smallest input vertex ID. Inside a
part, vertices and cells retain their respective input order, with compact
local numbering starting at zero. Each input vertex and each input cell
appears exactly once across the parts.

| Field | Meaning |
| --- | --- |
| `part.mesh` | A mesh of the input type whose cells index its own local vertices. |
| `part.vertex_ids[v]` | Vertex ID in `m` corresponding to local vertex `v`. |
| `part.cell_ids[c]` | Cell ID in `m` corresponding to local cell `c`. |

For example, the two triangles below have interleaved input vertex IDs.
The component containing vertex 0 comes first even though its cell comes second.

```python
points = np.repeat(positions, 2, axis=0)  # positions from the triangle above
m = mesh.TriangleMesh(points, np.array([[5, 1, 3], [4, 0, 2]], dtype=np.int32))
part = mesh.split_connected_components(m)[0]
np.testing.assert_array_equal(part.vertex_ids, [0, 2, 4])
np.testing.assert_array_equal(part.cell_ids, [1])
np.testing.assert_array_equal(part.mesh.cells, [[2, 0, 1]])
np.testing.assert_array_equal(part.mesh.positions, m.positions[part.vertex_ids])
np.testing.assert_array_equal(part.vertex_ids[part.mesh.cells], m.cells[part.cell_ids])
```

### Tracking a body through boundary extraction

Merge offsets identify the source input. Split uses topological connectivity, so one input body with two disconnected pieces produces two parts. For a contact
simulation, keep the merge offsets when the body identity matters. After
boundary extraction, `boundary.vertices[j]` maps surface vertex `j` to its
merged volume vertex ID. Looking up that ID in the offsets gives its source
body, including when empty inputs create repeated offsets.

```python
merged = mesh.merge_meshes([lower, upper])
boundary = mesh.extract_surface_with_vertices(merged.mesh)
surface_body = np.searchsorted(merged.vertex_offsets[1:], boundary.vertices, side="right")
```

In C++, include `<litepgo/mesh/mesh_components.hpp>` and link `litepgo::mesh`.
`merge_meshes<K>(inputs)` takes a span of meshes and returns `MergedMesh<K>`.
`split_connected_components(mesh)` returns a vector of `MeshComponent<K>`.
The offset and ID fields are integer vectors. See the [paired runnable examples](../../examples/mesh/mesh-components.md).
