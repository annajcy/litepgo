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

`mesh.merge_meshes([lower, upper])` accepts a nonempty sequence of triangle,
tetrahedral, or hexahedral meshes of the same type. It returns a new mesh
and two integer arrays. For input number `i`, the half-open range
`vertex_offsets[i]:vertex_offsets[i+1]` contains its vertices in input order.
`cell_offsets` gives the corresponding cell ranges. An empty input mesh
contributes an empty range. Each cell keeps its corner order. Coincident
vertices in separate inputs retain independent global IDs.

`mesh.split_connected_components(m)` returns one part per component. Cells
are connected through shared vertex IDs, including a single shared corner.
Each unused vertex forms a one-vertex part with zero cells. A mesh with zero
vertices produces an empty list. Parts are ordered by their smallest original
vertex ID. Each part preserves input order for both vertices and cells.

The following identities relate local and input numbering for a part:

```python
part = mesh.split_connected_components(m)[0]
np.testing.assert_array_equal(part.mesh.positions, m.positions[part.vertex_ids])
np.testing.assert_array_equal(part.vertex_ids[part.mesh.cells], m.cells[part.cell_ids])
```

Use merge offsets to track the source body even if that body has several
connected components. After boundary extraction, recover body IDs with
`np.searchsorted(merged.vertex_offsets[1:], boundary.vertices, side="right")`.

In C++, include `<litepgo/mesh/mesh_components.hpp>` and link `litepgo::mesh`.
`merge_meshes<K>(inputs)` takes a span of meshes and returns `MergedMesh<K>`.
`split_connected_components(mesh)` returns a vector of `MeshComponent<K>`.
The offset and ID fields are integer vectors. See the [paired runnable examples](../../examples/mesh/mesh-components.md).
