# Merge meshes and split components

These examples assemble two coincident tetrahedra with independent vertex
IDs and recover their two connected components. Python also maps surface
vertices to their input body after boundary extraction.
See [mesh data and topology](../../guide/mesh/data.md#merging-meshes-and-splitting-connected-components)
for the index conventions.

```sh
cmake --build build/release --target mesh_components litepgo_python
build/release/examples/mesh/mesh_components
python examples/mesh/mesh_components.py
```

## Python

<<< ../../../examples/mesh/mesh_components.py

## C++

<<< ../../../examples/mesh/mesh_components.cpp
