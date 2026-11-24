# Triangle shell mass matrix

Use `fem.assemble_shell_mass_matrix(mesh, thickness=h, density=rho)` on a
`TriangleMesh` to get a SciPy CSC matrix of shape `(3*N, 3*N)` for `N`
vertices. In C++, include `<litepgo/fem/assembly/shell_mass_matrix.hpp>`,
link `litepgo::fem` and call `fem::assemble_shell_mass_matrix(mesh, h, rho)`.

The callback `rho(face, X)` takes the zero-based face index and a 3D point on
the physical rest midsurface. It returns positive finite mass per unit rest
volume. The uniform rest thickness `h` is a positive finite length. For a
uniform material, pass a callback such as `lambda face, X: 1000.0`.

## Consistent translational mass

For each rest triangle of area $A$, the contribution is

$$
M^e_{ij} = h\int_{A} \rho(e,X)\,N_i(X)N_j(X)\,dA\ I_3 .
$$

Here $N_i$ are the three barycentric shape functions. A symmetric six-point
triangle rule integrates this expression exactly for density fields of degree
up to two on each face. With constant density the scalar block has diagonal
entries $\rho h A/6$ and off-diagonal entries $\rho h A/12$.
Only the three face vertices carry translational inertia. Shared vertices
accumulate contributions from all incident triangles. Displacement and
velocity both use vertex-major xyz ordering.

## Example

The unit right triangle has thickness $1/5$ and density $6(1+x)$. Its total
mass is $4/5$, obtained by applying the matrix to a unit translation. For
the linear velocity field $v=(x,0,0)$ the kinetic energy $v^T M v/2$ is
$2/25$.

```sh
cmake --build build/release --target shell_mass_matrix litepgo_python
build/release/examples/fem/assembly/shell_mass_matrix
PYTHONPATH=build/release/python uv run --no-sync python examples/fem/assembly/shell_mass_matrix.py
```

### Python

<<< ../../../examples/fem/assembly/shell_mass_matrix.py

### C++

<<< ../../../examples/fem/assembly/shell_mass_matrix.cpp
