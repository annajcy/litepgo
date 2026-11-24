# Consistent mass of a P1 tetrahedral mesh

Use `fem.assemble_volume_mass_matrix(mesh, basis=fem.TetP1Basis, density=rho)`
to integrate kinetic energy on the reference mesh. The result is a SciPy CSC
matrix of shape `(3*N, 3*N)` for `N` mesh vertices. Generalized displacement
`u` and generalized velocity `v` share vertex-major xyz ordering.
Entry `3*i + c` is component `c` of vertex `i`. The matrix includes all DOFs,
including zero rows and columns for unused vertices.

In C++, include `<litepgo/fem/assembly/volume_mass_matrix.hpp>`, link
`litepgo::fem`, and call
`fem::assemble_volume_mass_matrix(mesh, fem::TetP1Basis{}, density)`.
The return type is `litepgo::SpMat`. Pass a callable `density(cell, X)` in both languages. For uniform density, return a constant from the callback. The
callable receives the zero-based cell index and the integration point's physical
position in the reference mesh. Density must be positive and finite, in mass
per unit rest volume.

## Element formula

For four vertices in Tet P1 order, the rest volume is
$V_e=\det[X_1-X_0,X_2-X_0,X_3-X_0]/6$ and must be positive.
With constant density $\rho$ throughout the mesh, the exact mass block for vertices
$i,j$ is

$$
M_{ij}^{(e)}
= I_3\int_{\Omega_e}\rho N_i N_j\,dV
= \frac{\rho V_e}{20}(1+\delta_{ij}) I_3.
$$

A density field is sampled inside the integral. The quadrature rule
integrates cubic polynomials exactly, including the product
$\rho(X)N_iN_j$ for affine density.

Entries shared by adjacent tetrahedra add together. Compute kinetic energy as
$\tfrac12 v^\mathsf{T} M v$. In the example the reference tetrahedron has
volume $1/6$, density $6$, and velocity field $v(X)=(X_x,0,0)$.
Only the x component at vertex 1 is nonzero, so the energy is $M_{33}/2=0.05$
using zero-based scalar indices.

## Spatially varying density

The same tetrahedron and velocity also exercise the field API. A scalar
[`AffineResponse`](../../guide/fem/fields.md) represents
$\rho(X)=6+3X_y$. The density callback evaluates the response at the
physical rest point supplied by the assembler and returns its first
component.

On the unit reference tetrahedron $\hat\Omega$, the exact mass and
kinetic energy are

$$
m=\int_{\hat\Omega}(6+3y)\,dV=\frac98,\qquad
\tfrac12 v^\mathsf{T} Mv
=\tfrac12\int_{\hat\Omega}(6+3y)x^2\,dV=\frac{13}{240}.
$$

The example checks the mass by summing one coordinate block and checks the
kinetic energy with the assembled matrix.

## Run the example

From the LitePGO repository root with a configured release build:

```sh
cmake --build build/release --target tet_p1_mass_matrix litepgo_python
build/release/examples/fem/assembly/tet_p1_mass_matrix
PYTHONPATH=build/release/python uv run --no-sync python examples/fem/assembly/tet_p1_mass_matrix.py
```

Both programs check the analytic results and print

```text
Kinetic energy = 0.05
Variable density mass = 1.125, kinetic energy = 0.0541667
```

::: details Python example
<<< ../../../examples/fem/assembly/tet_p1_mass_matrix.py
:::

::: details C++ example
<<< ../../../examples/fem/assembly/tet_p1_mass_matrix.cpp
:::
