# Consistent mass of a Q1 hexahedral mesh

In Python call `fem.assemble_volume_mass_matrix(mesh, basis=fem.HexQ1Basis, density=rho)`
on a `HexMesh`. The result is a SciPy CSC matrix of shape `(3*N, 3*N)` for
`N` vertices. In C++, include `<litepgo/fem/assembly/volume_mass_matrix.hpp>`,
link `litepgo::fem`, and call `fem::assemble_volume_mass_matrix(mesh, fem::HexQ1Basis{}, rho)`
to obtain a `litepgo::SpMat`. Pass a callable `density(cell, X)` in both languages. For uniform density, return a constant from the callback. The callable
receives the zero-based cell index and the integration point's physical
position in the reference mesh. Density must be positive and finite, in mass
per unit rest volume. Generalized displacement `u` and velocity `v` both use
vertex-major xyz order.

## Element integral

Each cell uses the eight Q1 rest positions in corner order
`000, 100, 110, 010, 001, 101, 111, 011` on the unit cube. The same
trilinear shape functions interpolate the geometry and velocity. Writing
$X(\xi)=\sum_i N_i(\xi)X_i$, the block between vertices $i$ and $j$ is

$$
M^{(e)}_{ij}
= I_3\int_{[0,1]^3} \rho(e,X(\xi))N_i(\xi)N_j(\xi)\,
  \det\!\left(\frac{\partial X}{\partial\xi}\right)\,d\xi .
$$

Assembly uses four Gauss–Legendre points on each axis. For trilinear geometry
and constant density the integrand has degree at most four in each axis, so
this rule integrates the mass entries exactly up to roundoff. A callable
is evaluated at the same integration points. Reference shape-function products
are reused across cells, while the geometric Jacobian is evaluated per cell
and quadrature point. Shared vertices accumulate the contributions from all
incident cells. Unused vertices retain zero rows and columns.

Supply an orientation-preserving rest map. The implementation checks the
Jacobian determinant at all 64 integration points. These sampled checks
do not certify positivity everywhere inside a folded cell.

## Example with a varying cross-section

The map $X(r,s,t)=(r,(1+r)s,(1+r)t)$ produces a square section with side
length $1+r$. The example sets $\rho=6$ and $v(X)=(X_x,0,0)$. Q1 reproduces
this velocity exactly. The analytic kinetic energy is

$$
\tfrac12 v^\mathsf{T} M v
=3\int_0^1 r^2(1+r)^2\,dr=3.1 .
$$

## Spatially varying density

Using the same cell and velocity, a scalar
[`AffineResponse`](../../guide/fem/fields.md) represents
$\rho(X)=6+3X_y$. The callback evaluates the response at each integration
point in the physical reference mesh. On this cell, the physical coordinate
is $X_y=(1+r)s$, so the density varies across each section and the section
average is $6+\tfrac32(1+r)$. The analytic checks are

$$
\begin{aligned}
m&=\int_0^1 \bigl(6+\tfrac32(1+r)\bigr)(1+r)^2\,dr=\frac{157}{8},\\
\tfrac12v^\mathsf{T}Mv
&=\tfrac12\int_0^1 r^2\bigl(6+\tfrac32(1+r)\bigr)(1+r)^2\,dr
=\frac{359}{80}.
\end{aligned}
$$

The example checks the mass by summing one coordinate block and checks the
kinetic energy with the assembled matrix.

## Run the example

Run from the LitePGO repository root with a configured release build:

```sh
cmake --build build/release --target hex_q1_mass_matrix litepgo_python
build/release/examples/fem/assembly/hex_q1_mass_matrix
PYTHONPATH=build/release/python uv run --no-sync python examples/fem/assembly/hex_q1_mass_matrix.py
```

Both programs check the analytic results and print

```text
Kinetic energy = 3.1
Variable density mass = 19.625, kinetic energy = 4.4875
```

::: details Python example
<<< ../../../examples/fem/assembly/hex_q1_mass_matrix.py
:::

::: details C++ example
<<< ../../../examples/fem/assembly/hex_q1_mass_matrix.cpp
:::
