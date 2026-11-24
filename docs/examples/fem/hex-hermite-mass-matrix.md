# Consistent mass with Hex Hermite velocity DOFs

Use the existing `HexMesh` with `basis=fem.HexHermiteBasis` and a density
callback. It receives the zero-based cell index and the **physical rest
position** of the integration point. Return a finite positive mass per unit rest
volume. A uniform material can use `density=lambda cell, X: 6.0`.

```python
M = fem.assemble_volume_mass_matrix(box, basis=fem.HexHermiteBasis, density=density)
```

In C++, include `<litepgo/fem/assembly/volume_mass_matrix.hpp>`, link
`litepgo::fem`, and call
`fem::assemble_volume_mass_matrix(box, fem::HexHermiteBasis{}, density)`.
The result is a C++ `SpMat` or SciPy CSC matrix of shape `(24*N, 24*N)`.
Generalized displacement `u` and velocity `v` share the same physical
value and derivative slots. Their index is `24*vertex + 3*slot + component`.
The rest geometry must be a positive axis-aligned affine box in Hex corner
order, as required by the [Hermite DOF transform](../../guide/fem/hermite.md).

## Physical mass matrix

For cell side lengths $h_x,h_y,h_z$, take the 64 reference Hermite shape
values $N_q$ at each Gauss point. The diagonal matrix $S$ repeats the slot
scales $(1,h_x,h_y,h_z,h_xh_y,h_xh_z,h_yh_z,h_xh_yh_z)$ at each corner.
Writing $V=h_xh_yh_z$, a single velocity component has local mass matrix

$$
M_e = V\sum_q w_q\,\rho(e,X_q)\,(S N_q)(S N_q)^T .
$$

Four Gauss points per axis evaluate the density at 64 physical rest positions
per cell. The rule integrates affine density exactly up to roundoff, since each
shape-function product has degree at most six per axis. Other density fields
are sampled by the same rule. Each component receives its own copy of the
scalar block, and adjacent cells contribute to the same global physical slots.
Products of derivative shapes can give negative off-diagonal entries.

## Check kinetic energy from derivative slots

The example uses the box $[1,3]\times[2,5]\times[0,1]$ and the velocity
$v_x=(X_x-1)(3-X_x)$, with the other components zero. All corner velocities
vanish. The physical $X$-derivative of $v_x$ equals $+2$ on the left and
$-2$ on the right, which produces a nonzero interior velocity. Both programs
compute kinetic energy as $v^TMv/2$. To measure total mass they use $t^TMt$,
where $t$ has unit x-translation in each value slot and zero derivative slots.

| Density callback | Total mass | Kinetic energy |
| --- | ---: | ---: |
| Constant 6 | 36 | 9.6 |
| AffineResponse representing $6+3X_y$ | 99 | 26.4 |

Run from the LitePGO repository root after configuring the release build.

```sh
cmake --build build/release --target hex_hermite_mass_matrix litepgo_python
build/release/examples/fem/assembly/hex_hermite_mass_matrix
PYTHONPATH=build/release/python uv run --no-sync python examples/fem/assembly/hex_hermite_mass_matrix.py
```

::: details Python example
<<< ../../../examples/fem/assembly/hex_hermite_mass_matrix.py
:::

::: details C++ example
<<< ../../../examples/fem/assembly/hex_hermite_mass_matrix.cpp
:::
