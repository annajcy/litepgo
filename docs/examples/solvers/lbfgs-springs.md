# L-BFGS spring relaxation

Three springs in series have stiffnesses 1, 2 and 4. The two endpoint
displacements are fixed at 0 and 0.7. L-BFGS minimizes the total spring energy
over the two internal displacements. Check the result by computing the common
spring force, `0.7 / (1 + 1/2 + 1/4) = 0.4`. The equilibrium displacements are
`[0, 0.4, 0.6, 0.7]`.

The example runs one native solve using the default preconditioner and Armijo
policy, checks the termination status, and verifies both the fixed values and
the three spring forces. See the [L-BFGS guide](../../guide/solver/lbfgs.md)
for options and timings.

Run from the litepgo repository root.

```sh
cmake --build build/release --target lbfgs_springs litepgo_python
build/release/examples/solver/lbfgs_springs
PYTHONPATH=build/release/python uv run --no-sync python examples/solver/lbfgs_springs.py
```

::: details Python source
<<< ../../../examples/solver/lbfgs_springs.py
:::

::: details C++ source
<<< ../../../examples/solver/lbfgs_springs.cpp
:::
