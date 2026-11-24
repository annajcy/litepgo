# Hanging bunny shell

The 4,214 vertices and 8,424 triangles of `assets/bunny.obj` form a hollow,
unpressurized shell, scaled to 30 cm tall. Two patches hold its ears while the body
falls from rest, stretches and folds under gravity. The same triangles carry
elasticity, mass and IPC self-contact.

## Run the example

From a LitePGO checkout with the Python bindings, IPC Toolkit and Alembic enabled, run

```sh
python examples/contact/hanging_bunny_shell.py
```

Open `output/python/hanging_bunny_shell/bunny.abc` to view the motion.
The archive stores 121 poses at 400 samples/s, one per integration step
including the initial pose. The adjacent `obj/` directory contains 31 poses
at 100 fps. Frame zero is the
rest pose. The default run spans 0.30 s with a 2.5 ms implicit Euler step.
Use `--frames` to change the number of frames after release and `--output`
to select an empty directory for another run.

## Cloth and supports

| Effective material parameter | Value |
| --- | ---: |
| Thickness | 0.4 mm |
| Areal density | 150 g/m² |
| Young's modulus | 0.30 MPa |
| Poisson's ratio | 0.30 |

These are illustrative parameters for a lightweight isotropic fabric. The
[Koiter–StVK shell](../../guide/fem/shell.md) uses plane-stress Lamé parameters
and the curved bunny as its stress-free reference shape. The consistent shell
mass assembly takes a volume density of 375 kg/m³, so integrating through the
thickness gives the specified areal density. Gravity applies the nodal load
$Mg$ with $g_y=-9.81$ m/s².

Vertex indices 3247 and 4046 are the local maxima of the two ears in the
original OBJ (zero-based). Each tip and its six edge neighbors have all three
displacement components fixed at zero through `DofReduction`. The remaining
vertices move freely. A frictionless, area-weighted IPC barrier acts on the
absolute positions $X+u$, with activation distance 1.5 mm and pressure scale
10 kPa.

The CSV records the mass-weighted center-of-mass drop (positive downward),
largest pinned-vertex displacement and number of active IPC records at each
animation frame. A record counts when its distance is inside the activation
distance and its mollified weight is positive. In the default run the first
active record at an OBJ frame appears at 0.10 s. By 0.30 s the center of
mass has dropped 6.88 cm, all 14 pinned vertices are stationary and 149
contact records are active.

## Python source

<<< ../../../examples/contact/hanging_bunny_shell.py

::: details Shared trajectory exporter

Every solved surface is streamed directly into the Alembic archive. Only display-rate OBJ frames are written.
Only the display-rate OBJ sequence is kept on disk after export.

<<< ../../../examples/contact/trajectory_export.py

:::
