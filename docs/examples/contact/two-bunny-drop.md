# Two elastic bunnies in free fall

Two tetrahedral Neo-Hookean bunnies start at rest. The lower bunny hits the
floor and lifts off before it meets the upper bunny, which is still falling.

## Run and view the animation

From the LitePGO root, enable IPC Toolkit and Alembic in the release build.

```sh
cmake --preset release -DLITEPGO_WITH_IPC_TOOLKIT=ON -DLITEPGO_WITH_ALEMBIC=ON
cmake --build build/release --target litepgo_python
python examples/contact/two_bunny_drop.py
```

The default output is `output/python/two_bunny_drop/`. Open `bunnies.abc`
as an animated mesh, or import the numbered `obj/bunnies_0000.obj` through
`obj/bunnies_0036.obj` as a sequence at **200 fps**. Both formats contain the
two moving surfaces in a single mesh with two disconnected components. The
floor is the plane $y=0$. Sample 0 is the initial configuration, and sample
36 is at 0.18 s. Set the viewer timeline to 200 fps to inspect individual
samples. The accompanying `trajectory.csv` records every integration step.

Use `--clearance` for the distance from the lower bunny's feet to the floor
and `--gap` for the vertical gap between the two bodies, both in metres.
Use a fresh output directory for a second run, for example:

```sh
python examples/contact/two_bunny_drop.py --dt 0.00025 --output output/python/two_bunny_drop_fine
```

## Model and coordinates

Each bunny is 0.12 m tall. The default mesh has 212 vertices and 571 tetrahedra
per body. It was made from the boundary of `assets/bunny-tet.veg` by smoothing,
decimating to 400 surface triangles and tetrahedralizing the closed surface
with Gmsh. The coarse mesh is included in the repository. Use `--input` to
supply another y-up tetrahedral VEG mesh.

The lower bunny starts 0.03 m above the floor with a 0.05 m gap to the
upper bunny. Both have density 1000 kg/m³, Young's modulus 100 kPa and
Poisson ratio 0.35. The example builds the full consistent mass $M$ on the
merged mesh. Gravity contributes $-(Mg)^T u$ with $g_y=-9.81$ m/s² at every
vertex. Each [implicit Euler step](../../guide/solver/index.md#taking-one-step)
advances both bodies together with zero fixed DOFs.

The boundary map evaluates contact at $X_s+Wu$. The plane penalty uses
20,000 N/m per surface vertex. The area-weighted physical IPC barrier uses
an activation distance of 1 mm and a pressure scale of 100 kPa. After
`merge_meshes`, the input vertex offsets identify the owner of each boundary
vertex in an IPC snapshot. A cross-body record must include vertices from
both bodies and have positive weight and mollifier.

## Acceptance on the trajectory

The example checks the first positive lower ground reaction, subsequent
positive ground clearance with upward lower center-of-mass velocity, and
then the first active cross-body IPC record. Both the collision step and
the preceding step must have the lower bunny airborne and rising while
the upper bunny is falling. The upper bunny must remain free of ground
reaction through this collision. Each reported time is the first accepted
step meeting the corresponding condition.

| Measured quantity | 0.5 ms step | 0.25 ms step |
| --- | ---: | ---: |
| First lower ground reaction | 0.07800 s | 0.07825 s |
| Lift-off | 0.10400 s | 0.10350 s |
| First cross-body IPC contact | 0.11600 s | 0.11450 s |
| Lower and upper vertical COM velocities at contact | +0.387, −1.138 m/s | +0.440, −1.123 m/s |
| Lower surface clearance at contact | 4.45 mm | 4.61 mm |
| Peak lower COM rise from lift-off until the next landing | 11.52 mm | 13.31 mm |

Halving the step preserved the event order. The measured rebound height
changed by about 1.8 mm, so the table specifies the time step with each
result. The example writes the Alembic archive after its event checks pass.

## Python source

<<< ../../../examples/contact/two_bunny_drop.py
