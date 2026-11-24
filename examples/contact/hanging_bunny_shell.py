"""Hang a thin Koiter–StVK bunny shell by its ear tips and let it drape under gravity."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix, eye

from litepgo import contact, dof, energy, fem, linalg, mesh, solver, tbb_thread_limit

from trajectory_export import TrajectoryExport

ROOT = Path(__file__).resolve().parents[2]
HEIGHT = 0.30                # m
THICKNESS = 0.0004           # m
AREAL_DENSITY = 0.15         # kg/m²
YOUNG, POISSON = 300_000., 0.30
DHAT = 0.0015                # m
BARRIER_PRESSURE = 10_000.   # Pa
FPS = 100
STEPS_PER_FRAME = 4
DT = 1.0 / (FPS * STEPS_PER_FRAME)


def ear_tip_patches(shell):
    # Highest vertex on each ear of assets/bunny.obj, in its original vertex order.
    tips = (3247, 4046)
    patches = []
    for tip in tips:
        incident = shell.cells[(shell.cells == tip).any(axis=1)]
        patches.append(np.unique(incident))  # tip and its one-ring neighbors
    return np.concatenate(patches)


def elastic_energy(shell):
    stencils = mesh.make_triangle_mid_edge_stencils(shell.topology)
    mapping = dof.StencilDofMap(len(shell.positions), stencils.vertices, 3)
    X = shell.positions.ravel()
    rest = [fem.TriangleMidEdgeRestData(mapping.gather(i, X), opposite)
            for i, opposite in enumerate(stencils.opposite)]
    # Isotropic plane stress. Koiter scales stretching by h and bending by h³/12.
    lame = np.array([YOUNG * POISSON / (1 - POISSON**2), YOUNG / (2 * (1 + POISSON))])
    return fem.ShellFemEnergy(fem.PointwiseShellAdapter[fem.KoiterStVK](), mapping, rest,
                              [THICKNESS] * len(rest), [lame] * len(rest), Fp=[np.eye(3)] * len(rest))


def simulate(output, frames):
    original = mesh.read_obj(ROOT / "assets/bunny.obj")
    X = original.positions * (HEIGHT / np.ptp(original.positions[:, 1]))
    shell = mesh.TriangleMesh(X, original.topology)
    pins = ear_tip_patches(shell)
    fixed_dofs = (3 * pins[:, None] + np.arange(3)).ravel()
    fixed = dof.DofReduction(X.size, np.sort(fixed_dofs).tolist())

    mass = fem.assemble_shell_mass_matrix(shell, thickness=THICKNESS,
                                          density=lambda face, point: AREAL_DENSITY / THICKNESS)
    weights = np.asarray(mass[1::3, 1::3].sum(axis=1)).ravel()
    g = np.tile([0., -9.81, 0.], len(X))
    gravity = energy.QuadraticEnergy(csc_matrix(mass.shape), -(mass @ g))

    options = contact.IPCTKContactOptions(dhat=DHAT, use_area_weighting=True, use_physical_barrier=True)
    ipc = contact.IPCTKContactEnergy(shell, options)
    # The shell solver uses displacements. IPC takes absolute positions X + u.
    self_contact = energy.AffineMappedEnergy(ipc, eye(X.size, format="csc"), X.ravel())
    potential = energy.WeightedSumEnergy([(elastic_energy(shell), 1.), (gravity, 1.),
                                          (self_contact, BARRIER_PRESSURE)])
    stepper = solver.ImplicitEuler(mass)
    zeros = np.zeros(X.size)
    state = solver.DynamicState(zeros, zeros)
    newton = solver.NewtonOptions(max_iterations=160)
    linear = linalg.AutoSparseSolver()
    convergence = solver.AbsoluteConvergence(1e-5)  # N

    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Choose an empty output directory: {output}")
    with TrajectoryExport(output, "bunny", shell.topology, DT, STEPS_PER_FRAME) as animation, \
            (output / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_s", "com_drop_m", "max_pin_displacement_m", "active_self_contacts"])
        for step in range(frames * STEPS_PER_FRAME + 1):
            if step:
                result = stepper.step(potential, fixed, state, DT, options=newton,
                                      solver=linear, convergence=convergence)
                if result.next is None:
                    raise RuntimeError(f"Step {step}: {result.newton.status}, residual {result.newton.gradient_norm:g}")
                state = result.next
            u = state.u.reshape(-1, 3)
            x = X + u
            animation.append(x)
            if step % STEPS_PER_FRAME:
                continue
            snapshot = ipc.contact_snapshot(x.ravel())
            active = (snapshot.distances < DHAT) & (snapshot.weights * snapshot.mollifiers > 0)
            drop = -np.average(u[:, 1], weights=weights)
            pin_motion = np.linalg.norm(u[pins], axis=1).max()
            writer.writerow([step * DT, drop, pin_motion, np.count_nonzero(active)])
            stream.flush()
    print(f"Wrote {step + 1} Alembic samples and {frames + 1} OBJ frames. "
          f"Pinned {len(pins)} vertices. Final COM drop {drop:.5f} m.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=30, help="Number of animation frames after release")
    parser.add_argument("--output", type=Path, default=ROOT / "output/python/hanging_bunny_shell")
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    if not mesh.has_alembic or not hasattr(contact, "IPCTKContactEnergy"):
        parser.error("Build LitePGO with Alembic and IPC Toolkit enabled")
    with tbb_thread_limit(6):
        simulate(args.output, args.frames)


if __name__ == "__main__":
    main()
