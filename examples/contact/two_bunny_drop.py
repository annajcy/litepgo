"""Two free Neo-Hookean bunnies: ground impact, lift-off, then midair IPC contact."""
import argparse
import csv
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import numpy as np
from scipy.sparse import csc_matrix

from litepgo import contact, dof, energy, fem, linalg, mesh, solver, tbb_thread_limit

ROOT = Path(__file__).resolve().parents[2]
HEIGHT = 0.12              # metres, y up
DENSITY = 1000.0           # kg/m^3
YOUNG, POISSON = 100_000.0, 0.35
GROUND_STIFFNESS = 1_000.0  # N/m per surface vertex
BARRIER_PRESSURE = 100_000.0  # Pa (area-weighted physical IPC barrier)
DHAT = 0.001               # m
FPS = 200                  # simulation-time samples per second


def place_bunnies(volume_path, surface_path, clearance, gap):
    cage = mesh.read_veg(volume_path)
    skin = mesh.read_obj(surface_path)
    if not isinstance(cage, mesh.TetMesh) or cage.topology.num_cells == 0:
        raise ValueError("Expected a nonempty tetrahedral cage")
    # The cage and original OBJ share one rest frame. Measure placement on the visible skin.
    origin = skin.positions.min(axis=0)
    scale = HEIGHT / np.ptp(skin.positions[:, 1])

    def place_pair(template, mesh_type):
        points = scale * (template.positions - origin)
        lower = mesh_type(points + [0., clearance, 0.], template.topology)
        upper = mesh_type(points + [0., clearance + HEIGHT + gap, 0.], template.topology)
        return mesh.merge_meshes([lower, upper])

    return place_pair(cage, mesh.TetMesh), place_pair(skin, mesh.TriangleMesh)


def elastic_energy(dofs, geometry):
    basis = fem.TetP1Basis
    count = len(geometry)
    lam = YOUNG * POISSON / ((1 + POISSON) * (1 - 2 * POISSON))
    mu = YOUNG / (2 * (1 + POISSON))
    lame = energy.ConstantResponse(3, np.array([lam, mu]))
    plastic = energy.ConstantResponse(3, np.eye(3).ravel(order="F"))
    return fem.VolumetricFemEnergy[basis, fem.TetCentroidQuadrature](
        fem.PointwiseVolumetricAdapter[fem.NeoHookean](), dofs, geometry,
        [plastic] * count, [lame] * count,
    )


@dataclass
class Sample:
    time: float
    lower_com_y: float
    lower_vy: float
    upper_vy: float
    lower_ground_force: float
    upper_ground_force: float
    lower_clearance: float
    cross_pairs: int


class Scene:
    def __init__(self, merged, skins):
        volume = merged.mesh
        self.mass = fem.assemble_volume_mass_matrix(volume, basis=fem.TetP1Basis,
                                                   density=lambda cell, X: DENSITY)
        self.rest_y = volume.positions[:, 1]
        self.vertex_split = merged.vertex_offsets[1]
        # Translating every vertex at unit speed in y gives the nodal mass weights.
        self.weights = np.asarray(self.mass[1::3, 1::3].sum(axis=1)).ravel()
        acceleration = np.tile([0., -9.81, 0.], len(self.weights))
        gravity = energy.QuadraticEnergy(csc_matrix(self.mass.shape), -(self.mass @ acceleration))

        basis = fem.TetP1Basis
        X = volume.positions
        dofs = dof.VertexDofMap(volume.topology, 3)
        geometry = [fem.InterpolatedResponse[basis](X[cell]) for cell in volume.cells]
        self.rest = skins.mesh.positions
        self.topology = skins.mesh.topology
        self.body = np.repeat([0, 1], np.diff(skins.vertex_offsets))

        embedding = fem.ElementLocator[basis](geometry).locate(self.rest)
        if not np.array_equal(embedding.element_ids >= merged.cell_offsets[1], self.body):
            raise ValueError("Each surface vertex must embed in its own body's cage")
        self.W = fem.build_point_displacement_map[basis](embedding, dofs, geometry)
        np.testing.assert_allclose(self.W @ X.ravel(), self.rest.ravel(), atol=1e-10, rtol=0)
        options = contact.IPCTKContactOptions(dhat=DHAT, use_area_weighting=True, use_physical_barrier=True)
        self.ipc = contact.IPCTKContactEnergy(skins.mesh, options)
        self.ground = contact.PlanePenaltyEnergy(len(self.rest), axis=1, height=0., stiffness=GROUND_STIFFNESS)
        # Ground and IPC take absolute boundary positions, x_surface = X_surface + W u.
        self.potential = energy.WeightedSumEnergy([
            (elastic_energy(dofs, geometry), 1.), (gravity, 1.),
            (energy.AffineMappedEnergy(self.ground, self.W, self.rest.ravel()), 1.),
            (energy.AffineMappedEnergy(self.ipc, self.W, self.rest.ravel()), BARRIER_PRESSURE),
        ])

    def observe(self, state, time):
        displacement = state.u.reshape(-1, 3)
        x = self.rest + (self.W @ displacement.ravel()).reshape(-1, 3)
        ground_fy = -self.ground.evaluate(x.ravel()).gradient()[1::3]
        snap = self.ipc.contact_snapshot(x.ravel())
        # A merged IPC record can include up to four vertices, with -1 padding.
        ids = snap.vertex_ids
        bodies = np.where(ids >= 0, self.body[ids], -1)
        cross = (bodies == 0).any(axis=1) & (bodies == 1).any(axis=1)
        active = (snap.weights * snap.mollifiers > 0) & (snap.distances < DHAT)
        vy = state.v[1::3]
        split = self.vertex_split
        lower = self.body == 0
        sample = Sample(
            time=time,
            lower_com_y=np.average(self.rest_y[:split] + displacement[:split, 1], weights=self.weights[:split]),
            lower_vy=np.average(vy[:split], weights=self.weights[:split]),
            upper_vy=np.average(vy[split:], weights=self.weights[split:]),
            lower_ground_force=ground_fy[lower].sum(),
            upper_ground_force=ground_fy[~lower].sum(),
            lower_clearance=x[lower, 1].min(),
            cross_pairs=int(np.count_nonzero(cross & active)),
        )
        return x, sample


def check_events(samples):
    touch = next((i for i, s in enumerate(samples) if s.lower_ground_force > 0), None)
    if touch is None:
        raise RuntimeError("Lower bunny never touched the floor")
    lift = next((i for i, s in enumerate(samples) if i > touch
                 and s.lower_clearance > 0 and s.lower_vy > 0 and s.upper_vy < 0), None)
    impact = next((i for i, s in enumerate(samples) if s.cross_pairs > 0), None)
    if lift is None or impact is None or not touch < lift < impact:
        raise RuntimeError(f"Expected ground impact, lift-off, then body contact. Step indices: {touch}, {lift}, {impact}")
    if any(s.upper_ground_force > 0 for s in samples[:impact + 1]):
        raise RuntimeError("Upper bunny reached the ground before the midair impact")
    for s in samples[impact-1:impact+1]:
        if not (s.lower_clearance > 0 and s.lower_vy > 0 and s.upper_vy < 0):
            raise RuntimeError("First cross-body contact did not catch the lower bunny rising and the upper falling")
    for name, i in zip(("Ground impact", "Lift-off", "Midair contact"), (touch, lift, impact)):
        s = samples[i]
        print(f"{name}: t={s.time:.5f}, vy=({s.lower_vy:.4f}, {s.upper_vy:.4f}), cross_pairs={s.cross_pairs}")


def run(args):
    stride = round(1 / (FPS * args.dt))
    steps = round(args.duration / args.dt)
    whole_frame = stride >= 1 and np.isclose(stride * args.dt * FPS, 1., rtol=1e-12, atol=0.)
    whole_run = steps > 0 and np.isclose(steps * args.dt, args.duration, rtol=1e-12, atol=0.)
    if not whole_frame or not whole_run or steps % stride:
        raise ValueError("Choose dt and duration with whole integration steps per OBJ and whole frame intervals")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Choose an empty output directory: {output}")
    scene = Scene(*place_bunnies(args.input, args.surface, args.clearance, args.gap))
    stepper = solver.ImplicitEuler(scene.mass)
    zeros = np.zeros(scene.mass.shape[0])
    state = solver.DynamicState(zeros, zeros)
    fixed = dof.DofReduction(zeros.size, [])
    options = solver.NewtonOptions(max_iterations=80)
    linear = linalg.AutoSparseSolver()
    convergence = solver.AbsoluteConvergence(1e-3)  # N, maximum free-DOF force residual

    frames = output / "obj"
    frames.mkdir()
    paths, samples = [], []
    with (output / "trajectory.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([field.name for field in fields(Sample)])
        for i in range(steps + 1):
            if i:
                result = stepper.step(scene.potential, fixed, state, args.dt, options=options,
                                      solver=linear, convergence=convergence)
                if result.next is None:
                    raise RuntimeError(f"Step {i}: {result.newton.status}, residual {result.newton.gradient_norm:g}")
                state = result.next
            x, sample = scene.observe(state, i * args.dt)
            samples.append(sample)
            writer.writerow(astuple(sample))
            if i % stride == 0:
                path = frames / f"bunnies_{len(paths):04d}.obj"
                mesh.write_obj(path, mesh.TriangleMesh(x, scene.topology))
                paths.append(path)
                stream.flush()
    check_events(samples)
    mesh.write_abc_from_objs(output / "bunnies.abc", paths, fps=FPS)
    print(f"Wrote {len(paths)} OBJ frames and {output / 'bunnies.abc'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "assets/bunny-embedding-tet.veg")
    parser.add_argument("--surface", type=Path, default=ROOT / "assets/bunny.obj")
    parser.add_argument("--output", type=Path, default=ROOT / "output/python/two_bunny_drop_embedded")
    parser.add_argument("--clearance", type=float, default=.03, help="Initial lower bunny to floor distance (m)")
    parser.add_argument("--gap", type=float, default=.05, help="Initial vertical gap between bunnies (m)")
    parser.add_argument("--dt", type=float, default=.001)
    parser.add_argument("--duration", type=float, default=2.0)
    args = parser.parse_args()
    if not all(np.isfinite(v) and v > 0 for v in (args.dt, args.duration, args.clearance, args.gap)):
        parser.error("dt, duration, clearance and gap must be finite and positive")
    if not mesh.has_alembic or not hasattr(contact, "IPCTKContactEnergy"):
        parser.error("Build LitePGO with Alembic and IPC Toolkit enabled")
    with tbb_thread_limit(4):
        run(args)


if __name__ == "__main__":
    main()
