"""Stream every solved surface to Alembic and keep display-rate OBJ frames."""

from litepgo import mesh


class TrajectoryExport:
    def __init__(self, output, stem, topology, dt, obj_stride):
        self.output = output
        self.stem = stem
        self.topology = topology
        self.dt = dt
        self.obj_stride = obj_stride
        self.step = 0

    def __enter__(self):
        self.obj = self.output / "obj"
        self.obj.mkdir()
        self.writer = mesh.AlembicMeshWriter(self.output / f"{self.stem}.abc", self.topology, fps=1 / self.dt)
        return self

    def append(self, positions):
        self.writer.append(positions)
        if self.step % self.obj_stride == 0:
            path = self.obj / f"{self.stem}_{self.step // self.obj_stride:04d}.obj"
            mesh.write_obj(path, mesh.TriangleMesh(positions, self.topology))
        self.step += 1

    def __exit__(self, exc_type, exc_value, traceback):
        self.writer.__exit__(exc_type, exc_value, traceback)
