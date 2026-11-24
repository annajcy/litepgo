"""Keep display-rate OBJs and pack every solved surface into a uniformly sampled Alembic archive."""
from pathlib import Path
from tempfile import TemporaryDirectory

from litepgo import mesh


class TrajectoryExport:
    def __init__(self, output, stem, topology, dt, obj_stride):
        self.output = output
        self.stem = stem
        self.topology = topology
        self.dt = dt
        self.obj_stride = obj_stride
        self.samples = []

    def __enter__(self):
        self.obj = self.output / "obj"
        self.obj.mkdir()
        self.temporary = TemporaryDirectory(dir=self.output)
        return self

    def append(self, positions):
        step = len(self.samples)
        if step % self.obj_stride == 0:
            path = self.obj / f"{self.stem}_{step // self.obj_stride:04d}.obj"
        else:
            path = Path(self.temporary.name) / f"step_{step}.obj"
        mesh.write_obj(path, mesh.TriangleMesh(positions, self.topology))
        self.samples.append(path)

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if exc_type is None:
                mesh.write_abc_from_objs(self.output / f"{self.stem}.abc", self.samples, fps=1 / self.dt)
        finally:
            self.temporary.cleanup()
