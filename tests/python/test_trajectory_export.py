from pathlib import Path

import numpy as np
from litepgo import mesh


def test_alembic_keeps_between_obj_samples(monkeypatch, tmp_path):
    examples = Path(__file__).resolve().parents[2] / "examples/contact"
    monkeypatch.syspath_prepend(str(examples))
    from trajectory_export import TrajectoryExport

    X = np.eye(3)
    surface = mesh.TriangleMesh(X, np.array([[0, 1, 2]], dtype=np.int32))
    samples = []

    class RecordingWriter:
        def __init__(self, path, topology, fps):
            assert path == tmp_path / "test.abc"
            assert topology.num_vertices == 3
            assert fps == 1000

        def append(self, positions):
            samples.append(positions.copy())

        def __exit__(self, exc_type, exc_value, traceback):
            assert exc_type is None

    monkeypatch.setattr(mesh, "AlembicMeshWriter", RecordingWriter, raising=False)
    # The intermediate excursions cannot be recovered from the retained OBJ poses.
    offsets = [0., 2., 0., -3., 0.]
    with TrajectoryExport(tmp_path, "test", surface.topology, .001, 2) as writer:
        for offset in offsets:
            writer.append(X + offset)
    np.testing.assert_array_equal(samples, [X + v for v in offsets])
    poses = sorted((tmp_path / "obj").glob("*.obj"))
    np.testing.assert_array_equal([mesh.read_obj(path).positions for path in poses], [X + v for v in offsets[::2]])
    assert list(tmp_path.iterdir()) == [tmp_path / "obj"]
