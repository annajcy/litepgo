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
    def read_inputs(path, paths, fps):
        assert path == tmp_path / "test.abc"
        assert fps == 1000
        samples.extend(mesh.read_obj(p).positions for p in paths)

    monkeypatch.setattr(mesh, "write_abc_from_objs", read_inputs)
    # The intermediate excursions cannot be recovered from the retained OBJ poses.
    offsets = [0., 2., 0., -3., 0.]
    with TrajectoryExport(tmp_path, "test", surface.topology, .001, 2) as writer:
        for offset in offsets:
            writer.append(X + offset)
    np.testing.assert_array_equal(samples, [X + v for v in offsets])
    assert len(list((tmp_path / "obj").glob("*.obj"))) == 3
    assert list(tmp_path.iterdir()) == [tmp_path / "obj"]
