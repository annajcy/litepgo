import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from litepgo import contact, mesh


@pytest.mark.skipif(not mesh.has_alembic or not hasattr(contact, "IPCTKContactEnergy"),
                    reason="the bunny animation requires Alembic and IPC Toolkit")
def test_two_bunny_drop(tmp_path):
    root = Path(__file__).resolve().parents[2]
    script = root / "examples/contact/two_bunny_drop.py"
    # Continue past midair impact. The example checks event order before exporting.
    subprocess.run([sys.executable, script, "--dt", ".0005", "--duration", ".125", "--output", tmp_path],
                   check=True, timeout=240)
    frames = sorted((tmp_path / "obj").glob("*.obj"))
    assert len(frames) == 26
    skin = mesh.read_obj(root / "assets/bunny.obj")
    n = skin.topology.num_vertices
    expected_faces = np.vstack([skin.cells, skin.cells + n])
    initial = mesh.read_obj(frames[0])
    np.testing.assert_array_equal(initial.cells, expected_faces)
    points = (skin.positions - skin.positions.min(axis=0)) * (0.12 / np.ptp(skin.positions[:, 1]))
    np.testing.assert_allclose(initial.positions[:n], points + [0, 0.03, 0], atol=1e-10)
    np.testing.assert_allclose(initial.positions[n:], points + [0, 0.20, 0], atol=1e-10)
    final = mesh.read_obj(frames[-1])
    np.testing.assert_array_equal(final.cells, expected_faces)
    assert final.positions[n:, 1].mean() < initial.positions[n:, 1].mean()
    assert (tmp_path / "bunnies.abc").read_bytes().startswith(b"Ogawa")
    with (tmp_path / "trajectory.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    assert len(samples) == 251
    collision = next(s for s in samples if int(s["cross_pairs"]) > 0)
    assert float(collision["lower_clearance"]) > 0
    assert float(collision["lower_vy"]) > 0 > float(collision["upper_vy"])
