import csv
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from litepgo import contact, mesh


@pytest.mark.skipif(not mesh.has_alembic or not hasattr(contact, "IPCTKContactEnergy"),
                    reason="requires IPC Toolkit and Alembic")
def test_hanging_bunny_shell(tmp_path):
    root = Path(__file__).resolve().parents[2]
    script = root / "examples/contact/hanging_bunny_shell.py"
    subprocess.run([sys.executable, script, "--frames", "12", "--output", tmp_path],
                   timeout=300, check=True)
    with (tmp_path / "trajectory.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    assert len(samples) == 13
    assert float(samples[-1]["time_s"]) == pytest.approx(0.12)
    assert all(float(s["max_pin_displacement_m"]) == 0 for s in samples)
    assert float(samples[-1]["com_drop_m"]) > 0.03
    assert int(samples[0]["active_self_contacts"]) == 0
    assert any(int(s["active_self_contacts"]) > 0 for s in samples[1:])

    frames = sorted((tmp_path / "obj").glob("*.obj"))
    assert len(frames) == len(samples)
    original = mesh.read_obj(root / "assets/bunny.obj")
    initial, final = mesh.read_obj(frames[0]), mesh.read_obj(frames[-1])
    np.testing.assert_array_equal(final.cells, original.cells)
    np.testing.assert_array_equal(initial.positions[[3247, 4046]], final.positions[[3247, 4046]])
    assert final.positions[:, 1].min() < initial.positions[:, 1].min()
    assert (tmp_path / "bunny.abc").read_bytes()[:5] == b"Ogawa"
