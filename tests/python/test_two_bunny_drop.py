import csv
import subprocess
import sys
from pathlib import Path

import pytest

from litepgo import contact, mesh


@pytest.mark.skipif(not mesh.has_alembic or not hasattr(contact, "IPCTKContactEnergy"),
                    reason="the bunny animation requires Alembic and IPC Toolkit")
def test_two_bunny_drop(tmp_path):
    script = Path(__file__).resolve().parents[2] / "examples/contact/two_bunny_drop.py"
    # Continue past midair impact. The example checks event order before exporting.
    subprocess.run([sys.executable, script, "--duration", ".125", "--output", tmp_path],
                   check=True, timeout=240)
    frames = sorted((tmp_path / "obj").glob("*.obj"))
    assert len(frames) == 26
    assert (tmp_path / "bunnies.abc").read_bytes().startswith(b"Ogawa")
    with (tmp_path / "trajectory.csv").open() as stream:
        samples = list(csv.DictReader(stream))
    assert len(samples) == 251
    collision = next(s for s in samples if int(s["cross_pairs"]) > 0)
    assert float(collision["lower_clearance"]) > 0
    assert float(collision["lower_vy"]) > 0 > float(collision["upper_vy"])
