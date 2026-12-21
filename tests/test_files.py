import subprocess
import sys

import pytest

from slv._files import replacing


def test_a_failed_write_leaves_the_old_file(tmp_path):
    target = tmp_path / "obs.parquet"
    target.write_text("old")
    with pytest.raises(RuntimeError), replacing(target) as tmp:
        tmp.write_text("half")
        raise RuntimeError("killed mid-write")
    assert target.read_text() == "old"
    assert list(tmp_path.iterdir()) == [target]


def test_a_symlink_stays_a_link_to_the_new_file(tmp_path):
    target = tmp_path / "events.csv"
    target.write_text("old")
    link = tmp_path / "link.csv"
    link.symlink_to(target)
    with replacing(link) as tmp:
        tmp.write_text("new")
    assert link.is_symlink() and target.read_text() == "new"


def test_the_readers_import_without_fcntl():
    # Windows has no fcntl; only locked() needs it, so importing must not
    code = (
        "import sys; sys.modules['fcntl'] = None; "
        "import slv.measurements, slv.inversion"
    )
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert run.returncode == 0, run.stderr
