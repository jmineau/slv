"""
The Jacobian build against a real ``stilt.Project`` made in a temp folder.

The other Jacobian tests use a stand-in for ``stilt.Project``, so a rename in PYSTILT
passes them. Here the project is the installed PYSTILT's own: its transport model is
runtraj's replay model, which runs nothing and hands back particles given to it, so the
footprints are real and no met data or HYSPLIT is needed. ``runtraj`` is not a
dependency of slv's own: it comes with the pinned pystilt.
"""

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import stilt
from runtraj.testing import REPLAY_MODEL

import slv.inversion.jacobian as jac
import slv.inversion.pipelines as pl
from slv.inversion.config import InversionConfig

from .conftest import obs_index

GRID = {
    "xmin": -112.0,
    "xmax": -111.5,
    "ymin": 40.5,
    "ymax": 41.0,
    "xres": 0.25,
    "yres": 0.25,
}
TOWER = "-111.85_40.77_5"  # a receptor's location id
FAR = "-110_40.77_5"  # outside the grid: its footprint is empty
ONE_HOUR = 1


OBS_TIMES = pd.to_datetime(["2024-06-10 19:00", "2024-06-11 19:00", "2024-06-12 19:00"])
OBS = pd.Series(
    2.0, index=obs_index(["wbb", "wbb", "ldf"], OBS_TIMES), name="concentration"
)


def release(time, longitude=-111.85):
    return stilt.PointRelease(
        time=time, longitude=longitude, latitude=40.77, altitude=5.0
    )


def particles(rel):
    """Three particles that stay where ``rel`` is released, for 6 ten-minute steps."""
    steps = np.arange(1, 7)
    table = pd.DataFrame(
        {
            "particle": np.repeat([1.0, 2.0, 3.0], len(steps)),
            "age": np.tile(-600.0 * steps, 3),  # seconds since the release
            "lon": rel.longitude,
            "lat": rel.latitude,
            "zagl": 50.0,
            "foot": 0.01,
            "mlht": 600.0,
        }
    )
    table["time"] = pd.Timestamp(rel.time) + pd.to_timedelta(table["age"], unit="s")
    return table


@pytest.fixture(scope="module")
def project_dir(tmp_path_factory):
    """
    A project of two releases at the tower (with footprints), one far from the grid
    (an empty footprint) and, added after the run, one that has not run.
    """
    folder = tmp_path_factory.mktemp("stilt_project")
    tables = folder / "particles"
    tables.mkdir()
    ran = [
        release(OBS_TIMES[0]),
        release(OBS_TIMES[1]),
        release(OBS_TIMES[2], longitude=-110.0),
    ]
    for rel in ran:
        particles(rel).to_parquet(tables / f"{rel.id}.parquet")
    project = stilt.Project.init(
        folder / "project",
        releases=ran,
        mets={"replay": {"directory": str(tables)}},
        models={"replay": {"class": REPLAY_MODEL, "n_hours": -ONE_HOUR}},
        stages={"footprint": {"class": "stilt.footprint.FootprintStage", "grid": GRID}},
        variants={"replay": {}},
    )
    project.run(compute_root=folder / "compute")
    project.add_releases(release("2024-06-13 19:00"))
    return project.directory


@pytest.fixture
def config(project_dir):
    return InversionConfig(
        cache=False,
        stilt_project=project_dir,
        tstart="2024-06-01",
        tend="2024-08-01",
        xmin=-112.0,
        xmax=-111.5,
        ymin=40.5,
        ymax=41.0,
        dx=0.25,
        dy=0.25,
        location_site_map={TOWER: "wbb", FAR: "ldf"},
    )


def test_jacobian_takes_the_arguments_slv_passes():
    parameters = inspect.signature(stilt.Project.jacobian).parameters
    # parameters[0] is self
    assert list(parameters)[1:4] == ["sel", "target", "time_bins"]
    assert parameters["workers"].kind is inspect.Parameter.KEYWORD_ONLY


def test_footprint_hours_reads_the_variants_run_length(config):
    assert jac.footprint_hours(config) == ONE_HOUR


def test_footprint_key_counts_the_receptors_with_a_footprint(config):
    # three of the four releases have run (one with an empty footprint)
    (folder, count), *_ = jac._footprint_key(config, OBS)
    assert folder.startswith("settings=replay-")
    assert count == 3


def test_project_jacobian_rows_follow_the_projects_footprints(config, capsys):
    H = jac._project_jacobian(config, Path(config.stilt_projects[0]), {"wbb", "ldf"})
    assert H is not None
    out = capsys.readouterr().out
    assert "1 receptors have no footprint yet" in out
    assert "1 receptors have an empty footprint" in out
    df = H.to_frame()
    rows = df.index.droplevel("block")
    assert list(rows) == [
        ("wbb", OBS_TIMES[0]),
        ("wbb", OBS_TIMES[1]),
        ("ldf", OBS_TIMES[2]),
    ]
    # the tower's footprints put sensitivity in one cell of June; the far one is a zero row
    assert (df.iloc[:2] > 0).sum(axis=1).tolist() == [1, 1]
    assert (df.iloc[2] == 0).all()
    assert df.columns.droplevel("block").names == ["lon", "lat", "time"]


def test_get_flux_jacobian_on_a_real_project(config):
    H = pl.get_flux_jacobian(config, OBS)
    assert H.rows.select("concentration").equals(OBS.index)
    assert H.shape == (3, 8)  # four cells in each of the two monthly bins
