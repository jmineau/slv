"""Tests for slv.measurements.mobile.transects: the network builder and the per-line loader."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from pyproj import Transformer

from slv.measurements.mobile import obs as mobile_obs
from slv.measurements.mobile.network import UTM12
from slv.measurements.mobile.transects import (
    assign_lines,
    build_network_transects,
    build_trax_transects,
    load_network_transects,
    load_transects,
)

from .conftest import route_fixes, route_network

gpd = pytest.importorskip("geopandas")
pytest.importorskip("scipy")

X0, Y0 = 420000.0, 4508000.0
TO_LONLAT = Transformer.from_crs(UTM12, "EPSG:4326", always_xy=True)


def _network():
    """
    Red: 100 points north-south along x = X0 (y from Y0 southward). Green shares the
    first 20 (northern) points, then branches east. ``s`` increases southward on Red and
    along the branch on Green, like the real UTA lines.
    """
    spacing = 50.0
    red_y = Y0 - spacing * np.arange(100)
    red = pd.DataFrame({"x": X0, "y": red_y, "lines": "R"})
    red.loc[:19, "lines"] = "GR"
    green_x = X0 + spacing * np.arange(1, 61)
    green = pd.DataFrame({"x": green_x, "y": red_y[19], "lines": "G"})
    pts = pd.concat([red, green], ignore_index=True)
    s_R = np.r_[spacing * np.arange(100), np.full(60, np.nan)]
    s_G = np.r_[
        spacing * np.arange(20), np.full(80, np.nan), spacing * (20 + np.arange(1, 61))
    ]
    g = gpd.GeoDataFrame(
        {
            "point": np.arange(len(pts)),
            "lines": pts["lines"].to_numpy(),
            "segment": np.arange(len(pts)) // 40,
            "s_R": s_R,
            "s_G": s_G,
        },
        geometry=gpd.points_from_xy(pts["x"], pts["y"]),
        crs=UTM12,
    )
    return g


def _obs(points, t0="2024-06-01 12:00:00", speed=10.0, gap_min=30):
    """
    A Red out-and-back (north end -> south end, dwell, back) then, after a gap, a Green
    run out along the branch. 1-s samples; CH4 2.0 ppm with a +0.5 ppm source at Red
    point 60 and +0.3 at Green point 130.
    """
    r = points[points.s_R.notna()].sort_values("s_R")
    g = points[points.s_G.notna()].sort_values("s_G")

    def along(df, n_per_pt):
        xs = np.repeat(df.geometry.x.to_numpy(), n_per_pt)
        ys = np.repeat(df.geometry.y.to_numpy(), n_per_pt)
        pid = np.repeat(df["point"].to_numpy(), n_per_pt)
        return xs, ys, pid

    n = int(50 / speed)
    x1, y1, p1 = along(r, n)
    dwell = 90
    xd, yd, pd_ = np.full(dwell, x1[-1]), np.full(dwell, y1[-1]), np.full(dwell, p1[-1])
    x2, y2, p2 = x1[::-1], y1[::-1], p1[::-1]
    x3, y3, p3 = along(g, n)
    x = np.r_[x1, xd, x2, x3]
    y = np.r_[y1, yd, y2, y3]
    pid = np.r_[p1, pd_, p2, p3]
    t = np.arange(len(x), dtype=float)
    t[len(x1) + dwell + len(x2) :] += gap_min * 60
    ch4 = np.full(len(x), 2.0)
    ch4[pid == 60] += 0.5
    ch4[pid == 130] += 0.3
    lon, lat = TO_LONLAT.transform(x, y)
    return pd.DataFrame(
        {
            "Time_UTC": pd.Timestamp(t0) + pd.to_timedelta(t, unit="s"),
            "Longitude_deg": lon,
            "Latitude_deg": lat,
            "CH4_ppm": ch4,
            "cal_source": "pipeline",
            "low_pressure": False,
        }
    )


def test_assign_lines_votes_among_the_points_own_letters():
    # Green-only, then the shared trunk, then Red/Blue shared, then Red-only: the trunk
    # samples go to the nearer exclusive line and the BR samples can only be B or R
    pl = np.array(["G", "G", "BGR", "BGR", "BR", "BR", "R", "R", "", "BR"], dtype=str)
    t = np.arange(10) * 60.0
    hit = np.ones(10, bool)
    hit[8] = False
    out = assign_lines(pl, t, hit, window_s=150)
    assert list(out) == ["G", "G", "G", "G", "R", "R", "R", "R", "", "R"]
    # a BR sample with no exclusive point within the window is unresolved
    pl2 = np.array(["BR", "BR", "BR"], dtype=str)
    assert list(
        assign_lines(pl2, np.arange(3) * 60.0, np.ones(3, bool), window_s=150)
    ) == ["", "", ""]


def test_build_network_transects_two_lines(tmp_path):
    pts = _network()
    obs = _obs(pts)
    ds = build_network_transects(obs, pts, lag=None, max_dwell_s=30)
    assert ds.sizes["point"] == 160
    assert list(ds.line.values) == ["G", "R", "R"] or list(ds.line.values) == [
        "R",
        "R",
        "G",
    ]
    red = ds.sel(transect=ds.line == "R")
    green = ds.sel(transect=ds.line == "G")
    assert list(red.direction.values) == [1, -1]
    assert list(red.heading.values) == ["S", "N"]
    assert green.sizes["transect"] == 1 and green.heading.values[0] == "E"
    # the sources land on their points in every transit that passes them
    assert np.allclose(red.obs.values[:, 60], 2.5)
    assert np.allclose(red.obs.values[:, 10], 2.0)
    assert green.obs.values[0, 130] == pytest.approx(2.3)
    # the shared trunk is filled for both lines; the Red branch is empty on the Green run
    assert np.isfinite(green.obs.values[0, :20]).all()
    assert np.isnan(green.obs.values[0, 20:100]).all()
    # the dwell at the south end is trimmed
    assert red.n.values[:, 99].max() <= 32
    assert (ds.frac_uncalibrated.values == 0).all()
    assert ds.attrs["n_off_network"] == 0
    # full end-to-end runs cover (close to) all of their line's known extent
    assert np.allclose(red.coverage.values, 1.0)
    assert green.coverage.values[0] == pytest.approx(1.0)


def test_coverage_flags_a_short_turn():
    """
    A short out-and-back over the first third of Red should read well under full
    coverage, distinguishing it from an end-to-end run on the same line.
    """
    pts = _network()
    r = pts[pts.s_R.notna()].sort_values("s_R")
    short = r[r.s_R <= r.s_R.max() / 3]
    x = np.r_[short.geometry.x.to_numpy(), short.geometry.x.to_numpy()[::-1]]
    y = np.r_[short.geometry.y.to_numpy(), short.geometry.y.to_numpy()[::-1]]
    t = np.arange(len(x), dtype=float)
    lon, lat = TO_LONLAT.transform(x, y)
    obs = pd.DataFrame(
        {
            "Time_UTC": pd.Timestamp("2024-06-01 12:00:00")
            + pd.to_timedelta(t, unit="s"),
            "Longitude_deg": lon,
            "Latitude_deg": lat,
            "CH4_ppm": 2.0,
            "cal_source": "pipeline",
            "low_pressure": False,
        }
    )
    ds = build_network_transects(obs, pts, lag=None)
    red = ds.sel(transect=ds.line == "R")
    assert len(red.transect) == 2  # out and back
    assert (red.coverage.values < 0.4).all()


def test_lag_moves_the_source_back_along_the_track():
    pts = _network()
    obs = _obs(pts)
    # a 10-s lag at 10 m/s is 100 m = 2 points: uncorrected, the source reads 2 points
    # further along in each direction; with the lag applied both directions agree
    ds0 = build_network_transects(obs, pts, lag=None)
    red0 = ds0.sel(transect=ds0.line == "R")
    ds1 = build_network_transects(obs, pts, lag=10.0)
    red1 = ds1.sel(transect=ds1.line == "R")
    peaks0 = np.nanargmax(red0.obs.values[:, :100], axis=1)
    peaks1 = np.nanargmax(red1.obs.values[:, :100], axis=1)
    assert list(peaks0) == [60, 60]  # the synthetic source is placed by point, no lag
    # shifting the samples back moves the apparent source against the direction of travel
    assert list(peaks1) == [58, 62]
    assert (ds1.lag_s.values == 10).all() and (
        ds1.lag_source.values == "constant"
    ).all()


def test_transects_do_not_depend_on_the_order_of_rows_in_one_second():
    # readings that share a GPS second at different positions (#88): every 40th Red
    # sample gets a second reading in its own second, 600 m south on the track
    pts = _network()
    obs = _obs(pts)
    red = obs.index[: 2 * 100 * 5 + 90]
    tied = obs.loc[red[20:-20:40]].copy()
    to_utm = Transformer.from_crs("EPSG:4326", UTM12, always_xy=True)
    x, y = to_utm.transform(tied.Longitude_deg.values, tied.Latitude_deg.values)
    lon, lat = TO_LONLAT.transform(x, np.maximum(y - 600.0, Y0 - 50.0 * 99))
    tied = tied.assign(Longitude_deg=lon, Latitude_deg=lat, CH4_ppm=2.2)
    both = pd.concat([obs, tied], ignore_index=True)
    first = both.sort_values("Time_UTC", kind="stable")  # each reading before its tie
    last = both.iloc[::-1].sort_values("Time_UTC", kind="stable")  # each tie first
    a = build_network_transects(first, pts, lag=None)
    b = build_network_transects(last, pts, lag=None)
    xr.testing.assert_identical(a, b)
    c = build_network_transects(both.sample(frac=1.0, random_state=0), pts, lag=None)
    xr.testing.assert_identical(a, c)


def test_roundtrip_netcdf(tmp_path):
    pts = _network()
    ds = build_network_transects(_obs(pts), pts)
    d = tmp_path / "network"
    d.mkdir()
    ds.attrs["year"] = 2024
    ds.to_netcdf(d / "trx01_CH4_2024.nc")
    ds2 = ds.copy()
    ds2.attrs["year"] = 2025
    ds2.to_netcdf(d / "trx01_CH4_2025.nc")
    back = load_network_transects(transects_dir=tmp_path)
    assert back.sizes["transect"] == 2 * ds.sizes["transect"]
    assert list(back.transect.values) == list(range(back.sizes["transect"]))
    only = load_network_transects(years=[2025], transects_dir=tmp_path)
    assert only.sizes["transect"] == ds.sizes["transect"]
    assert str(only.t_start.dtype).startswith("datetime64")


def test_a_transit_through_new_year_is_whole_in_the_year_it_starts(
    tmp_path, monkeypatch
):
    """Out at 23:52 on 31 December and back at 00:21 on 1 January: two whole transits."""
    fx = route_fixes(t0="2024-12-31 23:52:00", gap_min=20)
    fx["CH4_ppm"] = 2.0
    fx["geometry"] = None

    def load(time_range, **_):
        t0, t1 = time_range
        return fx[(fx.Time_UTC >= t0) & (fx.Time_UTC < t1)]

    monkeypatch.setattr(mobile_obs, "load_trax_obs", load)
    files = build_trax_transects(
        [2024, 2025], transects_dir=tmp_path, points=route_network()
    )
    got = [load_network_transects([y], transects_dir=tmp_path) for y in (2024, 2025)]
    assert [f.name for f in files] == ["trx01_CH4_2024.nc", "trx01_CH4_2025.nc"]
    assert [ds.t_start.dt.strftime("%m-%d %H:%M:%S").item() for ds in got] == [
        "12-31 23:52:00",
        "01-01 00:21:55",
    ]
    assert all(ds.coverage.item() == 1.0 for ds in got)


# --------------------------------------------------------------------------- per-line files


def write_month(d, line, month, n_transects, fill):
    ds = xr.Dataset(
        {
            "obs": (("transect", "point"), np.full((n_transects, 3), fill)),
            "n": (("transect", "point"), np.ones((n_transects, 3), dtype=int)),
        },
        coords={
            "lat": ("point", [40.70, 40.71, 40.72]),
            "lon": ("point", [-111.9] * 3),
        },
    )
    ds.to_netcdf(d / f"trx01_CH4_{line}_{month}.nc")


@pytest.fixture
def transects_dir(tmp_path):
    write_month(tmp_path, "r", "2019-01", 2, 2.0)
    write_month(tmp_path, "r", "2019-02", 3, 2.1)
    write_month(tmp_path, "g", "2019-01", 4, 2.2)
    return tmp_path


def test_months_are_concatenated_in_order(transects_dir):
    ds = load_transects("r", transects_dir=transects_dir)
    assert ds.sizes == {"transect": 5, "point": 3}
    assert ds.transect.values.tolist() == list(range(5))
    assert ds.month.values.tolist() == ["2019-01"] * 2 + ["2019-02"] * 3
    np.testing.assert_allclose(ds.obs.isel(point=0), [2.0, 2.0, 2.1, 2.1, 2.1])


def test_months_filter(transects_dir):
    ds = load_transects("r", months=["2019-02"], transects_dir=transects_dir)
    assert set(ds.month.values) == {"2019-02"} and ds.sizes["transect"] == 3


def test_default_directory_is_under_the_user_data_dir(transects_dir, monkeypatch):
    user = transects_dir.parent / "user"
    (user / "trax").mkdir(parents=True)
    (user / "trax" / "transects").symlink_to(transects_dir)
    monkeypatch.setenv("SLV_USER_DATA_DIR", str(user))
    assert load_transects("g").sizes["transect"] == 4


def test_missing_files_raise(transects_dir):
    with pytest.raises(FileNotFoundError, match="line 'b'"):
        load_transects("b", transects_dir=transects_dir)
    with pytest.raises(FileNotFoundError):
        load_transects("r", months=["2030-01"], transects_dir=transects_dir)
