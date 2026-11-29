"""Tests for slv.measurements.mobile: calibration windows, obs location filter, route buffer."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from slv.measurements.mobile.calibration import (
    CAL_SOURCES,
    filter_cal_source,
    load_trax_uncalibrated_windows,
    select_uncalibrated,
)


def test_packaged_windows_parse():
    w = load_trax_uncalibrated_windows(enabled_only=False)
    assert list(w.columns) == ["start", "end", "reason", "enabled"]
    assert (w.end > w.start).all()
    assert w.enabled.dtype == bool
    # the Jan-Feb 2016 tank-out window is the first row and enabled
    assert w.start.iloc[0] == pd.Timestamp("2016-01-01") and w.enabled.iloc[0]


def test_select_uncalibrated_respects_windows_and_exclusions():
    windows = pd.DataFrame(
        {
            "start": [pd.Timestamp("2016-01-01")],
            "end": [pd.Timestamp("2016-03-12")],
            "reason": ["test"],
            "enabled": [True],
        }
    )
    t = pd.to_datetime(
        [
            "2015-12-31 23:00",
            "2016-01-15 12:00",
            "2016-02-01 00:00",
            "2016-03-12 00:00",
            "2016-04-01 00:00",
        ]
    )
    qaqc = pd.DataFrame({"Time_UTC": t, "CH4": [2.0, 2.1, float("nan"), 2.2, 2.3]})
    out = select_uncalibrated(qaqc, windows)
    # inside the half-open window, non-NaN only
    assert list(out.Time_UTC) == [pd.Timestamp("2016-01-15 12:00")]
    assert (out.cal_source == "uncalibrated").all()
    # times that already have a pipeline calibration are dropped
    out2 = select_uncalibrated(
        qaqc, windows, exclude_times=pd.Index([pd.Timestamp("2016-01-15 12:00")])
    )
    assert out2.empty


def test_filter_cal_source_switch():
    df = pd.DataFrame({"CH4_ppm": [2.0, 2.1, 2.2], "cal_source": list(CAL_SOURCES)})
    assert len(filter_cal_source(df, include_uncalibrated=True)) == 3
    kept = filter_cal_source(df, include_uncalibrated=False)
    assert set(kept.cal_source) == {"pipeline", "manual_cal"}


def test_filter_location_sets():
    from slv.measurements.mobile.location import LOCATION_SETS, filter_location

    df = pd.DataFrame(
        {
            "state": ["route", "line", "stopped", "yard", "depot", "unknown"],
            "CH4": range(6),
        }
    )
    assert filter_location(df).state.tolist() == ["route", "line", "stopped"]
    assert filter_location(df, "outdoor").state.tolist() == [
        "route",
        "line",
        "stopped",
        "yard",
    ]
    assert len(filter_location(df, "all")) == 6 and len(filter_location(df, None)) == 6
    assert filter_location(df, ("depot",)).state.tolist() == ["depot"]
    assert set(LOCATION_SETS) == {"on_track", "outdoor", "all"}
    # frames without a state column pass through untouched
    assert len(filter_location(df.drop(columns="state"))) == 6


def test_label_trax_location_with_given_states():
    from slv.measurements.mobile.location import label_trax_location

    idx = pd.date_range("2025-03-01", periods=3, freq="1min")
    states = pd.DataFrame(
        {
            "state": pd.Categorical(["yard", "depot", "line"]),
            "indoor": pd.array([False, True, False], dtype="boolean"),
            "yard_name": ["JRRSC", "JRRSC", None],
        },
        index=idx,
    )
    obs = pd.DataFrame(
        {
            "Time_UTC": [
                idx[0] + pd.Timedelta("10s"),
                idx[1] + pd.Timedelta("59s"),
                idx[2],
                idx[2] + pd.Timedelta("5min"),
            ],
            "CH4_ppm": [2.0, 2.5, 2.1, 2.2],
        }
    )
    out = label_trax_location(obs, states=states)
    assert out.state.tolist() == ["yard", "depot", "line", "unknown"]
    assert out.indoor.tolist()[:3] == [False, True, False] and pd.isna(
        out.indoor.iloc[3]
    )
    assert out.yard_name.tolist()[:2] == ["JRRSC", "JRRSC"]


@pytest.mark.parametrize(("kwargs", "expected"), [({}, 1), ({"num_processes": 3}, 3)])
def test_label_trax_location_reads_the_gps_on_num_processes(
    monkeypatch, kwargs, expected
):
    """The location step reads the GPS files on the same processes as its distances."""
    from slv.measurements.mobile import gps
    from slv.measurements.mobile.location import label_trax_location

    seen = {}

    def fake_read_trax_gps(time_range, site="trx01", **kw):
        seen.update(time_range=time_range, site=site, **kw)
        return pd.DataFrame()  # no GPS: every minute comes back unknown

    monkeypatch.setattr(gps, "read_trax_gps", fake_read_trax_gps)
    obs = pd.DataFrame(
        {"Time_UTC": pd.to_datetime(["2025-03-01 00:00:10"]), "CH4_ppm": [2.0]}
    )
    out = label_trax_location(obs, site="trx02", **kwargs)
    assert seen["num_processes"] == expected and seen["site"] == "trx02"
    assert out.state.tolist() == ["unknown"]


def test_filter_near_routes_does_not_duplicate_on_shared_track():
    import geopandas as gpd
    from shapely.geometry import LineString

    from slv.measurements.mobile.network import filter_near_routes

    # two lines sharing a trunk (x 0..100), then diverging
    routes = gpd.GeoDataFrame(
        {"line": ["R", "B"]},
        geometry=[
            LineString([(0, 0), (100, 0), (200, 50)]),
            LineString([(0, 0), (100, 0), (200, -50)]),
        ],
        crs="EPSG:32612",
    )
    pts = gpd.GeoDataFrame(
        {"id": [1, 2, 3]},
        geometry=gpd.points_from_xy(
            [50, 190, 150], [5, 45, 300]
        ),  # trunk, R branch, far away
        crs="EPSG:32612",
    ).to_crs("EPSG:4326")
    out = filter_near_routes(pts, routes, 20)
    assert out.id.tolist() == [1, 2]  # point 1 once, not twice


def test_low_pressure_rule_keeps_band_and_tags():
    from slv.measurements.mobile.qc import LOW_PRESSURE_BAND, apply_low_pressure_rule

    df = pd.DataFrame(
        {
            "Time_UTC": pd.date_range("2026-08-01", periods=5, freq="10s"),
            "CH4": [2.0, 2.1, 2.2, 2.3, 2.4],
            "QAQC_Flag": [0, -63, -63, -63, -63],
            "Cavity_P_torr": [140.0, 132.0, 105.0, 30.0, float("nan")],
        }
    )
    out = apply_low_pressure_rule(df, LOW_PRESSURE_BAND)
    # flag 0 untouched, -63 inside 100-145 kept and tagged, collapse (30 torr) and NaN dropped
    assert out.CH4.notna().tolist() == [True, True, True, False, False]
    assert out.low_pressure.tolist() == [False, True, True, False, False]
    # band=None drops every -63 row
    out2 = apply_low_pressure_rule(df, None)
    assert out2.CH4.notna().tolist() == [True, False, False, False, False]
    assert not out2.low_pressure.any()


def test_low_pressure_rule_tags_by_measured_pressure_whatever_the_flag():
    """The pipeline writes -64 (hot cavity) over -63, so the tag follows the pressure."""
    from slv.measurements.mobile.qc import LOW_PRESSURE_BAND, apply_low_pressure_rule

    rows = [  # (flag, torr, kept, tagged)
        (-63, 120.0, True, True),  # -63 inside the band, as before
        (-63, np.nan, False, False),  # -63 with no pressure: dropped, as before
        (-64, 108.0, True, True),  # hot cavity at low pressure: the miss
        (-64, 140.0, True, False),  # hot cavity at normal pressure
        (-64, np.nan, True, False),  # hot cavity, no pressure reading
        (0, 120.0, True, True),  # any flag at low pressure
        (0, 140.0, True, False),
        (-64, 100.0, True, True),  # band edges are inclusive, as Series.between
        (-64, 99.9, True, False),
        (0, 134.9, True, True),  # the pipeline's own bounds (135, 145) are normal
        (0, 135.0, True, False),
        (0, 145.0, True, False),
        (-64, 60.0, True, False),  # outside the band: not tagged
    ]
    flag, torr, kept, tagged = zip(*rows, strict=True)
    df = pd.DataFrame(
        {
            "Time_UTC": pd.date_range("2026-08-01", periods=len(rows), freq="10s"),
            "CH4": 2.0,
            "QAQC_Flag": flag,
            "Cavity_P_torr": torr,
        }
    )
    out = apply_low_pressure_rule(df, LOW_PRESSURE_BAND)
    assert out.CH4.notna().tolist() == list(kept)
    assert out.low_pressure.tolist() == list(tagged)
    # band=None tags nothing
    assert not apply_low_pressure_rule(df, None).low_pressure.any()


def test_load_without_low_pressure_drops_hot_cavity_rows_at_low_pressure(
    monkeypatch, tmp_path
):
    from slv.measurements.mobile.obs import load_trax_obs

    t = pd.date_range("2026-08-01 21:00", periods=4, freq="10s")
    tables = {
        ("lgr_ugga_manual_cal", "qaqc"): pd.DataFrame(
            {
                "Time_UTC": t,
                "CH4": 2.0,
                "QAQC_Flag": [0, -63, -64, -64],
                "Cavity_P_torr": [140.0, 120.0, 108.0, 140.0],
            }
        )
    }
    out = _build(monkeypatch, tables, (t[0], t[-1]))
    assert out.low_pressure.tolist() == [False, True, True, False]
    cache = tmp_path / "obs.parquet"
    pd.DataFrame(out.drop(columns="geometry")).assign(state="route").to_parquet(cache)
    kept = load_trax_obs(cache, include_low_pressure=False, epoch_offset=False)
    assert kept.Time_UTC.tolist() == [t[0], t[3]]


def test_build_chunk_edges_cover_range():
    """The year chunking used by build_trax_obs covers the range without gaps or overlaps."""
    t0, t1 = pd.Timestamp("2014-12-09"), pd.Timestamp("2016-03-05")
    edges = pd.date_range(t0, t1, freq="YS")
    edges = pd.DatetimeIndex([t0, *edges[(edges > t0) & (edges < t1)], t1])
    assert edges.tolist() == [
        t0,
        pd.Timestamp("2015-01-01"),
        pd.Timestamp("2016-01-01"),
        t1,
    ]


def test_slope_guard_drops_outlier_slope_rows():
    from slv.measurements.mobile.qc import apply_slope_guard

    t = pd.date_range("2019-06-22", periods=300, freq="min")
    m = pd.Series(1.0, index=range(300))
    m.iloc[100:160] = 0.7  # one bad reference period interpolated over an hour
    df = pd.DataFrame({"Time_UTC": t, "CH4": 2.0, "CH4d_m": m})
    out = apply_slope_guard(df, 0.05)
    assert out.CH4.isna().sum() == 60 and out.CH4.iloc[:100].notna().all()
    # no-op cases: tol=None, missing column, too few rows for a daily median
    assert apply_slope_guard(df, None).CH4.notna().all()
    assert apply_slope_guard(df.drop(columns="CH4d_m"), 0.05).CH4.notna().all()
    assert apply_slope_guard(df.iloc[:50], 0.05).CH4.notna().all()


def _guard_day(slopes, day="2017-04-15"):
    """One day's rows at these slopes, each with a CH4, run through the guard at 5 %."""
    from slv.measurements.mobile.qc import apply_slope_guard

    t = pd.date_range(day, periods=len(slopes), freq="10s")
    df = pd.DataFrame({"Time_UTC": t, "CH4": 2.0, "CH4d_m": slopes})
    return apply_slope_guard(df, 0.05).CH4.notna().to_numpy()


def test_slope_guard_broken_median_keeps_the_rows_near_1():
    """Most of the day is a dead reference, so its median is near 0: the rows near 1 stay."""
    slopes = np.r_[np.full(200, -0.004), np.full(100, 1.006)]
    kept = _guard_day(slopes)
    assert kept.tolist() == [False] * 200 + [True] * 100


def test_slope_guard_broken_median_drops_a_row_matching_it():
    """A slope of 0.37 is a failed calibration even when the day's median is 0.37 too."""
    slopes = np.r_[np.full(200, 0.37), np.full(100, 1.006)]
    kept = _guard_day(slopes)
    assert kept.tolist() == [False] * 200 + [True] * 100


def test_slope_guard_broken_median_drops_a_bad_slope():
    """A day on a ramp, no working calibration in it: judged against 1, nothing stays."""
    slopes = np.r_[np.full(200, 0.03), np.full(100, 0.785)]
    assert not _guard_day(slopes).any()


def test_slope_guard_low_slope_on_a_sane_day_still_goes():
    """A median near 1 is still the reference: 0.91 on a day at 0.99 goes, as in Aug 2020."""
    slopes = np.r_[np.full(200, 0.99), np.full(100, 0.91)]
    kept = _guard_day(slopes)
    assert kept.tolist() == [True] * 200 + [False] * 100


def test_slope_guard_low_median_inside_the_tolerance_stays_the_reference():
    """A median 4.5 % from 1 is judged as before: rows near it stay, rows 5 % off it go."""
    slopes = np.r_[np.full(200, 0.955), np.full(50, 0.948), np.full(50, 0.90)]
    kept = _guard_day(slopes)
    assert kept.tolist() == [True] * 250 + [False] * 50


def test_slope_guard_decides_each_day_on_its_own_median():
    """A broken day beside a working one: the working day's rows are not judged against 1."""
    from slv.measurements.mobile.qc import apply_slope_guard

    t = pd.date_range("2019-01-23 22:00", periods=540, freq="min")  # 120 rows, then 420
    m = np.r_[np.full(120, 0.955), np.full(320, -0.004), np.full(100, 1.006)]
    df = pd.DataFrame({"Time_UTC": t, "CH4": 2.0, "CH4d_m": m})
    kept = apply_slope_guard(df, 0.05).CH4.notna().to_numpy()
    assert kept.tolist() == [True] * 120 + [False] * 320 + [True] * 100


def test_slope_guard_accepts_string_slopes():
    """Multiprocess uataq reads can hand back the slope column as strings."""
    from slv.measurements.mobile.qc import apply_slope_guard

    t = pd.date_range("2019-06-22", periods=200, freq="min")
    m = ["1.0"] * 150 + ["0.7"] * 50
    df = pd.DataFrame(
        {"Time_UTC": t, "CH4": 2.0, "CH4d_m": pd.array(m, dtype="string[pyarrow]")}
    )
    out = apply_slope_guard(df, 0.05)
    assert out.CH4.isna().sum() == 50


def test_gps_numeric_coercion_handles_all_na_string_columns():
    from slv.measurements.mobile.gps import _coerce_numeric

    df = pd.DataFrame(
        {
            "Latitude_deg": [40.7, 40.8],
            "Speed_m_s": pd.array([None, None], dtype="string[pyarrow]"),
            "Status": ["A", "A"],
        }
    )
    out = _coerce_numeric(df)
    assert out["Speed_m_s"].dtype == np.float64 and out["Speed_m_s"].isna().all()
    assert out["Latitude_deg"].dtype == np.float64
    assert out["Latitude_deg"].tolist() == [40.7, 40.8]
    assert out["Status"].tolist() == ["A", "A"]  # non-GPS columns untouched
    # a plain float column takes a numeric reduction (the Arrow string one raised)
    assert np.isnan(out["Speed_m_s"].median())


def test_gps_numeric_coercion_converts_any_dtype_as_going_through_object_did():
    from slv.measurements.mobile.gps import _coerce_numeric

    columns = {
        "float64": pd.Series([1.5, np.nan, -0.0, 3.0, 1e300]),
        "float32": pd.Series(np.array([1.5, np.nan, 0.1, 2.25, 3.0], dtype="float32")),
        "int64": pd.Series([1, 2, 3, 2**62 + 1, -5]),
        "uint8": pd.Series(np.array([1, 2, 3, 4, 255], dtype="uint8")),
        "bool": pd.Series([True, False, True, True, False]),
        "Float64": pd.Series([1.5, None, 3.0, 4.0, 5.0], dtype="Float64"),
        "Int64": pd.Series([1, None, 3, 4, 5], dtype="Int64"),
        "float64[pyarrow]": pd.Series(
            [1.5, None, 3.0, 4.0, 5.0], dtype="float64[pyarrow]"
        ),
        "int64[pyarrow]": pd.Series([1, None, 3, 4, 5], dtype="int64[pyarrow]"),
        "string": pd.Series(["1.5", "x", None, "-2", " 3"]),
        "string[pyarrow]": pd.Series(
            ["1.5", "x", None, "-2", "3e2"], dtype="string[pyarrow]"
        ),
        "object": pd.Series([1.5, "x", None, 2, True], dtype=object),
        "all-NA string[pyarrow]": pd.Series([None] * 5, dtype="string[pyarrow]"),
    }
    names = list(columns)
    df = pd.DataFrame(columns, index=pd.date_range("2024-01-01", periods=5, freq="s"))
    out = _coerce_numeric(df.copy(), cols=names)
    for c in names:
        was = pd.to_numeric(df[c].astype(object), errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        )
        assert out[c].dtype == np.float64, c
        assert np.array_equal(out[c].to_numpy(), was, equal_nan=True), c
        assert out.index.equals(df.index)


# --------------------------------------------------------------------------- load / build


def test_load_trax_obs_applies_the_location_filter(tmp_path):
    from slv.measurements.mobile.obs import load_trax_obs

    states = ["route", "line", "stopped", "yard", "depot", "unknown"]
    pd.DataFrame(
        {
            "Time_UTC": pd.date_range("2024-01-01", periods=6, freq="min"),
            "CH4_ppm": 2.0,
            "Latitude_deg": 40.7,
            "Longitude_deg": -111.9,
            "cal_source": "pipeline",
            "low_pressure": False,
            "state": states,
        }
    ).to_parquet(tmp_path / "obs.parquet")
    cache = tmp_path / "obs.parquet"
    assert load_trax_obs(cache).state.tolist() == ["route", "line", "stopped"]
    assert load_trax_obs(cache, location="outdoor").state.tolist() == states[:4]
    assert load_trax_obs(cache, location="all").state.tolist() == states


def test_load_trax_obs_keeps_the_filtered_rows_with_their_offset_and_point(tmp_path):
    import geopandas as gpd

    from slv.measurements.mobile.obs import load_trax_obs

    n = 8
    raw = pd.DataFrame(
        {
            "Time_UTC": pd.date_range("2024-03-01", periods=n, freq="min"),
            "CH4_ppm": 2.0 + np.arange(n) * 0.1,
            "Latitude_deg": 40.7 + np.arange(n) * 0.01,
            "Longitude_deg": -111.9 - np.arange(n) * 0.01,
            "cal_source": ["pipeline", "uncalibrated"] * 4,
            "low_pressure": [False, False, True, False, False, True, False, False],
            "state": [
                "route",
                "route",
                "line",
                "yard",
                "route",
                "stopped",
                "depot",
                "x",
            ],
        }
    )
    legacy = tmp_path / "legacy.parquet"  # no epoch_offset_ppm column yet
    raw.to_parquet(legacy)
    stored = tmp_path / "stored.parquet"
    raw.assign(epoch_offset_ppm=np.arange(n) * -0.01).to_parquet(stored)

    def check(out, rows, offset, labels=None):
        assert isinstance(out, gpd.GeoDataFrame) and out.crs == "EPSG:4326"
        assert out.index.tolist() == (rows if labels is None else labels)
        assert out.Time_UTC.tolist() == raw.Time_UTC[rows].tolist()
        assert out.CH4_ppm.tolist() == [2.0 + r * 0.1 - offset(r) for r in rows]
        assert out.geometry.x.tolist() == raw.Longitude_deg[rows].tolist()
        assert out.geometry.y.tolist() == raw.Latitude_deg[rows].tolist()

    # an obs.parquet without the column gets the packaged epoch's offset (-0.002 ppm)
    out = load_trax_obs(legacy)
    check(out, [0, 1, 2, 4, 5], lambda r: -0.002)
    assert (
        out.epoch_offset_applied_ppm.eq(-0.002).all()
        and out.epoch_offset_ppm.eq(0).all()
    )
    both = load_trax_obs(legacy, include_uncalibrated=False, include_low_pressure=False)
    check(both, [0, 4], lambda r: -0.002)
    # a stored offset is used row by row, and epoch_offset=False leaves the values alone
    check(load_trax_obs(stored), [0, 1, 2, 4, 5], lambda r: r * -0.01)
    # the frame says what was done: the applied offsets, and none left to apply
    done = load_trax_obs(stored)
    assert done.epoch_offset_applied_ppm.tolist() == [
        r * -0.01 for r in [0, 1, 2, 4, 5]
    ]
    assert done.epoch_offset_ppm.eq(0).all()
    # the file stays raw (a second read gives the same), and epoch_offset=False keeps
    # the stored offsets and adds no applied column
    assert load_trax_obs(stored).CH4_ppm.tolist() == done.CH4_ppm.tolist()
    assert "epoch_offset_applied_ppm" not in load_trax_obs(stored, epoch_offset=False)
    assert (
        pd.read_parquet(stored).epoch_offset_ppm.tolist()
        == (np.arange(n) * -0.01).tolist()
    )
    check(load_trax_obs(stored, epoch_offset=False), [0, 1, 2, 4, 5], lambda r: 0.0)
    check(load_trax_obs(stored, location="all"), list(range(n)), lambda r: r * -0.01)
    # a time range reads part of the file (and numbers the rows it read from 0); nothing
    # kept is still a frame with points
    part = load_trax_obs(stored, time_range=("2024-03-01 00:03", "2024-03-01 00:06"))
    check(part, [4, 5], lambda r: r * -0.01, labels=[1, 2])
    none = load_trax_obs(stored, location=())
    assert isinstance(none, gpd.GeoDataFrame) and none.empty and none.crs == "EPSG:4326"
    assert "geometry" in none.columns


def _fake_read_lgr(tables):
    """
    Stand-in for ``obs._read_lgr``: ``tables[(instrument, lvl)]`` is a ``Time_UTC``/``CH4``
    frame, cut to ``time_range`` including both ends as uataq does; a missing entry raises
    ReaderError like a level with no files.
    """
    import uataq

    def read(site, instrument, lvl, value_col, time_range, num_processes, **kwargs):
        if (instrument, lvl) not in tables:
            raise uataq.errors.ReaderError(f"no {instrument} {lvl} files")
        t = tables[(instrument, lvl)]
        t0, t1 = (pd.Timestamp(x) for x in time_range)
        return t[(t.Time_UTC >= t0) & (t.Time_UTC <= t1)].reset_index(drop=True)

    return read


def _fake_merge_with_gps(site, org, obs, **kwargs):
    return obs.assign(Latitude_deg=40.7, Longitude_deg=-111.9)


def _build(monkeypatch, tables, time_range, windows=None, **kwargs):
    from slv.measurements.mobile import obs as obs_mod

    monkeypatch.setattr(obs_mod, "_read_lgr", _fake_read_lgr(tables))
    monkeypatch.setattr(obs_mod, "merge_with_gps", _fake_merge_with_gps)
    # the qaqc support read (dropouts, cavity pressure) must not reach the archive in tests
    support = tables.get(
        "support",
        pd.DataFrame(
            {
                "Time_UTC": pd.to_datetime([]),
                "CH4_raw": pd.Series(dtype=float),
                "QAQC_Flag": pd.Series(dtype=float),
                "Cavity_P_torr": pd.Series(dtype=float),
                "ID_CH4": pd.Series(dtype=float),
            }
        ),
    )
    monkeypatch.setattr(obs_mod, "_read_support", lambda *a, **k: support)
    if windows is None:
        windows = pd.DataFrame({"start": pd.to_datetime([]), "end": pd.to_datetime([])})
    return obs_mod.build_trax_obs(
        time_range=time_range, windows=windows, classify=False, **kwargs
    )


def test_build_keeps_pipeline_over_manual_cal_over_uncalibrated(monkeypatch):
    t = pd.date_range("2024-08-21", periods=3000, freq="s")
    tables = {
        ("lgr_ugga", "calibrated"): pd.DataFrame({"Time_UTC": t[:1000], "CH4": 2.0}),
        ("lgr_ugga_manual_cal", "qaqc"): pd.DataFrame(
            {"Time_UTC": t[:2000], "CH4": 2.1}
        ),
        ("lgr_ugga", "qaqc"): pd.DataFrame({"Time_UTC": t, "CH4": 2.2}),
    }
    windows = pd.DataFrame({"start": [t[0]], "end": [t[-1] + pd.Timedelta("1s")]})
    out = _build(monkeypatch, tables, (t[0], t[-1]), windows)
    assert out.cal_source.tolist() == (
        ["pipeline"] * 1000 + ["manual_cal"] * 1000 + ["uncalibrated"] * 1000
    )


def test_build_skips_an_unreadable_uncalibrated_window(monkeypatch):
    t = pd.date_range("2016-01-10", periods=10, freq="10s")
    tables = {("lgr_ugga", "calibrated"): pd.DataFrame({"Time_UTC": t, "CH4": 2.0})}
    windows = pd.DataFrame({"start": [t[0]], "end": [t[-1]]})
    out = _build(monkeypatch, tables, (t[0], t[-1]), windows)
    assert len(out) == 10 and (out.cal_source == "pipeline").all()


def test_build_with_no_data_returns_empty_frame_with_columns(monkeypatch):
    import geopandas as gpd

    out = _build(monkeypatch, {}, ("2016-01-01", "2016-02-01"))
    assert isinstance(out, gpd.GeoDataFrame) and out.empty
    assert {"Time_UTC", "CH4_ppm", "cal_source", "low_pressure"} <= set(out.columns)
    assert str(out.crs) == "EPSG:4326"


def test_build_chunks_do_not_duplicate_a_row_on_the_edge(monkeypatch):
    t = pd.to_datetime(
        ["2015-12-31 23:59:50", "2016-01-01 00:00:00", "2016-01-01 00:00:10"]
    )
    tables = {("lgr_ugga", "calibrated"): pd.DataFrame({"Time_UTC": t, "CH4": 2.0})}
    out = _build(monkeypatch, tables, ("2015-12-01", "2016-02-01"))
    assert out.Time_UTC.tolist() == list(t)


def test_merge_with_gps_reads_the_requested_site(monkeypatch):
    import numpy as np
    import pytest
    import uataq

    from slv.measurements.mobile.gps import merge_with_gps

    t = pd.date_range("2024-06-01", periods=100, freq="s")
    gps = pd.DataFrame(
        {
            "Pi_Time": t,
            "Latitude_deg": 40.7,
            "Longitude_deg": np.linspace(-111.95, -111.90, 100),
            "Altitude_msl": np.linspace(1280.0, 1300.0, 100),
        },
        index=pd.Index(t, name="Time_UTC"),
    )
    seen = []

    def fake_read(SID, **kwargs):
        seen.append(SID)
        return {"gps": gps}

    monkeypatch.setattr(uataq, "read_data", fake_read)
    obs = pd.DataFrame({"Time_UTC": t, "CH4": 2.0})
    out = merge_with_gps("trx02", "UATAQ", obs, routes=False, storage_polygon=False)
    assert seen == ["trx02"] and len(out) and "Latitude_deg" in out
    with pytest.raises(ValueError, match="not supported"):
        merge_with_gps("trx02", "horel", obs, routes=False, storage_polygon=False)


# --- 2026-09-22 audit rules -------------------------------------------------------------


def test_dropout_rule_removes_the_window_around_a_laser_dropout():
    from slv.measurements.mobile.qc import apply_dropout_rule, dropout_times

    t = pd.date_range("2025-06-14", periods=40, freq="min")
    support = pd.DataFrame({"Time_UTC": [t[20]], "CH4_raw": [1.2], "ID_CH4": [-10.0]})
    drops = dropout_times(support)
    assert len(drops) == 1
    obs = pd.DataFrame({"Time_UTC": t, "CH4": 2.0, "cal_source": "manual_cal"})
    kept = apply_dropout_rule(obs, drops, window_min=8)
    # minutes 12..28 inclusive are dropped
    assert len(kept) == 40 - 17
    assert not ((kept.Time_UTC >= t[12]) & (kept.Time_UTC <= t[28])).any()


def test_dropout_rule_ignores_reference_rows():
    from slv.measurements.mobile.qc import dropout_times

    t = pd.date_range("2025-06-14", periods=2, freq="min")
    # a reference row (ID_CH4 = the tank value) below the threshold is tank gas, not a dropout
    support = pd.DataFrame(
        {"Time_UTC": t, "CH4_raw": [1.2, 1.2], "ID_CH4": [1.45, -10.0]}
    )
    assert len(dropout_times(support)) == 1


def test_dropout_rule_ignores_rows_without_an_atmosphere_id():
    """A missing ID is not atmosphere, as in normalize_pollutant: a blank-ID reference row at 0 ppm is no dropout."""
    from slv.measurements.mobile.qc import dropout_times

    t = pd.date_range("2026-06-07", periods=2, freq="min")
    support = pd.DataFrame(
        {"Time_UTC": t, "CH4_raw": [0.0, 1.2], "ID_CH4": [np.nan, -10.0]}
    )
    assert dropout_times(support).tolist() == [t[1]]


def test_pressure_rule_drops_pipeline_rows_outside_the_band_only():
    from slv.measurements.mobile.qc import apply_pressure_rule

    t = pd.date_range("2016-12-30", periods=4, freq="min")
    pressure = pd.Series([120.0, 140.0, 150.0, np.nan], index=t)
    obs = pd.DataFrame({"Time_UTC": t, "CH4_ppm": 2.0, "cal_source": "pipeline"})
    kept = apply_pressure_rule(obs, pressure)
    # 120 and 150 torr go; 140 and the row with no reading stay
    assert kept.Time_UTC.tolist() == [t[1], t[3]]
    # manual_cal rows are governed by the low-pressure rule instead
    manual = obs.assign(cal_source="manual_cal")
    assert len(apply_pressure_rule(manual, pressure)) == 4


def test_recover_hot_rows_applies_the_fitted_line():
    """The pipeline calibrates as (raw - b) / m; a hot row gets the same line."""
    from slv.measurements.mobile.qc import recover_hot_rows

    t = pd.date_range("2020-08-15T20:00", periods=3, freq="min")
    cal = pd.DataFrame(
        {
            "Time_UTC": t,
            "CH4": [np.nan, np.nan, 2.1],  # first two blanked by flag -64
            "CH4d_m": [0.98, 0.98, 0.98],
            "CH4d_b": [-0.02, -0.02, -0.02],
            "QAQC_Flag": [-64, -64, 0],
        }
    )
    support = pd.DataFrame(
        {"Time_UTC": t, "CH4_raw": [1.96, 0.5, 2.06], "ID_CH4": -10.0}
    )
    out = recover_hot_rows(cal, support)
    # the valid -64 row is recovered; the 0.5 ppm one falls outside the valid range
    assert out.Time_UTC.tolist() == [t[0]]
    assert out.CH4.iloc[0] == pytest.approx((1.96 + 0.02) / 0.98)


def _hot_frames(ids, raw=None):
    """A ``cal``/``support`` pair of hot (-64) rows, one per ID, blanked as the pipeline does."""
    n = len(ids)
    t = pd.date_range("2019-07-20 20:00:00", periods=n, freq="1s")
    cal = pd.DataFrame(
        {
            "Time_UTC": t,
            "CH4": [np.nan] * n,
            "CH4d_m": [1.004] * n,
            "CH4d_b": [0.0] * n,
            "QAQC_Flag": [-64] * n,
        }
    )
    support = pd.DataFrame(
        {
            "Time_UTC": t,
            "CH4_raw": raw if raw is not None else [1.92 + 0.01 * i for i in range(n)],
            "QAQC_Flag": [-64.0] * n,
            "Cavity_P_torr": [140.0] * n,
            "ID_CH4": ids,
        }
    )
    return t, cal, support


def test_recover_hot_rows_skips_reference_tank_and_flush_rows():
    """#80: a tank or flush row's CH4 is blank too; only the air row comes back."""
    from slv.measurements.mobile.qc import recover_hot_rows

    # air, flushing toward the tank, the 2.85 ppm tank
    t, cal, support = _hot_frames([-10.0, -99.0, 2.85], raw=[1.92, 2.40, 2.862])
    out = recover_hot_rows(cal, support)
    assert out.Time_UTC.tolist() == [t[0]]
    assert out.CH4.iloc[0] == pytest.approx(1.92 / 1.004)
    assert out.index.tolist() == [0]  # indexed like cal


def test_recover_hot_rows_skips_rows_without_an_atmosphere_id():
    """A missing ID is not atmosphere (as in normalize_pollutant), nor is a missing qaqc row."""
    from slv.measurements.mobile.qc import recover_hot_rows

    t, cal, support = _hot_frames([np.nan, -10.0, 2.66])
    out = recover_hot_rows(cal, support.iloc[:2])  # the 2.66 row has no qaqc reading
    assert out.Time_UTC.tolist() == [t[1]]


def test_recover_hot_rows_keeps_every_air_row_as_before():
    """An all-air frame recovers the same rows and values as the slope division alone."""
    from slv.measurements.mobile.qc import recover_hot_rows

    raw = [1.92, 2.05, 0.5, 2.40, 350.0]  # 0.5 and 350 ppm are outside the valid range
    t, cal, support = _hot_frames([-10.0] * 5, raw=raw)
    out = recover_hot_rows(cal, support)
    assert out.Time_UTC.tolist() == [t[0], t[1], t[3]]
    assert out.CH4.tolist() == [1.92 / 1.004, 2.05 / 1.004, 2.40 / 1.004]


def test_build_slope_guard_rejects_recovered_hot_rows(monkeypatch):
    """A hot row is the reading over the same fitted slope, so the guard judges it too."""
    t = pd.date_range("2019-07-20", periods=170, freq="min")
    hot = np.arange(170) >= 150
    m = np.where(np.arange(170) >= 160, 0.7, 1.0)  # the last 10 hot rows: a bad slope
    cal = pd.DataFrame(
        {
            "Time_UTC": t,
            "CH4": np.where(hot, np.nan, 2.0),
            "CH4d_m": m,
            "CH4d_b": 0.0,
            "QAQC_Flag": np.where(hot, -64, 0),
        }
    )
    support = pd.DataFrame(
        {
            "Time_UTC": t,
            "CH4_raw": 2.0,
            "QAQC_Flag": np.where(hot, -64.0, 0.0),
            "Cavity_P_torr": 140.0,
            "ID_CH4": -10.0,
        }
    )
    tables = {("lgr_ugga", "calibrated"): cal, "support": support}
    out = _build(monkeypatch, tables, (t[0], t[-1]))
    assert out.Time_UTC.tolist() == list(t[:160])
    assert (out.cal_source == "pipeline").all() and (out.CH4_ppm == 2.0).all()


def test_epoch_offset_is_stored_and_reversible():
    from slv.measurements.mobile.calibration import (
        apply_epoch_offset,
        epoch_offset_column,
        load_trax_epoch_offsets,
    )

    offsets = load_trax_epoch_offsets()
    assert (offsets.end > offsets.start).all()
    assert offsets.offset_ppm.abs().max() < 0.1  # ppm, a gain error not a blunder
    t = pd.to_datetime(
        ["2026-08-01", "2019-06-01"]
    )  # manual-cal era, then a tank epoch
    col = epoch_offset_column(t)
    assert col.iloc[0] == -0.024 and col.iloc[1] == 0.0
    df = pd.DataFrame(
        {"Time_UTC": t, "CH4_ppm": [2.0, 2.0], "epoch_offset_ppm": col.to_numpy()}
    )
    assert apply_epoch_offset(df).CH4_ppm.tolist() == pytest.approx([2.024, 2.0])
    assert apply_epoch_offset(df, apply=False).CH4_ppm.tolist() == [2.0, 2.0]


def test_apply_epoch_offset_marks_the_frame_and_is_idempotent():
    from slv.measurements.mobile.calibration import (
        apply_epoch_offset,
        epoch_offset_column,
    )

    t = pd.to_datetime(
        ["2026-08-01 20:00", "2019-06-01 20:00"]
    )  # offset -0.024, then none
    raw = pd.DataFrame({"Time_UTC": t, "CH4_ppm": [2.0, 2.0]})
    raw["epoch_offset_ppm"] = epoch_offset_column(t).to_numpy()  # as obs.parquet
    once = apply_epoch_offset(raw)
    assert once.CH4_ppm.tolist() == pytest.approx([2.024, 2.0])
    assert once.epoch_offset_applied_ppm.tolist() == [-0.024, 0.0]
    assert once.epoch_offset_ppm.tolist() == [0.0, 0.0]
    twice = apply_epoch_offset(once)
    pd.testing.assert_frame_equal(twice, once)
    # the input is untouched and an old-style frame (no column at all) corrects once
    assert raw.CH4_ppm.tolist() == [2.0, 2.0] and "epoch_offset_applied_ppm" not in raw
    old = apply_epoch_offset(raw.drop(columns="epoch_offset_ppm"))
    pd.testing.assert_frame_equal(old, once)
    # apply=False leaves a raw frame raw, so it can still be corrected afterwards
    assert apply_epoch_offset(raw, apply=False) is raw
    pd.testing.assert_frame_equal(
        apply_epoch_offset(apply_epoch_offset(raw, False)), once
    )


def test_clock_checked_days_uses_neighbours_for_a_day_without_lin_gps():
    from slv.measurements.mobile.gps import clock_checked_days

    offsets = pd.Series([0.3, 0.3], index=pd.to_datetime(["2019-06-12", "2019-06-14"]))
    days = pd.to_datetime(["2019-06-13", "2019-07-20"])
    ok = clock_checked_days(offsets, days)
    assert pd.Timestamp("2019-06-13") in ok  # bracketed by good days
    assert pd.Timestamp("2019-07-20") not in ok  # no nearby lin GPS at all


def test_clock_checked_days_rejects_a_drifting_clock():
    from slv.measurements.mobile.gps import clock_checked_days

    offsets = pd.Series([3600.0], index=pd.to_datetime(["2018-08-14"]))
    assert clock_checked_days(offsets, pd.to_datetime(["2018-08-14"])) == set()


def test_no_lin_gps_means_no_day_with_a_checked_clock():
    # #70: an empty offsets Series used to carry a RangeIndex that cannot be compared
    # with a day, so the neighbour test raised TypeError
    from slv.measurements.mobile.gps import clock_checked_days, lin_clock_offset_by_day

    days = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])
    for no_gps in (pd.DataFrame(), pd.DataFrame({"Time_UTC": pd.to_datetime([])})):
        offsets = lin_clock_offset_by_day(no_gps)
        assert isinstance(offsets.index, pd.DatetimeIndex) and offsets.empty
        assert clock_checked_days(offsets, days) == set()


def test_a_dropout_just_before_a_chunk_masks_the_chunk_s_first_rows(monkeypatch):
    from slv.measurements.mobile import obs as obs_mod

    support = pd.DataFrame(
        {
            "Time_UTC": pd.to_datetime(["2015-12-31 23:58:00"]),
            "CH4_raw": [1.0],  # a laser dropout in the 2015 chunk
            "QAQC_Flag": [0.0],
            "Cavity_P_torr": [np.nan],
            "ID_CH4": [-10.0],
        }
    )

    def read_support(site, instrument, time_range, num_processes):
        t0, t1 = (pd.Timestamp(x) for x in time_range)
        keep = (support.Time_UTC >= t0) & (support.Time_UTC <= t1)
        return support[keep] if instrument == "lgr_ugga" else support.iloc[:0]

    t = pd.to_datetime(["2016-01-01 00:00:10", "2016-01-01 00:20:00"])
    tables = {("lgr_ugga", "calibrated"): pd.DataFrame({"Time_UTC": t, "CH4": 2.0})}
    monkeypatch.setattr(obs_mod, "_read_lgr", _fake_read_lgr(tables))
    monkeypatch.setattr(obs_mod, "merge_with_gps", _fake_merge_with_gps)
    monkeypatch.setattr(obs_mod, "_read_support", read_support)
    out = obs_mod.build_trax_obs(
        time_range=("2015-12-01", "2016-02-01"),
        windows=pd.DataFrame({"start": pd.to_datetime([]), "end": pd.to_datetime([])}),
        classify=False,
    )
    assert out.Time_UTC.tolist() == [t[1]]


def test_an_error_in_the_rules_stops_the_build(monkeypatch):
    from slv.measurements.mobile import obs as obs_mod

    def broken(cal, tol):
        raise KeyError("CH4d_m")

    monkeypatch.setattr(obs_mod, "apply_slope_guard", broken)
    t = pd.date_range("2016-01-10", periods=3, freq="10s")
    tables = {("lgr_ugga", "calibrated"): pd.DataFrame({"Time_UTC": t, "CH4": 2.0})}
    # it used to empty the chunk's calibrated rows without a word
    with pytest.raises(KeyError, match="CH4d_m"):
        _build(monkeypatch, tables, (t[0], t[-1]))


def test_a_missing_level_is_reported(monkeypatch, capsys):
    t = pd.date_range("2016-01-10", periods=3, freq="10s")
    tables = {("lgr_ugga", "calibrated"): pd.DataFrame({"Time_UTC": t, "CH4": 2.0})}
    _build(monkeypatch, tables, (t[0], t[-1]))
    assert "no manual-cal LGR data" in capsys.readouterr().out


def test_load_trax_obs_refuses_a_site_its_default_cache_does_not_hold(monkeypatch):
    from slv.measurements.mobile import obs as obs_mod

    with pytest.raises(ValueError, match="trx02"):
        obs_mod.load_trax_obs(site="trx02")


def _write_obs_cache(path):
    pd.DataFrame(
        {
            "Time_UTC": pd.date_range("2024-01-01", periods=3, freq="min"),
            "CH4_ppm": 2.0,
            "Latitude_deg": 40.7,
            "Longitude_deg": -111.9,
            "cal_source": "pipeline",
            "low_pressure": False,
            "state": "route",
        }
    ).to_parquet(path)


@pytest.fixture
def stub_build(monkeypatch):
    """Replace build_trax_obs by a stub that records its calls and returns two rows."""
    from slv.measurements.mobile import obs as obs_mod

    calls = []

    def build(**kwargs):
        calls.append(kwargs)
        t = pd.date_range("2025-01-01", periods=2, freq="min")
        data = pd.DataFrame(
            {
                "Time_UTC": t,
                "CH4_ppm": 2.0,
                "Latitude_deg": 40.7,
                "Longitude_deg": -111.9,
                "cal_source": "pipeline",
                "low_pressure": False,
                "state": "route",
            }
        )
        return gpd.GeoDataFrame(
            data, geometry=gpd.points_from_xy(data.Longitude_deg, data.Latitude_deg)
        )

    monkeypatch.setattr(obs_mod, "build_trax_obs", build)
    return calls


def test_load_trax_obs_refuses_build_settings_when_it_reads_the_cache(
    tmp_path, stub_build
):
    from slv.measurements.mobile.obs import load_trax_obs

    cache = tmp_path / "obs.parquet"
    _write_obs_cache(cache)
    with pytest.raises(
        ValueError, match="low_pressure, recover_hot, slope_tol.*rebuild=True"
    ):
        load_trax_obs(cache=cache, slope_tol=None, low_pressure=None, recover_hot=False)
    assert stub_build == []


def test_load_trax_obs_with_rebuild_passes_the_settings_to_the_build(
    tmp_path, stub_build
):
    from slv.measurements.mobile.obs import load_trax_obs

    cache = tmp_path / "obs.parquet"
    _write_obs_cache(cache)
    out = load_trax_obs(cache=cache, rebuild=True, slope_tol=None, recover_hot=False)
    assert stub_build == [{"slope_tol": None, "recover_hot": False}]
    assert len(out) == 2  # the new record, not the 3 cached rows


def test_load_trax_obs_with_no_settings_reads_the_cache_without_a_build(
    tmp_path, stub_build
):
    from slv.measurements.mobile.obs import load_trax_obs

    cache = tmp_path / "obs.parquet"
    _write_obs_cache(cache)
    assert len(load_trax_obs(cache=cache)) == 3
    # the site names the record the cache holds, num_processes changes no value
    assert len(load_trax_obs(cache=cache, site="trx01", num_processes=4)) == 3
    assert stub_build == []


def test_load_trax_obs_builds_with_its_settings_when_there_is_no_cache(
    tmp_path, stub_build
):
    from slv.measurements.mobile.obs import load_trax_obs

    load_trax_obs(cache=tmp_path / "new.parquet", slope_tol=None)
    assert stub_build == [{"slope_tol": None}]
    assert (tmp_path / "new.parquet").exists()


@pytest.fixture(params=["Pacific/Kiritimati", "Pacific/Pago_Pago"])
def local_clock(request, monkeypatch):
    """Set the machine's time zone (UTC+14 or UTC-11); the two never share a date."""
    import time

    monkeypatch.setenv("TZ", request.param)
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_build_trax_obs_ends_at_the_end_of_today_in_utc(monkeypatch, local_clock):
    from slv.measurements.mobile import obs as obs_mod

    ends = []

    def chunk(site, a, b, *args, **kwargs):
        ends.append(b)
        return pd.DataFrame()

    monkeypatch.setattr(obs_mod, "_build_chunk", chunk)
    windows = pd.DataFrame({"start": pd.to_datetime([]), "end": pd.to_datetime([])})
    before = pd.Timestamp.now("UTC").tz_localize(None).ceil("D")
    obs_mod.build_trax_obs(windows=windows, classify=False)
    after = pd.Timestamp.now("UTC").tz_localize(None).ceil("D")
    assert ends[-1] in (before, after)
