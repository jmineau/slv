"""Tests for slv.measurements.mobile.obs: building and loading ``obs.parquet``."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest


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


def test_build_drops_manual_cal_rows_at_a_collapsed_pressure_whatever_the_flag(
    monkeypatch,
):
    """The pipeline writes -64 (hot cavity) over -63, so the drop follows the pressure."""
    t = pd.date_range("2025-07-01 20:00", periods=3, freq="10s")
    tables = {
        ("lgr_ugga_manual_cal", "qaqc"): pd.DataFrame(
            {
                "Time_UTC": t,
                "CH4": 2.0,
                "QAQC_Flag": [0, -63, -64],
                "Cavity_P_torr": [140.0, 50.0, 50.0],
            }
        )
    }
    out = _build(monkeypatch, tables, (t[0], t[-1]))
    assert out.Time_UTC.tolist() == [t[0]]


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
    with pytest.raises(ValueError, match="Unknown location 'outdoors'.*on_track"):
        load_trax_obs(cache, location="outdoors")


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


def _fake_uataq(monkeypatch, frame):
    """
    Stand-in for ``uataq.read_data`` with its keywords, so a renamed one raises
    ``TypeError`` as the real function does; records what it was called with.
    """
    import uataq

    seen = {}

    def read_data(
        SID,
        instruments="all",
        group=None,
        level=None,
        time_range=None,
        workers=1,
        file_pattern=None,
    ):
        seen.update(site=SID, instrument=instruments, level=level, workers=workers)
        return {instruments: frame}

    monkeypatch.setattr(uataq, "read_data", read_data)
    return seen


def test_read_support_reads_the_qaqc_level_and_renames_uataq_s_columns(monkeypatch):
    from slv.measurements.mobile.obs import _read_support

    t = pd.date_range("2024-01-01", periods=2, freq="10s", name="Time_UTC")
    frame = pd.DataFrame(
        {
            "CH4d_ppm": [1.5, 2.0],
            "QAQC_Flag": [0, -63],
            "Internal_P_torr": [140.0, 120.0],
            "ID_CH4": [-10.0, -10.0],
        },
        index=t,
    )
    seen = _fake_uataq(monkeypatch, frame)
    out = _read_support("trx01", "lgr_ugga", (t[0], t[-1]), workers=4)
    assert seen == {
        "site": "trx01",
        "instrument": "lgr_ugga",
        "level": "qaqc",
        "workers": 4,
    }
    assert out.columns.tolist() == [
        "Time_UTC",
        "CH4_raw",
        "QAQC_Flag",
        "Cavity_P_torr",
        "ID_CH4",
    ]
    assert out.CH4_raw.tolist() == [
        1.5,
        2.0,
    ]  # not validated: the dropout rule sees 1.5
    assert out.Cavity_P_torr.tolist() == [140.0, 120.0]


def test_read_lgr_reads_its_level_and_renames_uataq_s_columns(monkeypatch):
    from slv.measurements.mobile.obs import _read_lgr

    t = pd.date_range("2024-01-01", periods=2, freq="10s", name="Time_UTC")
    frame = pd.DataFrame(
        {
            "CH4d_ppm_cal": [2.0, 2.1],
            "QAQC_Flag": [0, 0],
            "ID_CH4": [-10.0, -99.0],
            "Internal_P_torr": [140.0, 139.0],
        },
        index=t,
    )
    seen = _fake_uataq(monkeypatch, frame)
    out = _read_lgr(
        "trx01",
        "lgr_ugga",
        "calibrated",
        "CH4d_ppm_cal",
        (t[0], t[-1]),
        workers=2,
        keep=("Cavity_P_torr",),
    )
    assert seen == {
        "site": "trx01",
        "instrument": "lgr_ugga",
        "level": "calibrated",
        "workers": 2,
    }
    assert out.columns.tolist() == ["Time_UTC", "CH4", "Cavity_P_torr"]
    assert out.CH4.iloc[0] == 2.0 and np.isnan(out.CH4.iloc[1])  # ID -99 is not ambient
    assert out.Cavity_P_torr.tolist() == [140.0, 139.0]


def _fake_read_lgr(tables):
    """
    Stand-in for ``obs._read_lgr``: ``tables[(instrument, lvl)]`` is a ``Time_UTC``/``CH4``
    frame, cut to ``time_range`` including both ends as uataq does; a missing entry is None,
    like a level with no files.
    """

    def read(site, instrument, lvl, value_col, time_range, workers, **kwargs):
        if (instrument, lvl) not in tables:
            return None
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

    def read_support(site, instrument, time_range, workers):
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


def _fake_levels(monkeypatch, frames):
    """
    Stand-in for ``uataq.read_data`` that returns ``frames[(instrument, level)]`` and
    raises ReaderError, as uataq does, for a level with no files.
    """
    import uataq

    from slv.measurements.mobile import obs as obs_mod

    def read_data(
        SID,
        instruments="all",
        group=None,
        level=None,
        time_range=None,
        workers=1,
        file_pattern=None,
    ):
        if (instruments, level) not in frames:
            raise uataq.errors.ReaderError(f"No {level} data found for {instruments}")
        return {instruments: frames[(instruments, level)]}

    monkeypatch.setattr(uataq, "read_data", read_data)
    monkeypatch.setattr(obs_mod, "merge_with_gps", _fake_merge_with_gps)


def test_a_missing_level_is_reported(monkeypatch, capsys):
    from slv.measurements.mobile.obs import build_trax_obs

    t = pd.date_range("2016-01-10", periods=3, freq="10s", name="Time_UTC")
    cal = pd.DataFrame({"CH4d_ppm_cal": 2.0, "QAQC_Flag": 0, "ID_CH4": -10.0}, index=t)
    _fake_levels(monkeypatch, {("lgr_ugga", "calibrated"): cal})
    out = build_trax_obs(time_range=(t[0], t[-1]), classify=False)
    assert (out.cal_source == "pipeline").all() and len(out) == 3
    printed = capsys.readouterr().out
    assert "no lgr_ugga_manual_cal qaqc data: ReaderError" in printed
    assert "no lgr_ugga qaqc data: ReaderError" in printed  # the support read


def test_an_error_after_the_read_stops_the_build(monkeypatch):
    """A level that was read but cannot be processed is not "no data"."""
    from slv.measurements.mobile.obs import build_trax_obs

    t = pd.date_range("2022-06-01 18:00", periods=3, freq="10s", name="Time_UTC")
    frames = {
        # the value column under another name, as after a reader change upstream
        ("lgr_ugga", "calibrated"): pd.DataFrame(
            {"CH4_ppm_cal": 2.0, "QAQC_Flag": 0, "ID_CH4": -10.0}, index=t
        ),
        ("lgr_ugga_manual_cal", "qaqc"): pd.DataFrame(
            {"CH4d_ppm": 2.1, "QAQC_Flag": 0, "ID_CH4": -10.0, "Cavity_P_torr": 140.0},
            index=t,
        ),
    }
    _fake_levels(monkeypatch, frames)
    # it used to build the chunk from the manual-cal rows alone
    with pytest.raises(ValueError, match="CH4 not found"):
        build_trax_obs(time_range=(t[0], t[-1]), classify=False)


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
    # the site names the record the cache holds, workers changes no value
    assert len(load_trax_obs(cache=cache, site="trx01", workers=4)) == 3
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
