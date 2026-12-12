"""Tests for slv.meteorology.pcaps, with soundings replaced by a synthetic VHD."""

import importlib
import os
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from slv.meteorology import pcaps

TIME_RANGE = (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-06"))
OTHER_RANGE = (pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-04"))
RECORD = TIME_RANGE  # the full synthetic sounding record
# TIME_RANGE with 3 soundings (the default min_periods, 12 hours each) added each side
WIDENED_RANGE = (pd.Timestamp("2023-12-30 12:00"), pd.Timestamp("2024-01-07 12:00"))


@pytest.fixture(autouse=True)
def no_user_data_dir(monkeypatch):
    # Never touch the real cache
    monkeypatch.delenv("SLV_USER_DATA_DIR", raising=False)


def _between(series, start, end):
    """The soundings from ``start`` to ``end`` (inclusive; None is open; UTC)."""

    def naive_utc(t):
        t = pd.Timestamp(t)
        return t.tz_convert("UTC").tz_localize(None) if t.tz is not None else t

    if start is not None:
        series = series[series.index >= naive_utc(start)]
    if end is not None:
        series = series[series.index <= naive_utc(end)]
    return series


@pytest.fixture
def fake_soundings(monkeypatch):
    """Replace soundings + VHD with a 12-hourly VHD series; count the calls."""
    calls = []

    record = pd.Series(
        [1, 1, 4, 4, 4, 6, 6, 6, 1, 1, 1],
        index=pd.date_range(*RECORD, freq="12h"),
        dtype=float,
    )

    def fake_get_soundings(start=None, end=None, **kwargs):
        calls.append((start, end))
        return _between(record, start, end)

    monkeypatch.setattr(pcaps, "get_soundings", fake_get_soundings)
    monkeypatch.setattr(
        pcaps.lair.pcaps, "valleyheatdeficit", lambda s, integration_height: s
    )
    return calls


@pytest.fixture
def curated_csv(monkeypatch, tmp_path):
    """A synthetic curated pcap_events.csv in a tmp SLV_USER_DATA_DIR."""
    monkeypatch.setenv("SLV_USER_DATA_DIR", str(tmp_path))
    path = tmp_path / "pcap_events.csv"
    path.write_text("start,end\n2020-01-01 00:00:00,2020-01-03 11:59:59\n")
    return path


def test_default_args_read_pcap_events_csv(fake_soundings, curated_csv):
    events = pcaps.get_pcap_events(TIME_RANGE)
    expected = pd.read_csv(curated_csv, parse_dates=["start", "end"])
    pd.testing.assert_frame_equal(events, expected)
    assert fake_soundings == []


def test_non_default_args_use_own_file(fake_soundings, curated_csv, tmp_path):
    before = curated_csv.read_text()

    events = pcaps.get_pcap_events(TIME_RANGE, threshold=5)
    assert fake_soundings == [(None, None)]  # full sounding record
    assert events["start"].iloc[0] == pd.Timestamp("2024-01-03 12:00")
    assert (tmp_path / "pcap_events_t5_m3.csv").exists()

    again = pcaps.get_pcap_events(TIME_RANGE, threshold=5)
    assert len(fake_soundings) == 1
    pd.testing.assert_frame_equal(again, events)

    pcaps.get_pcap_events(TIME_RANGE, min_periods=2)
    assert (tmp_path / "pcap_events_t4.04_m2.csv").exists()
    assert curated_csv.read_text() == before


def test_time_range_does_not_change_cache_file(fake_soundings, curated_csv):
    default = pcaps.get_pcap_events(TIME_RANGE)
    pd.testing.assert_frame_equal(pcaps.get_pcap_events(OTHER_RANGE), default)

    other = pcaps.get_pcap_events(TIME_RANGE, threshold=5)
    pd.testing.assert_frame_equal(
        pcaps.get_pcap_events(OTHER_RANGE, threshold=5), other
    )
    assert len(fake_soundings) == 1


def test_missing_default_cache_built_from_full_record(
    fake_soundings, monkeypatch, tmp_path
):
    # SLV_USER_DATA_DIR set after import must still be used
    monkeypatch.setenv("SLV_USER_DATA_DIR", str(tmp_path))
    events = pcaps.get_pcap_events(OTHER_RANGE)
    assert fake_soundings == [(None, None)]
    assert (tmp_path / "pcap_events.csv").exists()
    assert len(events) == 1


def test_no_cache_without_user_data_dir(fake_soundings, tmp_path):
    events = pcaps.get_pcap_events(TIME_RANGE)
    assert fake_soundings == [WIDENED_RANGE]
    assert len(events) == 1
    assert not any(tmp_path.iterdir())


def test_no_cache_with_an_empty_user_data_dir(fake_soundings, monkeypatch):
    monkeypatch.setenv("SLV_USER_DATA_DIR", "")
    assert pcaps._pcap_events_cache(pcaps.DEFAULT_THRESHOLD, 3) is None
    pcaps.get_pcap_events(TIME_RANGE)
    assert fake_soundings == [WIDENED_RANGE]


def test_sounding_kwargs_not_cached(fake_soundings, monkeypatch, tmp_path):
    monkeypatch.setenv("SLV_USER_DATA_DIR", str(tmp_path))
    pcaps.get_pcap_events(TIME_RANGE, sounding_kwargs={"months": [1]})
    assert not any(tmp_path.iterdir())


def test_import_without_env_vars(monkeypatch):
    monkeypatch.delenv("SLV_SOUNDINGS_DIR", raising=False)
    importlib.reload(pcaps)


def test_get_soundings_reads_station_subdir(monkeypatch, tmp_path):
    monkeypatch.setenv("SLV_SOUNDINGS_DIR", str(tmp_path))
    seen = {}

    def fake_lair_get_soundings(**kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(pcaps.lair.soundings, "get_soundings", fake_lair_get_soundings)
    pcaps.get_soundings(station="SLC")
    assert seen["sounding_dir"] == tmp_path / "SLC"


def test_filter_pcap_events_multiindex_level(monkeypatch):
    seen = {}

    def fake_get_pcap_events(time_range):
        seen["time_range"] = time_range
        return pd.DataFrame(
            {"start": [pd.Timestamp("2024-01-02")], "end": [pd.Timestamp("2024-01-03")]}
        )

    monkeypatch.setattr(pcaps, "get_pcap_events", fake_get_pcap_events)
    times = pd.date_range("2024-01-01", periods=5, freq="1D")
    index = pd.MultiIndex.from_product(
        [["hdp", "wbb"], times], names=["site", "Time_UTC"]
    )
    data = pd.DataFrame({"CH4": 2.0}, index=index)

    result = pcaps.filter_pcap_events(data, level="Time_UTC")

    assert seen["time_range"] == (times.min(), times.max())
    kept = result.index.get_level_values("Time_UTC")
    assert not kept.isin(times[1:3]).any()
    assert len(result) == 6


def _touch(path, when):
    path.write_text("")
    t = pd.Timestamp(when).timestamp()
    os.utime(path, (t, t))


@pytest.fixture
def cache_and_soundings(curated_csv, monkeypatch, tmp_path):
    """The cache written 2026-01-10 and an empty SLC sounding folder; returns the folder."""
    folder = tmp_path / "soundings" / "SLC"
    folder.mkdir(parents=True)
    monkeypatch.setenv("SLV_SOUNDINGS_DIR", str(tmp_path / "soundings"))
    t = pd.Timestamp("2026-01-10").timestamp()
    os.utime(curated_csv, (t, t))
    return folder


def test_soundings_added_after_the_cache_warn_whatever_their_date(cache_and_soundings):
    # A backfilled year: dated before the cache, written after it
    _touch(cache_and_soundings / "SLC_2024123100.csv", "2025-12-01")
    _touch(cache_and_soundings / "SLC_2025010100.csv", "2026-03-01")
    with pytest.warns(UserWarning, match="added on 2026-03-01"):
        pcaps.get_pcap_events(("2025-01-01", "2025-12-31"))


def test_soundings_written_before_the_cache_do_not_warn(cache_and_soundings):
    _touch(cache_and_soundings / "SLC_2025092312.csv", "2025-09-23")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pcaps.get_pcap_events(("2025-01-01", "2025-12-31"))


def test_an_empty_or_missing_sounding_folder_does_not_warn(
    cache_and_soundings, monkeypatch, tmp_path
):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pcaps.get_pcap_events(TIME_RANGE)  # empty folder
        monkeypatch.setenv("SLV_SOUNDINGS_DIR", str(tmp_path / "nowhere"))
        pcaps.get_pcap_events(TIME_RANGE)  # no folder
        monkeypatch.delenv("SLV_SOUNDINGS_DIR")
        pcaps.get_pcap_events(TIME_RANGE)  # no variable


def test_files_that_are_not_soundings_do_not_warn(cache_and_soundings):
    _touch(cache_and_soundings / "README.txt", "2026-03-01")
    _touch(cache_and_soundings / "SLC_notatime.csv", "2026-03-01")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pcaps.get_pcap_events(TIME_RANGE)


def _stub_soundings(monkeypatch, record):
    """Serve ``record`` as the soundings and the VHD; return the list of calls."""
    calls = []

    def fake_get_soundings(start=None, end=None, **kwargs):
        calls.append((start, end))
        return _between(record, start, end)

    monkeypatch.setattr(pcaps, "get_soundings", fake_get_soundings)
    monkeypatch.setattr(
        pcaps.lair.pcaps, "valleyheatdeficit", lambda s, integration_height: s
    )
    return calls


@pytest.fixture
def pcap_jan_1_to_5(monkeypatch):
    """A 12-hourly record, 2023-12-29 to 2024-01-09, with a PCAP from 01-01 to 01-05."""
    record = pd.Series(1.0, index=pd.date_range("2023-12-29", "2024-01-09", freq="12h"))
    record["2024-01-01":"2024-01-05 12:00"] = 6.0
    return _stub_soundings(monkeypatch, record)


def _hourly(start, end):
    return pd.DataFrame({"CH4": 2.0}, index=pd.date_range(start, end, freq="h"))


def test_data_inside_a_pcap_is_dropped(pcap_jan_1_to_5):
    # The data's own window holds one sounding, too few for an event
    data = _hourly("2024-01-03", "2024-01-03 23:00")
    assert pcaps.filter_pcap_events(data).empty


def test_data_that_starts_partway_through_a_pcap_loses_its_part_of_it(pcap_jan_1_to_5):
    data = _hourly("2024-01-05", "2024-01-09 12:00")
    kept = pcaps.filter_pcap_events(data)
    assert kept.index.min() == pd.Timestamp("2024-01-06")


def test_the_window_is_widened_by_min_periods_soundings(pcap_jan_1_to_5):
    pcaps.get_pcap_events(("2024-01-03", "2024-01-04"), min_periods=5)
    assert pcap_jan_1_to_5 == [
        (pd.Timestamp("2023-12-31 12:00"), pd.Timestamp("2024-01-06 12:00"))
    ]


def test_an_open_end_stays_open_and_tz_aware_times_widen(pcap_jan_1_to_5):
    pcaps.get_pcap_events((None, "2024-01-04"))
    pcaps.get_pcap_events(("2024-01-03", None))
    pcaps.get_pcap_events((pd.Timestamp("2024-01-03", tz="UTC"), None))
    assert pcap_jan_1_to_5 == [
        (None, pd.Timestamp("2024-01-05 12:00")),
        (pd.Timestamp("2024-01-01 12:00"), None),
        (pd.Timestamp("2024-01-01 12:00", tz="UTC"), None),
    ]


def test_data_at_the_ends_of_the_record_is_dropped(monkeypatch):
    # The PCAP is the whole record: the widened window reaches past both its ends
    record = pd.Series(
        6.0, index=pd.date_range("2024-01-01", "2024-01-05 12:00", freq="12h")
    )
    _stub_soundings(monkeypatch, record)
    assert pcaps.filter_pcap_events(_hourly("2024-01-01", "2024-01-01 12:00")).empty
    assert pcaps.filter_pcap_events(_hourly("2024-01-05", "2024-01-05 23:00")).empty


def test_a_cached_pcap_is_found_without_reading_soundings(pcap_jan_1_to_5, curated_csv):
    # With the events cache the window is not widened: the cache holds every event
    # and no sounding is read
    curated_csv.write_text("start,end\n2024-01-01 00:00:00,2024-01-05 23:59:59\n")
    data = _hourly("2024-01-03", "2024-01-03 23:00")
    assert pcaps.filter_pcap_events(data).empty
    assert pcap_jan_1_to_5 == []


def test_vhd_integrates_to_the_slv_height_as_lair_did_by_default(monkeypatch):
    height = np.arange(1289.0, 3300.0, 10.0)
    temperature = np.vstack(
        [-5 - 2.0 * (height - 1289) / 1000, 0 - 6.5 * (height - 1289) / 1000]
    )
    pressure = np.tile(870 * np.exp(-(height - 1289) / 8000), (2, 1))
    soundings = xr.Dataset(
        {
            "temperature": (("time", "height"), temperature),
            "pressure": (("time", "height"), pressure),
        },
        coords={
            "time": pd.to_datetime(["2024-01-15 00:00", "2024-01-15 12:00"]),
            "height": height,
        },
        attrs={"elevation": 1289.0, "interpolation_interval": 10},
    )
    monkeypatch.setattr(pcaps, "get_soundings", lambda **kwargs: soundings)
    seen = []
    monkeypatch.setattr(
        pcaps.lair.pcaps, "determine_pcap_events", lambda vhd, **kw: seen.append(vhd)
    )
    pcaps._determine_pcap_events((None, None), 1.0, 2)
    assert pcaps.INTEGRATION_HEIGHT == 2200
    pd.testing.assert_series_equal(
        seen[0], pcaps.lair.pcaps.valleyheatdeficit(soundings, integration_height=2200)
    )
