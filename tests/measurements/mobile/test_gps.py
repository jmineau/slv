"""Tests for the TRAX GPS readers and the GPS merge, with uataq reads stubbed."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import uataq
from shapely.geometry import LineString, box

from slv.measurements.mobile import gps
from slv.measurements.mobile.gps import HOREL_POST_PILOT
from slv.measurements.mobile.network import UTM12


def _raise_reader_error(*args, **kwargs):
    raise uataq.errors.ReaderError("no files")


def _frame(times, **columns):
    return pd.DataFrame(columns, index=pd.DatetimeIndex(times, name="Time_UTC"))


# --------------------------------------------------------------------------- lin


def test_read_lin_gps_renames_drops_flags_and_sorts(monkeypatch):
    raw = _frame(
        ["2016-01-01 00:00:02", "2016-01-01 00:00:00", "2016-01-01 00:00:01"],
        Latitude_deg=[40.2, 40.0, 40.1],
        N_Satellites=pd.array(["9", "7", "8"], dtype="string[pyarrow]"),
        Speed_m_s=pd.array([None] * 3, dtype="string[pyarrow]"),  # GPGGA era
        QAQC_Flag=[0, 20, -21],  # -21 bad fix quality: dropped; 20 storage box: kept
    )
    seen = {}

    def fake_read(site, **kwargs):
        seen.update(site=site, **kwargs)
        return {"gps": raw}

    monkeypatch.setattr(uataq, "read_data", fake_read)
    out = gps.read_lin_gps(("2016-01-01", "2016-01-02"), site="trx02")

    assert seen["site"] == "trx02" and seen["lvl"] == "qaqc"
    assert out.index.name == "Time_UTC" and out.index.is_monotonic_increasing
    assert out.Latitude_deg.tolist() == [40.0, 40.2]
    assert "N_Satellites" not in out and out.N_Sat.tolist() == [7.0, 9.0]
    assert out.Speed_m_s.dtype == np.float64 and out.Speed_m_s.isna().all()


def test_read_lin_gps_passes_workers_to_uataq(monkeypatch):
    seen = []

    def fake_read(site, **kwargs):
        seen.append(kwargs["num_processes"])
        return {"gps": _frame(["2016-01-01 00:00:00"], Latitude_deg=[40.0])}

    monkeypatch.setattr(uataq, "read_data", fake_read)
    gps.read_lin_gps(("2016-01-01", "2016-01-02"))
    gps.read_lin_gps(("2016-01-01", "2016-01-02"), workers=4)
    gps.read_lin_gps(("2016-01-01", "2016-01-02"), workers="max")
    assert seen == [1, 4, "max"]


def test_read_lin_gps_without_files_is_empty(monkeypatch):
    monkeypatch.setattr(uataq, "read_data", _raise_reader_error)
    assert gps.read_lin_gps(("2016-01-01", "2016-01-02")).empty


# --------------------------------------------------------------------------- horel


def _lin_beside_a_horel_logger_without_gps(t0):
    """A horel logger writing every 5 s with its GPS down, and a lin GPS at 1 s."""
    horel = _frame(
        pd.date_range(t0, periods=12, freq="5s"),
        Latitude_deg=np.nan,
        Longitude_deg=np.nan,
        Battery_Voltage_V=13.4,
        Ambient_T_C=2.0,
        Ambient_RH_pct=60.0,
    )
    lin = _frame(
        pd.date_range(t0, periods=60, freq="1s"),
        Latitude_deg=40.76,
        Longitude_deg=-111.89,
    )
    return horel, lin


def test_read_trax_gps_fills_a_horel_row_without_position_from_lin(monkeypatch):
    t0 = HOREL_POST_PILOT + pd.Timedelta("1D")
    horel, lin = _lin_beside_a_horel_logger_without_gps(t0)
    monkeypatch.setattr(gps, "read_horel_cr1000", lambda *a, **k: horel)
    monkeypatch.setattr(gps, "read_lin_gps", lambda *a, **k: lin)
    out = gps.read_trax_gps((t0, t0 + pd.Timedelta("1min")))
    assert len(out) == 60
    assert (out["Latitude_deg"] == 40.76).all()
    # the horel row keeps its logger columns on a second lin also has
    shared = out.loc[horel.index]
    assert (shared["Battery_Voltage_V"] == 13.4).all()
    assert (shared["Ambient_T_C"] == 2.0).all() and (
        shared["Ambient_RH_pct"] == 60.0
    ).all()
    assert out["Battery_Voltage_V"].notna().sum() == len(horel)


def test_read_horel_cr1000_joins_gps_and_logger(monkeypatch):
    t = ["2020-01-01 00:00:05", "2020-01-01 00:00:00", "2020-01-01 00:00:05"]
    gps_raw = _frame(
        t, Latitude_deg=[40.1, 40.0, 40.1], N_Satellites=[9, 8, 9], Instrument_Time=t
    )
    cr1000 = _frame(t[1:2], Battery_Voltage_V=["12.6"])
    seen = {}

    def fake_read(site, **kwargs):
        seen.update(kwargs)
        return {"gps": gps_raw, "cr1000": cr1000}

    monkeypatch.setattr(uataq, "read_data", fake_read)
    out = gps.read_horel_cr1000(("2020-01-01", "2020-01-02"))

    assert seen["group"] == "horel" and seen["lvl"] == "raw"
    assert len(out) == 2 and out.index.is_monotonic_increasing  # duplicate dropped
    assert "Instrument_Time" not in out and out.N_Sat.tolist() == [8.0, 9.0]
    assert out.Battery_Voltage_V.iloc[0] == 12.6 and np.isnan(
        out.Battery_Voltage_V.iloc[1]
    )
    assert out.Speed_m_s.isna().all()  # the pilot logger has no speed: added as NaN


def test_read_horel_cr1000_passes_workers_to_uataq(monkeypatch):
    seen = []

    def fake_read(site, **kwargs):
        seen.append(kwargs["num_processes"])
        return {"gps": _frame(["2020-01-01 00:00:00"], Latitude_deg=[40.0])}

    monkeypatch.setattr(uataq, "read_data", fake_read)
    gps.read_horel_cr1000(("2020-01-01", "2020-01-02"))
    gps.read_horel_cr1000(("2020-01-01", "2020-01-02"), workers=4)
    gps.read_horel_cr1000(("2020-01-01", "2020-01-02"), workers="max")
    assert seen == [1, 4, "max"]


def test_read_horel_cr1000_moves_rows_onto_gps_time(monkeypatch):
    # The logger runs 10 s ahead; uataq gives each fix the receiver's time as GPS_Time_UTC
    logger = ["2020-01-01 00:00:10", "2020-01-01 00:00:15", "2020-01-01 00:00:20"]
    gps_time = pd.to_datetime(["2020-01-01 00:00:00", None, "2020-01-01 00:00:10"])
    gps_raw = _frame(logger, Latitude_deg=[40.0, np.nan, 40.1], GPS_Time_UTC=gps_time)
    cr1000 = _frame(["2020-01-01 00:00:25"], Battery_Voltage_V=[12.6])  # logger only
    monkeypatch.setattr(
        uataq, "read_data", lambda site, **kw: {"gps": gps_raw, "cr1000": cr1000}
    )
    out = gps.read_horel_cr1000(("2020-01-01", "2020-01-02"))

    expected = pd.to_datetime(
        ["2020-01-01 00:00:00", "2020-01-01 00:00:05", "2020-01-01 00:00:10",
         "2020-01-01 00:00:15"]
    )  # fmt: skip
    assert list(out.index) == list(expected) and out.index.name == "Time_UTC"
    assert "GPS_Time_UTC" not in out
    np.testing.assert_array_equal(out.Logger_Offset_s, [10.0, np.nan, 10.0, np.nan])
    assert out.Battery_Voltage_V.iloc[-1] == 12.6  # carried the nearest fix's offset


def test_read_horel_cr1000_without_gps_time_stays_on_logger_time(monkeypatch):
    gps_raw = _frame(["2020-01-01 00:00:10"], Latitude_deg=[40.0])
    monkeypatch.setattr(uataq, "read_data", lambda site, **kw: {"gps": gps_raw})
    out = gps.read_horel_cr1000(("2020-01-01", "2020-01-02"))
    assert list(out.index) == [pd.Timestamp("2020-01-01 00:00:10")]
    assert "Logger_Offset_s" not in out


def test_read_horel_cr1000_logger_only_and_empty(monkeypatch):
    cr1000 = _frame(["2020-01-01"], Battery_Voltage_V=[12.0])
    monkeypatch.setattr(uataq, "read_data", lambda site, **kw: {"cr1000": cr1000})
    assert gps.read_horel_cr1000(
        ("2020-01-01", "2020-01-02")
    ).Battery_Voltage_V.tolist() == [12.0]
    monkeypatch.setattr(uataq, "read_data", lambda site, **kw: {})
    assert gps.read_horel_cr1000(("2020-01-01", "2020-01-02")).empty
    monkeypatch.setattr(uataq, "read_data", _raise_reader_error)
    assert gps.read_horel_cr1000(("2020-01-01", "2020-01-02")).empty


# --------------------------------------------------------------------------- era switch


@pytest.fixture
def era_calls(monkeypatch):
    calls = []

    def reader(name):
        def read(time_range, site="trx01", workers=1):
            calls.append((name, *time_range))
            return _frame([time_range[0]], source=[name])

        return read

    monkeypatch.setattr(gps, "read_lin_gps", reader("lin"))
    monkeypatch.setattr(gps, "read_horel_cr1000", reader("horel"))
    return calls


def test_trax_gps_spanning_the_switch_reads_both(era_calls):
    start, end = pd.Timestamp("2018-11-01"), pd.Timestamp("2018-12-01")
    out = gps.read_trax_gps((start, end), fill_gaps=False)
    assert era_calls == [
        ("lin", start, HOREL_POST_PILOT),
        ("horel", HOREL_POST_PILOT, end),
    ]
    assert out.source.tolist() == ["lin", "horel"]


@pytest.mark.parametrize(
    ("time_range", "source"),
    [(("2017-01-01", "2017-02-01"), "lin"), (("2020-01-01", "2020-02-01"), "horel")],
)
def test_trax_gps_one_era(era_calls, time_range, source):
    gps.read_trax_gps(time_range, fill_gaps=False)
    assert [c[0] for c in era_calls] == [source]


def test_trax_gps_fills_horel_gaps_from_lin(monkeypatch):
    """The horel logger goes down for days; those minutes come from the lin GPS instead."""
    horel_t = pd.date_range("2025-01-01", periods=2, freq="min")
    lin_t = pd.date_range("2025-01-01", periods=4, freq="min")  # two extra minutes

    monkeypatch.setattr(
        gps,
        "read_horel_cr1000",
        lambda time_range, site="trx01", workers=1: _frame(
            horel_t, source=["horel"] * 2, Latitude_deg=[40.7, 40.7]
        ),
    )
    monkeypatch.setattr(
        gps,
        "read_lin_gps",
        lambda time_range, site="trx01", workers=1: _frame(lin_t, source=["lin"] * 4),
    )
    out = gps.read_trax_gps(("2025-01-01", "2025-01-02"))
    assert out.source.tolist() == ["horel", "horel", "lin", "lin"]
    # and without the fallback only the horel rows survive
    assert gps.read_trax_gps(
        ("2025-01-01", "2025-01-02"), fill_gaps=False
    ).source.tolist() == [
        "horel",
        "horel",
    ]


@pytest.mark.parametrize("workers", [1, 3, "max"])
def test_trax_gps_passes_workers_to_every_read(monkeypatch, workers):
    """The pilot-era lin read, the horel read and the lin gap-fill all get the same count."""
    seen = []

    def reader(name):
        def read(time_range, site="trx01", workers=1):
            seen.append((name, workers))
            return _frame([time_range[0]], source=[name])

        return read

    monkeypatch.setattr(gps, "read_lin_gps", reader("lin"))
    monkeypatch.setattr(gps, "read_horel_cr1000", reader("horel"))
    gps.read_trax_gps(("2018-11-01", "2018-12-01"), fill_gaps=True, workers=workers)
    # lin before the switch, horel after it, and the lin read that fills horel's gaps
    assert seen == [
        ("lin", workers),
        ("horel", workers),
        ("lin", workers),
    ]


def test_trax_gps_reads_on_one_process_by_default(monkeypatch):
    seen = []

    def read(time_range, site="trx01", workers=None):
        seen.append(workers)
        return _frame([time_range[0]], source=["x"])

    monkeypatch.setattr(gps, "read_lin_gps", read)
    monkeypatch.setattr(gps, "read_horel_cr1000", read)
    gps.read_trax_gps(("2018-11-01", "2018-12-01"))
    assert seen == [1, 1, 1]


# --------------------------------------------------------------------------- merge


X0, Y0 = 420000.0, 4508000.0


def _record_gps(seen):
    """A ``merge_gps`` stand-in that keeps the GPS it is given and returns the obs."""

    def merge(obs, gps_df, on):
        seen["gps"] = gps_df
        return obs.rename_axis("Time_UTC")  # merge_gps indexes by the GPS time

    return merge


def test_merge_with_gps_filters_before_merging(monkeypatch):
    # 10 fixes eastward along a track; #0 has an outlier altitude, #9 is 200 m off the
    # track, #4-#5 are inside the storage yard
    x = X0 + 100.0 * np.arange(10)
    y = np.full(10, Y0)
    y[9] += 200
    lon, lat = (
        gpd.GeoSeries(gpd.points_from_xy(x, y), crs=UTM12)
        .to_crs(4326)
        .pipe(lambda s: (s.x.to_numpy(), s.y.to_numpy()))
    )
    t = pd.date_range("2024-06-01 12:00", periods=10, freq="s")
    alt = np.full(10, 1300.0)
    alt[0] = 5000.0
    alt[1] = -100.0
    fixes = _frame(t, Pi_Time=t, Latitude_deg=lat, Longitude_deg=lon, Altitude_msl=alt)
    monkeypatch.setattr(uataq, "read_data", lambda site, **kw: {"gps": fixes})
    merged = {}

    def fake_merge(obs, gps_df, on):
        merged.update(obs=obs, gps=gps_df, on=on)
        return obs.rename_axis("Time_UTC")

    monkeypatch.setattr(uataq.sites.MobileSite, "merge_gps", staticmethod(fake_merge))
    routes = gpd.GeoDataFrame(
        geometry=[LineString([(X0, Y0), (X0 + 900, Y0)])], crs=UTM12
    )
    yard = gpd.GeoDataFrame(
        geometry=[box(X0 + 350, Y0 - 20, X0 + 550, Y0 + 20)], crs=UTM12
    )
    obs = pd.DataFrame({"Time_UTC": t, "CH4": 2.0})

    gps.merge_with_gps(
        "trx01", "UATAQ", obs, routes=routes, route_buffer=50, storage_polygon=yard
    )

    kept = merged["gps"].index.tolist()
    # #0 / #1 outside the plausible altitudes; #9 off track; #4, #5 in the yard
    assert kept == [t[i] for i in (2, 3, 6, 7, 8)]
    assert "geometry" not in merged["gps"]
    assert merged["on"] == "Pi_Time" and merged["obs"].index.name == "Pi_Time"


def test_altitude_range_keeps_mountains_and_missing_altitudes(monkeypatch):
    t = pd.date_range("2024-06-01 12:00", periods=6, freq="s")
    # valley floor, a canyon road, Guardsman Pass, no altitude, then two junk fixes
    alt = [1300.0, 2600.0, 2980.0, np.nan, 0.0, 12000.0]
    fixes = _frame(
        t, Pi_Time=t, Latitude_deg=40.6, Longitude_deg=-111.6, Altitude_msl=alt
    )
    monkeypatch.setattr(uataq, "read_data", lambda site, **kw: {"gps": fixes})
    seen = {}
    monkeypatch.setattr(
        uataq.sites.MobileSite, "merge_gps", staticmethod(_record_gps(seen))
    )
    obs = pd.DataFrame({"Time_UTC": t, "CH4": 2.0})
    no_filters = {"routes": False, "storage_polygon": False}

    gps.merge_with_gps("trx01", "UATAQ", obs, **no_filters)
    assert seen.pop("gps").index.tolist() == list(t[:4])

    gps.merge_with_gps("trx01", "UATAQ", obs, altitude_range=None, **no_filters)
    assert len(seen.pop("gps")) == 6


def test_constant_altitude_keeps_every_fix(monkeypatch):
    # the old 1st-99th percentile cut dropped every fix when the altitude never changed
    t = pd.date_range("2024-06-01 12:00", periods=5, freq="s")
    fixes = _frame(
        t, Pi_Time=t, Latitude_deg=40.6, Longitude_deg=-111.9, Altitude_msl=1300.0
    )
    monkeypatch.setattr(uataq, "read_data", lambda site, **kw: {"gps": fixes})
    seen = {}
    monkeypatch.setattr(
        uataq.sites.MobileSite, "merge_gps", staticmethod(_record_gps(seen))
    )
    obs = pd.DataFrame({"Time_UTC": t, "CH4": 2.0})
    gps.merge_with_gps("trx01", "UATAQ", obs, routes=False, storage_polygon=False)
    assert len(seen["gps"]) == 5


def test_horel_fallback_keeps_the_filters(monkeypatch):
    # #75: seven readings 1 s apart along a track (Pi clock = GPS time). The lin GPS has
    # #0-#1 on the track, #2-#3 in the yard, #4 on the track at 9000 m, and no fix for
    # #5 and #6. The horel logger has every position at 1300 m; #6's is in the yard.
    x = X0 + 100.0 * np.array([0, 1, 2, 3, 4, 5, 2.5])
    lon, lat = (
        gpd.GeoSeries(gpd.points_from_xy(x, np.full(7, Y0)), crs=UTM12)
        .to_crs(4326)
        .pipe(lambda s: (s.x.to_numpy(), s.y.to_numpy()))
    )
    t = pd.date_range("2024-06-01 12:00", periods=7, freq="s")
    alt = np.array([1300.0, 1300, 1300, 1300, 9000, np.nan, np.nan])
    fixes = _frame(
        t[:5],
        Pi_Time=t[:5],
        Latitude_deg=lat[:5],
        Longitude_deg=lon[:5],
        Altitude_msl=alt[:5],
    )
    horel = _frame(t, Latitude_deg=lat, Longitude_deg=lon, Altitude_msl=1300.0)
    monkeypatch.setattr(uataq, "read_data", lambda site, **kw: {"gps": fixes})
    monkeypatch.setattr(gps, "read_horel_cr1000", lambda time_range, site: horel)
    routes = gpd.GeoDataFrame(
        geometry=[LineString([(X0, Y0), (X0 + 900, Y0)])], crs=UTM12
    )
    yard = gpd.GeoDataFrame(
        geometry=[box(X0 + 150, Y0 - 20, X0 + 350, Y0 + 20)], crs=UTM12
    )
    obs = pd.DataFrame({"Time_UTC": t, "CH4": np.arange(7.0)})
    kw = {"routes": routes, "route_buffer": 50, "storage_polygon": yard}

    out = gps.merge_with_gps("trx01", "UATAQ", obs, **kw)
    no_fallback = gps.merge_with_gps("trx01", "UATAQ", obs, horel_fallback=False, **kw)

    # the yard and junk-altitude readings stay dropped; only #5, which no lin fix
    # covered and whose horel position is on the track, is filled
    assert out["CH4"].tolist() == [0.0, 1.0, 5.0]
    assert out["gps_source"].tolist() == ["lin", "lin", "horel"]
    assert no_fallback["CH4"].tolist() == [0.0, 1.0]


# --------------------------------------------------------------------------- repeated rows


def _lin_fixes(*pi_times):
    """Lin GPS fixes, one per GPS second from 11:59:59, logged at ``pi_times``."""
    t = pd.date_range("2024-01-01 11:59:59", periods=len(pi_times), freq="s")
    return _frame(
        t,
        Pi_Time=pd.to_datetime(list(pi_times)),
        Latitude_deg=[40.70, 40.71, 40.72][: len(pi_times)],
        Longitude_deg=-111.9,
        Altitude_msl=1300.0,
    )


def _merge(monkeypatch, fixes, pi_times, ch4, cal_source="pipeline"):
    monkeypatch.setattr(uataq, "read_data", lambda site, **kw: {"gps": fixes})
    obs = pd.DataFrame(
        {
            "Time_UTC": pd.to_datetime(list(pi_times)),
            "CH4_ppm": ch4,
            "cal_source": cal_source,
        }
    )
    return gps.merge_with_gps(
        "trx01",
        "UATAQ",
        obs,
        routes=False,
        storage_polygon=False,
        horel_fallback=False,
    )


def test_a_reading_located_by_two_fixes_in_one_second_comes_out_once(monkeypatch):
    # two fixes logged in Pi second 12:00:00 (uataq#93): the reading would come out
    # twice, at GPS 11:59:59 and 12:00:00; the first fix (also the nearest) is kept
    fixes = _lin_fixes("2024-01-01 12:00:00.02", "2024-01-01 12:00:00.98")
    out = _merge(monkeypatch, fixes, ["2024-01-01 12:00:00.10"], [1.985770])
    assert len(out) == 1
    assert out["Latitude_deg"].tolist() == [40.70]
    assert out["Time_UTC"].tolist() == [pd.Timestamp("2024-01-01 11:59:59")]


def test_equal_readings_in_consecutive_seconds_are_kept(monkeypatch):
    # two readings 1 s apart with the same CH4: real readings, each with its own fix
    fixes = _lin_fixes(
        "2024-01-01 12:00:00.50", "2024-01-01 12:00:01.50", "2024-01-01 12:00:02.50"
    )
    pi = ["2024-01-01 12:00:00.60", "2024-01-01 12:00:01.60", "2024-01-01 12:00:02.60"]
    out = _merge(monkeypatch, fixes, pi, [2.0, 2.0, 2.0])
    assert len(out) == 3
    assert out["Latitude_deg"].tolist() == [40.70, 40.71, 40.72]


def test_a_repeated_value_later_on_is_kept(monkeypatch):
    fixes = _lin_fixes(
        "2024-01-01 12:00:00.50", "2024-01-01 12:00:01.50", "2024-01-01 12:00:02.50"
    )
    pi = ["2024-01-01 12:00:00.60", "2024-01-01 12:00:01.60", "2024-01-01 12:00:02.60"]
    out = _merge(monkeypatch, fixes, pi, [2.0, 2.1, 2.0])
    assert out["CH4_ppm"].tolist() == [2.0, 2.1, 2.0]


def test_two_streams_with_one_value_in_one_second_are_both_kept(monkeypatch):
    fixes = _lin_fixes("2024-01-01 12:00:00.50")
    pi = ["2024-01-01 12:00:00.20", "2024-01-01 12:00:00.70"]
    out = _merge(monkeypatch, fixes, pi, [2.0, 2.0], ["pipeline", "manual_cal"])
    assert out["cal_source"].tolist() == ["pipeline", "manual_cal"]


def test_readings_in_one_gps_second_come_out_in_one_order(monkeypatch):
    # two readings located by the same fix share its GPS second (#88): whichever order
    # they come in, the merge returns them in the same order
    fixes = _lin_fixes("2024-01-01 12:00:00.50")
    pi = ["2024-01-01 12:00:00.20", "2024-01-01 12:00:00.70"]
    a = _merge(monkeypatch, fixes, pi, [2.1, 2.0]).reset_index(drop=True)
    b = _merge(monkeypatch, fixes, pi[::-1], [2.0, 2.1]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert a["CH4_ppm"].tolist() == [2.0, 2.1]


def test_sort_by_time_orders_tied_rows_by_what_is_in_them():
    t = pd.to_datetime(["2015-06-03 22:11:45", "2015-06-03 22:11:46"])
    df = pd.DataFrame(
        {
            "Time_UTC": t[[1, 1, 1, 0]],
            "Latitude_deg": [40.76, 40.75, 40.75, 40.74],
            "Longitude_deg": [-111.89, -111.88, -111.89, -111.88],
            "CH4_ppm": 2.0,
        }
    )
    rng = np.random.default_rng(0)
    for _ in range(5):
        shuffled = df.iloc[rng.permutation(len(df))]
        assert gps.sort_by_time(shuffled).index.tolist() == [3, 2, 1, 0]
    # strictly increasing times: returned as they are
    ordered = df.iloc[[3, 0]]
    assert gps.sort_by_time(ordered) is ordered


# --------------------------------------------------------------------------- no lin GPS


def test_load_concentrations_with_no_lin_gps_returns_no_rows_and_no_error(
    monkeypatch,
):
    # #70: a window with TRX01 readings, a horel record, and not one lin-GPS fix to
    # check the Pi clock with. The horel fallback fills nothing there (as it does for a
    # day with no lin GPS within three days of a checked one), and a reading with no
    # position is not returned: the table is empty, with its columns, and nothing raises
    from slv.measurements import load_concentrations

    t = pd.date_range("2024-01-01 12:00", periods=5, freq="s")
    lgr = pd.DataFrame(
        {"CH4d_ppm": 2.0, "ID_CH4": -10.0, "QAQC_Flag": 0},
        index=pd.DatetimeIndex(t, name="Time_UTC"),
    )
    no_fixes = pd.DataFrame(
        columns=["Latitude_deg", "Longitude_deg", "Altitude_msl", "Pi_Time"],
        index=pd.DatetimeIndex([], name="Time_UTC"),
    )

    def read_data(site, instruments, **kwargs):
        if instruments == "lgr_ugga":  # TRX01 had only its manual-cal analyzer then
            raise uataq.errors.ReaderError("no files")
        return {instruments: no_fixes if instruments == "gps" else lgr}

    horel = _frame(t, Latitude_deg=40.7, Longitude_deg=-111.9, Speed_m_s=10.0)
    monkeypatch.setattr(uataq, "read_data", read_data)
    monkeypatch.setattr(gps, "read_horel_cr1000", lambda *a, **kw: horel)

    with pytest.warns(UserWarning, match="Failed to load lgr_ugga for trx01"):
        out = load_concentrations(
            "CH4",
            sites=["trx01"],
            time_range=("2024-01-01", "2024-01-03"),
            mobile_kwargs={"routes": False, "storage_polygon": False},
        )
    assert out.empty
    assert {"Time_UTC", "site", "CH4", "latitude", "longitude"} <= set(out.columns)


def test_trax_gps_fills_minutes_where_horel_logged_without_a_position(monkeypatch):
    """The horel GPS down while its CR1000 logs: those minutes come from the lin GPS."""
    t = pd.date_range("2025-01-01", periods=2, freq="min")
    monkeypatch.setattr(
        gps,
        "read_horel_cr1000",
        lambda time_range, site="trx01", workers=1: _frame(
            t, Latitude_deg=[40.7, np.nan], Battery_Voltage_V=[12.6, 12.6]
        ),
    )
    monkeypatch.setattr(
        gps,
        "read_lin_gps",
        lambda time_range, site="trx01", workers=1: _frame(
            t + pd.Timedelta("5s"), Latitude_deg=[40.8, 40.8]
        ),
    )
    out = gps.read_trax_gps(("2025-01-01", "2025-01-02"))
    # the first minute is horel's; the second, which horel logged without a fix, is lin's
    assert out.Latitude_deg.dropna().tolist() == [40.7, 40.8]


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
