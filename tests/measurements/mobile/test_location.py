"""Tests for slv.measurements.mobile.location (synthetic per-minute features)."""

import numpy as np
import pandas as pd
import pytest

from slv.measurements.mobile.location import (
    STATES,
    classify_location,
    load_depot_footprint,
    state_intervals,
)


def _feat(n, **cols):
    idx = pd.date_range("2025-03-01", periods=n, freq="1min")
    base = {
        "n_gps": 12,
        "x": 422300.0,
        "y": 4508300.0,
        "scatter": 0.1,
        "speed": 0.0,
        "speed_max": 0.0,
        "speed_est": 0.0,
        "d_track": 200.0,
        "d_yard": 0.0,
        "in_yard": 1.0,
        "in_depot": False,
        "nsat": 10.0,
    }
    base.update(cols)
    return pd.DataFrame(
        {k: (v if np.ndim(v) else [v] * n) for k, v in base.items()}, index=idx
    )


def test_packaged_footprints_and_yards():
    from slv.measurements.mobile.location import load_storage_polygons

    fp = load_depot_footprint()
    assert sorted(fp.name) == ["JRRSC", "MRSC"]
    j = fp[fp.name == "JRRSC"].total_bounds
    assert -111.93 < j[0] < j[2] < -111.91 and 40.72 < j[1] < j[3] < 40.73
    m = fp[fp.name == "MRSC"].total_bounds
    assert -111.91 < m[0] < m[2] < -111.90 and 40.62 < m[1] < m[3] < 40.64
    yards = load_storage_polygons(meters=True)
    assert sorted(yards.name) == ["JRRSC", "MRSC"]
    # each shed footprint lies (almost) inside its yard polygon
    fpm = load_depot_footprint(meters=True)
    for site in ("JRRSC", "MRSC"):
        shed = fpm[fpm.name == site].geometry.iloc[0]
        yard = yards[yards.name == site].geometry.iloc[0]
        assert shed.intersection(yard).area / shed.area > 0.8


def test_depot_vs_yard_from_scatter():
    n = 120
    scatter = np.r_[np.full(60, 0.1), np.full(60, 6.0)]
    f = _feat(n, scatter=scatter)
    st = classify_location(f)
    assert (st.state.iloc[:50] == "yard").all()
    assert (st.state.iloc[70:] == "depot").all()
    assert not st.indoor.iloc[:50].any() and st.indoor.iloc[70:].all()
    assert st.state.cat.categories.tolist() == list(STATES)


def test_low_satellite_count_alone_is_not_depot():
    # a failing receiver reports few satellites anywhere: a clean fix is still outdoors
    st = classify_location(_feat(60, nsat=5.0))
    assert (st.state == "yard").all()
    assert not st.degraded.any()
    # and the count does not stop a scattered fix being depot
    assert (classify_location(_feat(60, scatter=6.0, nsat=12.0)).state == "depot").all()


def test_single_minute_flip_is_smoothed_out():
    f = _feat(60)
    f.loc[f.index[30], "scatter"] = 8.0
    st = classify_location(f)
    assert st.degraded.iloc[30] and not st.degraded_smooth.iloc[30]
    assert (st.state == "yard").all()


def test_line_pass_route_stopped_and_unknown():
    f = _feat(
        6,
        speed_max=[0.0, 12.0, 12.0, 12.0, 0.0, 0.0],
        speed_est=[0.0, 12.0, 12.0, 12.0, 0.0, 0.0],
        d_track=[200.0, 10.0, 200.0, 5.0, 5.0, 5.0],
        d_yard=[0.0, 0.0, 0.0, 3000.0, 3000.0, 3000.0],
        n_gps=[12, 12, 12, 12, 12, 0],
    )
    st = classify_location(f, smooth_min=1)
    assert st.state.tolist() == ["yard", "line", "yard", "route", "stopped", "unknown"]
    assert st.indoor.tolist() == [False, False, False, False, False, pd.NA]


def test_footprint_marks_frozen_fix_as_depot():
    f = _feat(20, in_depot=True)
    assert (classify_location(f).state == "yard").all()  # off by default
    assert (classify_location(f, use_footprint=True).state == "depot").all()


def test_powered_flag():
    f = _feat(3, volt_min=[13.9, 11.0, 13.0])
    assert classify_location(f).powered.tolist() == [True, False, True]


def test_state_intervals_runs_and_min_length():
    f = _feat(30, scatter=np.r_[np.full(10, 0.1), np.full(20, 6.0)])
    st = classify_location(f, smooth_min=1)
    iv = state_intervals(st)
    assert iv.state.tolist() == ["yard", "depot"] and iv.minutes.tolist() == [10, 20]
    assert iv.start.iloc[1] == f.index[10] and iv.end.iloc[1] == f.index[-1]
    assert state_intervals(st, min_minutes=15).state.tolist() == ["depot"]


def test_label_observations_floors_to_minute():
    from slv.measurements.mobile.location import label_observations

    f = _feat(3, scatter=[0.1, 6.0, 6.0])
    st = classify_location(f, smooth_min=1)
    obs = pd.DataFrame(
        {
            "Time_UTC": [
                f.index[0] + pd.Timedelta("20s"),
                f.index[2] + pd.Timedelta("59s"),
                f.index[2] + pd.Timedelta("5min"),
            ],
            "CH4": [2.0, 2.1, 2.2],
        }
    )
    lab = label_observations(obs, st)
    assert lab.tolist()[:2] == ["yard", "depot"] and pd.isna(lab.iloc[2])


def test_speed_est_fallback_when_no_speed_recorded():
    # no recorded speed: minutes 1-2 move 500 m/min (speed_est ~4 m/s), rest still
    n = 6
    x = np.array([0.0, 0.0, 500.0, 1000.0, 1000.0, 1000.0]) + 422300.0
    est = np.hypot(np.r_[np.nan, x[2:] - x[:-2], np.nan], 0) / 120
    f = _feat(n, x=x, speed_max=np.nan, speed_est=est, d_track=300.0)
    st = classify_location(f, smooth_min=1)
    assert st.state.tolist()[1:4] == ["yard", "yard", "yard"]  # moving in yard -> yard
    f["d_track"] = 10.0
    st = classify_location(f, smooth_min=1)
    assert st.state.tolist() == ["yard", "line", "line", "line", "yard", "yard"]
    # a recorded speed wins over the estimate
    f["speed_max"] = 0.0
    assert (classify_location(f, smooth_min=1).state == "yard").all()


def _use_stand_in_track(monkeypatch):
    """A track through the test fixes, instead of UTA_TRAX.geojson from group data."""
    import geopandas as gpd
    from shapely import LineString

    import slv.measurements.mobile.location as location

    track = gpd.GeoDataFrame(
        geometry=[LineString([(-111.921, 40.7234), (-111.917, 40.7237)])],
        crs="EPSG:4326",
    )
    monkeypatch.setattr(
        location, "load_trax_lines", lambda meters=False: track.to_crs("EPSG:32612")
    )


def test_location_features_without_speed_column(monkeypatch):
    from slv.measurements.mobile.location import location_features

    # A stand-in track through the fixes (the yard polygons are packaged).
    _use_stand_in_track(monkeypatch)

    idx = pd.date_range("2025-03-01", periods=180, freq="1s")
    gps = pd.DataFrame(
        {
            "Latitude_deg": np.linspace(40.7235, 40.7236, 180),
            "Longitude_deg": np.linspace(-111.92, -111.918, 180),
        },
        index=idx,
    )
    f = location_features(gps)
    assert f.yard_name.tolist() == ["JRRSC"] * 3
    # the first and last minutes have one neighbor each: one-sided over 60 s
    assert len(f) == 3 and f.speed_max.isna().all() and f.speed_est.notna().all()
    assert (f.speed_est > 0.5).all()


# shapely warns on the distance of the empty minute's NaN median
@pytest.mark.filterwarnings(
    "ignore:invalid value encountered in distance:RuntimeWarning"
)
def test_speed_est_beside_a_minute_with_no_fixes(monkeypatch):
    # #274: a moving minute next to a GPS gap was stationary (NaN speed_est)
    from pyproj import Transformer

    from slv.measurements.mobile.location import location_features

    _use_stand_in_track(monkeypatch)
    to_ll = Transformer.from_crs("EPSG:32612", "EPSG:4326", always_xy=True)
    idx = pd.date_range("2025-03-01", periods=5 * 60, freq="1s")
    lon, lat = to_ll.transform(
        422_000 + 5.0 * np.arange(len(idx)), np.full(len(idx), 4_508_000.0)
    )
    gps = pd.DataFrame({"Latitude_deg": lat, "Longitude_deg": lon}, index=idx)
    gps = gps[gps.index.floor("min") != pd.Timestamp("2025-03-01 00:02")]
    f = location_features(gps)
    assert f.n_gps.tolist() == [60, 60, 0, 60, 60]
    assert f.speed_est.round(6).tolist()[:2] == [5.0, 5.0]
    assert f.speed_est.round(6).tolist()[3:] == [5.0, 5.0]


def test_location_features_from_a_logger_without_roof_sensor(monkeypatch):
    # #66: trx02's logger had battery voltage but no roof T/RH in Nov-Dec 2018
    from slv.measurements.mobile.location import location_features

    _use_stand_in_track(monkeypatch)
    idx = pd.date_range("2018-11-20", periods=180, freq="1s")
    gps = pd.DataFrame(
        {
            "Latitude_deg": np.linspace(40.7235, 40.7236, 180),
            "Longitude_deg": np.linspace(-111.92, -111.918, 180),
            "Battery_Voltage_V": 13.5,
            "Logger_T_C": 5.0,
        },
        index=idx,
    )
    f = location_features(gps, cr1000=gps)
    assert f.volt_min.tolist() == [13.5] * 3
    assert "amb_T" not in f.columns and "amb_RH" not in f.columns

    # with the sensor, both are there
    roof = gps.assign(Ambient_T_C=2.0, Ambient_RH_pct=60.0)
    f = location_features(roof, cr1000=roof)
    assert f.amb_T.tolist() == [2.0] * 3 and f.amb_RH.tolist() == [60.0] * 3


def test_distance_over_threads_is_the_serial_distance():
    import geopandas as gpd
    import shapely

    from slv.measurements.mobile.location import _distance

    rng = np.random.default_rng(0)
    pts = gpd.GeoSeries(
        gpd.points_from_xy(rng.uniform(0, 100, 500), rng.uniform(0, 100, 500))
    )
    line = shapely.union_all(
        [
            shapely.LineString([(0, 0), (100, 60)]),
            shapely.LineString([(0, 90), (100, 10)]),
        ]
    )
    box = shapely.box(20, 20, 40, 40)
    for geom in (line, box):
        want = pts.distance(geom).to_numpy()
        for n in (1, 2, 7, -1):
            assert np.array_equal(_distance(pts, geom, n), want)
    # fewer points than threads, and none
    assert np.array_equal(
        _distance(pts[:3], line, 8), pts[:3].distance(line).to_numpy()
    )
    assert len(_distance(pts[:0], line, 4)) == 0


def test_location_features_are_the_same_on_any_number_of_threads(monkeypatch):
    from slv.measurements.mobile.location import location_features

    _use_stand_in_track(monkeypatch)
    rng = np.random.default_rng(1)
    idx = pd.date_range("2025-03-01", periods=900, freq="1s")
    gps = pd.DataFrame(
        {
            "Latitude_deg": 40.7235 + rng.normal(0, 3e-4, 900),
            "Longitude_deg": np.linspace(-111.922, -111.916, 900),
            "Speed_m_s": rng.uniform(0, 15, 900),
        },
        index=idx,
    )
    one = location_features(gps)
    pd.testing.assert_frame_equal(location_features(gps, workers=3), one)
    assert one.d_track.nunique() > 3 and one.d_yard.nunique() > 3


def test_untrusted_positions_are_unknown():
    # near the yard but neither on the line nor inside the buffer -> unknown (ejecta);
    # far from the yard and > 100 m off any track -> unknown; on-track stop stays stopped
    f = _feat(
        4,
        d_yard=[120.0, 120.0, 3000.0, 3000.0],
        d_track=[150.0, 10.0, 130.0, 5.0],
        speed_max=[0.0, 12.0, 0.0, 0.0],
        speed_est=[0.0, 12.0, 0.0, 0.0],
    )
    st = classify_location(f, smooth_min=1)
    assert st.state.tolist() == ["unknown", "line", "unknown", "stopped"]
    # inside the yard buffer the track distance is irrelevant (yard tracks are unmapped)
    f = _feat(2, d_yard=0.0, d_track=250.0)
    assert (classify_location(f, smooth_min=1).state == "yard").all()


def test_multipath_speed_in_the_shed_is_not_moving():
    # inside the shed the receiver reports 2-15 m/s while the minute medians stay put:
    # a speed alone does not make a minute moving, so these are depot, not yard or line
    n = 40
    f = _feat(
        n, scatter=8.0, nsat=5.0, speed_max=np.tile([3.0, 9.0], n // 2), speed_est=0.2
    )
    assert (classify_location(f).state == "depot").all()
    # the same with the median on a track by the yard: depot, not a pass-by (line)
    f["d_track"] = 20.0
    assert (classify_location(f).state == "depot").all()
    # a real move: the position moves as well
    f["speed_est"] = 8.0
    assert (classify_location(f).state == "line").all()


def test_scattered_ejecta_by_the_yard_are_depot():
    # medians thrown 30-300 m out of the yard by shed multipath, off the line or on it
    f = _feat(
        6,
        d_yard=120.0,
        d_track=[150.0, 150.0, 150.0, 20.0, 20.0, 150.0],
        scatter=[15.0, 0.2, 15.0, 15.0, 0.2, 15.0],
        nsat=[4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
        speed_max=[3.0, 0.0, 12.0, 3.0, 0.0, 3.0],
        speed_est=[0.1, 0.0, 12.0, 0.1, 0.0, 0.1],
    )
    f.loc[f.index[5], "d_yard"] = 3000.0  # far from any yard: GPS junk, not the shed
    st = classify_location(f, smooth_min=1)
    assert st.state.tolist() == [
        "depot",
        "unknown",
        "unknown",
        "depot",
        "stopped",
        "unknown",
    ]


def test_location_features_keep_voltage_where_lin_fills_the_position(monkeypatch):
    # #290: a horel logger with its GPS down, a lin GPS on the same seconds
    from slv.measurements.mobile import gps as gps_module
    from slv.measurements.mobile.gps import HOREL_POST_PILOT, read_trax_gps
    from slv.measurements.mobile.location import location_features

    _use_stand_in_track(monkeypatch)
    t0 = HOREL_POST_PILOT + pd.Timedelta("1D")
    horel = pd.DataFrame(
        {
            "Latitude_deg": np.nan,
            "Longitude_deg": np.nan,
            "Battery_Voltage_V": 13.4,
            "Ambient_T_C": 2.0,
            "Ambient_RH_pct": 60.0,
        },
        index=pd.date_range(t0, periods=36, freq="5s", name="Time_UTC"),
    )
    lin = pd.DataFrame(
        {"Latitude_deg": 40.7235, "Longitude_deg": -111.92},
        index=pd.date_range(t0, periods=180, freq="1s", name="Time_UTC"),
    )
    monkeypatch.setattr(gps_module, "read_horel_cr1000", lambda *a, **k: horel)
    monkeypatch.setattr(gps_module, "read_lin_gps", lambda *a, **k: lin)
    gps = read_trax_gps((t0, t0 + pd.Timedelta("3min")))
    f = location_features(gps, cr1000=gps)
    assert f.n_gps.tolist() == [60] * 3
    assert f.volt.tolist() == [13.4] * 3 and f.volt_min.tolist() == [13.4] * 3
    assert f.amb_T.tolist() == [2.0] * 3 and f.amb_RH.tolist() == [60.0] * 3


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
    with pytest.raises(ValueError, match="Unknown location 'outdoors'.*on_track"):
        filter_location(df, "outdoors")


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


@pytest.mark.parametrize(("kwargs", "expected"), [({}, 1), ({"workers": 3}, 3)])
def test_label_trax_location_reads_the_gps_on_workers(monkeypatch, kwargs, expected):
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
    assert seen["workers"] == expected and seen["site"] == "trx02"
    assert out.state.tolist() == ["unknown"]
