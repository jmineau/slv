"""Tests for slv.measurements.mobile.wyoming."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest

from slv.measurements.mobile.wyoming import (
    calculate_enhancements,
    enhanced_R_and_ratio,
    merge_aeris_met,
    plot_windbarbs,
    read_aeris,
    read_met,
    wyoming_map,
)


def test_enhancement_baseline_window_is_in_hours():
    idx = pd.date_range(
        "2024-08-05 12:00", periods=4 * 3600, freq="s", tz="America/Denver"
    )
    ch4 = np.full(len(idx), 2000.0)
    ch4[7200:7260] += 500.0  # a one-minute plume
    data = pd.DataFrame({"CH4_ppb": ch4, "C2H6_ppb": 5.0}, index=idx)
    out = calculate_enhancements(data.copy())
    assert out.CH4_ex.iloc[7230] > 400 and abs(out.CH4_ex.iloc[0]) < 1
    # a bare number is hours, the same as the default "1h"
    same = calculate_enhancements(data.copy(), window=1)
    pd.testing.assert_series_equal(same.CH4_ex, out.CH4_ex)


def test_read_aeris_converts_ch4_to_ppb(tmp_path):
    path = tmp_path / "aeris.csv"
    path.write_text(
        "Time Stamp,CH4 (ppm),C2H6 (ppb),R,C2/C1,H2O (ppm)\n"
        "08/05/2024 18:00:01.500,2.001,5.0,0.9,0.05,9000\n"
        "not a time,2.5,5.0,0.9,0.05,9000\n"
        "08/05/2024 18:00:00.500,2.000,4.0,0.8,0.04,9000\n"
    )
    aeris = read_aeris(path)
    assert list(aeris.columns) == ["CH4_ppb", "C2H6_ppb", "R", "C2/C1"]
    assert aeris.index.is_monotonic_increasing and len(aeris) == 2  # bad time dropped
    np.testing.assert_allclose(aeris["CH4_ppb"], [2000.0, 2001.0])
    assert aeris.index[0] == pd.Timestamp("2024-08-05 18:00:00.500")


MET_COLUMNS = 25  # as in the vehicle met files


def _met_row(hhmmss, lat, lon, speed_kts, direction):
    row = ["0"] * MET_COLUMNS
    row[1:5] = [hhmmss, "2024", "8", "5"]
    row[5], row[6], row[8] = str(lat), str(lon), "1300"
    row[20], row[22] = str(direction), str(speed_kts)  # GPS-corrected true dir, kts
    row[24] = "12.5"  # vehicle speed
    return ",".join(row)


def test_read_met_parses_time_and_renames(tmp_path):
    path = tmp_path / "met.csv"
    path.write_text(
        "logger line 1\nlogger line 2\nlogger line 3\nheader\n"
        + _met_row("180002", 40.72, -111.88, 10, 90)
        + "\n"
        + _met_row("180000", 40.70, -111.90, 10, 90)
        + "\n"
    )
    met = read_met(path)
    assert (
        met.index.tolist()
        == pd.to_datetime(["2024-08-05 18:00:00", "2024-08-05 18:00:02"]).tolist()
    )
    assert met.latitude.tolist() == [40.70, 40.72]
    assert met["GPSCorWindSpeed (kts)"].tolist() == [10, 10]
    assert (met.filename == path).all()


def test_merge_interpolates_times_from_both_readers(tmp_path):
    aeris_file = tmp_path / "aeris.csv"
    aeris_file.write_text(
        "Time Stamp,CH4 (ppm),C2H6 (ppb),R,C2/C1\n"
        "08/05/2024 18:00:00.050,2.0,4.0,0.8,0.04\n"
        "08/05/2024 18:00:01.500,2.1,5.0,0.9,0.05\n"
    )
    met_file = tmp_path / "met.csv"
    met_file.write_text(
        "header\n" * 4
        + _met_row("180000", 40.70, -111.90, 0, 90)
        + "\n"
        + _met_row("180002", 40.74, -111.86, 20, 90)
        + "\n"
    )

    aeris = read_aeris(aeris_file)
    data = merge_aeris_met(aeris, read_met(met_file))

    pd.testing.assert_index_equal(data.index, aeris.index)
    np.testing.assert_allclose(data.latitude, [40.701, 40.73])
    np.testing.assert_allclose(data.wind_speed, [0.5, 15.0])


def test_merge_interpolates_met_to_aeris_times():
    met_t = pd.to_datetime(["2024-08-05 18:00:00", "2024-08-05 18:00:10"])
    met = pd.DataFrame(
        {
            "latitude": [40.70, 40.80],
            "longitude": [-111.90, -111.80],
            "Altitude (m)": [1300.0, 1310.0],
            "GPSCorWindSpeed (kts)": [10.0, 10.0],
            "GPSCorWindDirTrue (deg)": [90.0, 90.0],
            "VehicleSpeed": [0.0, 20.0],
        },
        index=met_t,
    )
    aeris = pd.DataFrame(
        {"CH4_ppb": [2000.0], "C2H6_ppb": [5.0]},
        index=pd.to_datetime(["2024-08-05 18:00:05"]),
    )
    data = merge_aeris_met(aeris, met)
    row = data.iloc[0]
    assert row.latitude == pytest.approx(40.75) and row.vehicle_speed == 10.0
    assert row.wind_direction == pytest.approx(90.0)
    assert data.index[0].hour == 18  # still UTC
    assert data.crs.to_epsg() == 4326 and data.geometry.iloc[0].x == pytest.approx(
        -111.85
    )


def _drive_over(start, end, met_end):
    """An Aeris record from ``start`` to ``end`` and a met record that stops at ``met_end``."""
    aeris_t = pd.date_range(start, end, freq="1s", name="Time_UTC")
    rng = np.random.default_rng(0)
    aeris = pd.DataFrame(
        {
            "CH4_ppb": 2000 + rng.normal(0, 5, len(aeris_t)),
            "C2H6_ppb": 2 + rng.normal(0, 0.1, len(aeris_t)),
            "R": 0.0,
            "C2/C1": 0.0,
        },
        index=aeris_t,
    )
    met_t = aeris_t[aeris_t <= met_end][::10]
    met = pd.DataFrame(
        {
            "latitude": np.linspace(41.3, 41.4, len(met_t)),
            "longitude": -105.6,
            "Altitude (m)": 2200.0,
            "GPSCorWindSpeed (kts)": 5.0,
            "GPSCorWindDirTrue (deg)": 270.0,
            "VehicleSpeed": 10.0,
        },
        index=met_t,
    )
    return aeris, met


def test_merge_stays_in_utc_through_the_fall_back():
    # 2025-11-02 08:00 UTC is when Denver's clocks go back; local time repeats an hour.
    aeris, met = _drive_over("2025-11-02 07:30", "2025-11-02 08:30", "2025-11-02 08:30")
    data = merge_aeris_met(aeris, met)
    assert data.index.equals(aeris.index)
    assert data.index.is_monotonic_increasing and data.index.is_unique
    enhanced_R_and_ratio(calculate_enhancements(data))  # needs a monotonic index


def test_merge_leaves_rows_outside_the_met_record_empty():
    aeris, met = _drive_over("2025-11-02 07:30", "2025-11-02 08:30", "2025-11-02 08:00")
    data = merge_aeris_met(aeris, met)
    after = data[data.index > met.index[-1]]
    assert len(after) > 0
    cols = ["latitude", "longitude", "altitude", "wind_speed", "vehicle_speed"]
    assert after[cols + ["wind_direction"]].isna().all().all()
    assert after.geometry.x.isna().all() and after.geometry.y.isna().all()
    assert data.loc[: met.index[-1], cols].notna().all().all()


def test_merge_does_not_modify_met():
    aeris, met = _drive_over("2025-11-02 07:30", "2025-11-02 07:40", "2025-11-02 07:40")
    before = met.copy()
    merge_aeris_met(aeris, met)
    pd.testing.assert_frame_equal(met, before)


def test_enhanced_ratio_of_a_single_source():
    idx = pd.date_range("2024-08-05 12:00", periods=120, freq="s")
    ch4_ex = np.sin(np.linspace(0, 6, 120)) + 2
    data = pd.DataFrame(
        {"CH4_ex": ch4_ex, "C2H6_ex": 0.05 * ch4_ex, "R": 0.3, "C2/C1": 0.1}, index=idx
    )
    out = enhanced_R_and_ratio(data)
    np.testing.assert_allclose(out["C2/C1"], 0.05)
    np.testing.assert_allclose(out["R"].iloc[30:], 1.0)
    assert (out["R_aeris"] == 0.3).all() and (out["C2C1_aeris"] == 0.1).all()


def _drive():
    import geopandas as gpd

    n = 50
    return gpd.GeoDataFrame(
        {
            "CH4_ex": np.linspace(0, 100, n),
            "wind_speed": 10.0,
            "wind_direction": 0.0,  # from the north
        },
        geometry=gpd.points_from_xy(np.linspace(-111.9, -111.8, n), np.full(n, 40.7)),
        crs="EPSG:4326",
    ).assign(longitude=lambda d: d.geometry.x, latitude=lambda d: d.geometry.y)


def test_plot_windbarbs_components():
    data = _drive()
    ax = plot_windbarbs(data, "wind_speed", "wind_direction")
    np.testing.assert_allclose(data["u"], 0.0, atol=1e-12)
    np.testing.assert_allclose(data["v"], -10.0)  # blowing toward the south
    assert len(ax.collections[0].get_offsets()) == len(data)


def test_wyoming_map_colours_the_drive_and_thins_the_barbs():
    ax = wyoming_map(
        _drive(),
        "CH4_ex",
        extent=(-111.95, -111.75, 40.65, 40.75),
        windskip=10,
        title="drive",
    )
    assert ax.get_title() == "drive"
    barbs = [c for c in ax.collections if type(c).__name__ == "Barbs"]
    assert len(barbs) == 1 and len(barbs[0].get_offsets()) == 5


def test_wyoming_map_adds_the_tiles_at_its_zoom(monkeypatch):
    from types import SimpleNamespace

    import cartopy.crs as ccrs
    from cartopy.mpl.geoaxes import GeoAxes

    calls = []
    monkeypatch.setattr(GeoAxes, "add_image", lambda self, *a: calls.append(a))
    tiler = SimpleNamespace(crs=ccrs.PlateCarree())
    wyoming_map(_drive(), "CH4_ex", tiler=tiler, plot_winds=False)
    wyoming_map(_drive(), "CH4_ex", tiler=tiler, zoom=9, plot_winds=False)
    assert [zoom for _, zoom in calls] == [12, 9]
