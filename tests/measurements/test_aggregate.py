"""Tests for aggregate_obs."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point

from slv.measurements.aggregate import aggregate_obs

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SITE_COORDS = {
    "A": (40.76, -111.89, 10.0),
    "B": (40.72, -111.83, 15.0),
}


def make_stationary(n_per_hour=30, hours=2, sites=("A", "B"), instrument="lgr_ugga"):
    """Build a minimal stationary observations DataFrame."""
    rows = []
    base = pd.Timestamp("2024-01-01")
    for site in sites:
        lat, lon, height = SITE_COORDS[site]
        for h in range(hours):
            for i in range(n_per_hour):
                rows.append(
                    {
                        "Time_UTC": base
                        + pd.Timedelta(hours=h)
                        + pd.Timedelta(seconds=i * (3600 // n_per_hour)),
                        "site": site,
                        "instrument": instrument,
                        "is_mobile": False,
                        "latitude": lat,
                        "longitude": lon,
                        "height": height,
                        "CH4": 1.9 + 0.01 * i,
                        "CO2": 400.0,
                    }
                )
    return pd.DataFrame(rows)


def make_mobile(n_per_bin=5, n_bins=3, instrument="lgr_ugga"):
    """Build a minimal mobile observations DataFrame with distinct spatial clusters."""
    rows = []
    rng = np.random.default_rng(0)
    base = pd.Timestamp("2024-01-01")
    lats = [40.72, 40.83, 40.94]
    lons = [-111.92, -111.83, -111.74]
    for b in range(n_bins):
        for i in range(n_per_bin):
            rows.append(
                {
                    "Time_UTC": base + pd.Timedelta(seconds=b * 60 + i * 10),
                    "site": "mobile",
                    "instrument": instrument,
                    "is_mobile": True,
                    "latitude": lats[b] + rng.uniform(-0.001, 0.001),
                    "longitude": lons[b] + rng.uniform(-0.001, 0.001),
                    "altitude_msl": 1300.0,
                    "height": 2.0,
                    "CH4": 1.9 + 0.01 * i,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Stationary: basic aggregation
# ---------------------------------------------------------------------------


class TestStationaryAggregation:
    def test_no_aggregation_returns_original(self):
        obs = make_stationary()
        result = aggregate_obs(obs.copy())
        assert len(result) == len(obs)

    def test_freq_groups_by_site_and_hour(self):
        obs = make_stationary(hours=3, sites=("A", "B"))
        result = aggregate_obs(obs.copy(), freq="h")
        # 2 sites × 3 hours
        assert len(result) == 6
        assert "Time_UTC" in result.columns
        assert "CH4" in result.columns

    def test_freq_mean_is_correct(self):
        obs = make_stationary(n_per_hour=10, hours=1, sites=("A",))
        result = aggregate_obs(obs.copy(), freq="h")
        assert result["CH4"].iloc[0] == pytest.approx(obs["CH4"].mean())

    def test_custom_func_median(self):
        obs = make_stationary(n_per_hour=10, hours=1, sites=("A",))
        result = aggregate_obs(obs.copy(), freq="h", func="median")
        assert result["CH4"].iloc[0] == pytest.approx(obs["CH4"].median())

    def test_numeric_cols_auto_detected(self):
        obs = make_stationary()
        result = aggregate_obs(obs.copy(), freq="h")
        assert "CH4" in result.columns
        assert "CO2" in result.columns

    def test_instrument_joined_after_aggregation(self):
        obs = make_stationary()
        result = aggregate_obs(obs.copy(), freq="h")
        assert "instrument" in result.columns
        assert result["instrument"].iloc[0] == "lgr_ugga"

    def test_location_columns_preserved_after_aggregation(self):
        obs = make_stationary(n_per_hour=10, hours=1, sites=("A", "B"))
        result = aggregate_obs(obs.copy(), freq="h")
        for site, (lat, lon, height) in SITE_COORDS.items():
            row = result[result["site"] == site].iloc[0]
            assert row["latitude"] == pytest.approx(lat)
            assert row["longitude"] == pytest.approx(lon)
            assert row["height"] == pytest.approx(height)

    def test_no_is_mobile_column_treated_as_stationary(self):
        obs = make_stationary().drop(columns=["is_mobile"])
        result = aggregate_obs(obs.copy(), freq="h")
        assert not result.empty


# ---------------------------------------------------------------------------
# Stationary: min_percent filtering
# ---------------------------------------------------------------------------


class TestStationaryMinFraction:
    def test_full_coverage_passes(self):
        # lgr_ugga has samples_per_hour=309; give it enough samples
        obs = make_stationary(
            n_per_hour=309, hours=1, sites=("A",), instrument="lgr_ugga"
        )
        result = aggregate_obs(obs.copy(), freq="h", stationary_min_fraction=0.5)
        assert len(result) == 1

    def test_sparse_group_filtered_out(self):
        # 1 sample out of 309 expected → well below any reasonable threshold
        obs = make_stationary(
            n_per_hour=1, hours=1, sites=("A",), instrument="lgr_ugga"
        )
        with pytest.raises(ValueError, match="No data to aggregate"):
            aggregate_obs(obs.copy(), freq="h", stationary_min_fraction=0.5)

    def test_mixed_coverage_filters_only_sparse(self):
        dense = make_stationary(
            n_per_hour=200, hours=1, sites=("A",), instrument="lgr_ugga"
        )
        sparse = make_stationary(
            n_per_hour=1, hours=1, sites=("B",), instrument="lgr_ugga"
        )
        obs = pd.concat([dense, sparse], ignore_index=True)
        result = aggregate_obs(obs.copy(), freq="h", stationary_min_fraction=0.5)
        assert list(result["site"]) == ["A"]

    def test_fallback_to_sample_rate_for_instrument_without_samples_per_hour(self):
        # picarro_g2401 has sample_rate='2s' but no samples_per_hour
        # At 2s rate, expected per hour = 1800; give it enough
        obs = make_stationary(
            n_per_hour=1000, hours=1, sites=("A",), instrument="picarro_g2401"
        )
        result = aggregate_obs(obs.copy(), freq="h", stationary_min_fraction=0.5)
        assert len(result) == 1

    def test_no_min_fraction_no_filtering(self):
        obs = make_stationary(n_per_hour=1, hours=1, sites=("A",))
        result = aggregate_obs(obs.copy(), freq="h")
        assert len(result) == 1


# ---------------------------------------------------------------------------
# Mobile: spatial aggregation
# ---------------------------------------------------------------------------


class TestMobileAggregation:
    def test_grid_aggregation_reduces_rows(self):
        obs = make_mobile(n_per_bin=10, n_bins=3)
        result = aggregate_obs(obs.copy(), mobile_grid_res=0.1)
        assert len(result) < len(obs)
        assert "latitude" in result.columns
        assert "longitude" in result.columns

    def test_nearest_point_aggregation(self):
        obs = make_mobile(n_per_bin=5, n_bins=3)
        points = gpd.GeoDataFrame(
            geometry=[Point(-111.9, 40.7), Point(-111.85, 40.8), Point(-111.8, 40.9)],
            crs="EPSG:4326",
        )
        result = aggregate_obs(obs.copy(), mobile_points=points)
        assert len(result) == 3
        assert "latitude" in result.columns
        assert "longitude" in result.columns

    def test_grid_plus_freq(self):
        obs = make_mobile(n_per_bin=5, n_bins=3)
        result = aggregate_obs(obs.copy(), mobile_grid_res=0.1, freq="h")
        assert "Time_UTC" in result.columns


# ---------------------------------------------------------------------------
# Mobile: min_count filtering
# ---------------------------------------------------------------------------


class TestMobileMinCount:
    def test_bins_below_min_count_removed(self):
        # bin 0: 10 samples, bins 1-2: 2 samples each
        rows = []
        base = pd.Timestamp("2024-01-01")
        for i in range(10):
            rows.append(
                {
                    "Time_UTC": base + pd.Timedelta(seconds=i),
                    "site": "m",
                    "instrument": "lgr_ugga",
                    "is_mobile": True,
                    "latitude": 40.70,
                    "longitude": -111.90,
                    "altitude_msl": 0.0,
                    "height": 2.0,
                    "CH4": 2.0,
                }
            )
        for b, (lat, lon) in enumerate([(40.80, -111.85), (40.90, -111.80)]):
            for i in range(2):
                rows.append(
                    {
                        "Time_UTC": base + pd.Timedelta(seconds=100 + b * 10 + i),
                        "site": "m",
                        "instrument": "lgr_ugga",
                        "is_mobile": True,
                        "latitude": lat,
                        "longitude": lon,
                        "altitude_msl": 0.0,
                        "height": 2.0,
                        "CH4": 2.0,
                    }
                )
        obs = pd.DataFrame(rows)
        result = aggregate_obs(obs, mobile_grid_res=0.1, mobile_min_count=5)
        assert len(result) == 1
        assert result["latitude"].iloc[0] == pytest.approx(40.7, abs=0.05)

    def test_no_min_count_keeps_all_bins(self):
        obs = make_mobile(n_per_bin=1, n_bins=3)
        result = aggregate_obs(obs.copy(), mobile_grid_res=0.1)
        assert len(result) == 3

    def test_all_bins_pass_min_count(self):
        obs = make_mobile(n_per_bin=10, n_bins=3)
        result = aggregate_obs(obs.copy(), mobile_grid_res=0.1, mobile_min_count=5)
        assert len(result) == 3


# ---------------------------------------------------------------------------
# Mixed stationary + mobile
# ---------------------------------------------------------------------------


class TestMixed:
    def test_stationary_and_mobile_both_returned(self):
        stationary = make_stationary(n_per_hour=10, hours=1, sites=("A",))
        mobile = make_mobile(n_per_bin=5, n_bins=2)
        obs = pd.concat([stationary, mobile], ignore_index=True)
        result = aggregate_obs(obs, freq="h", mobile_grid_res=0.1)
        assert not result.empty
        assert "CH4" in result.columns

    def test_empty_obs_raises(self):
        obs = pd.DataFrame(columns=["Time_UTC", "site", "is_mobile", "CH4"])
        with pytest.raises(ValueError, match="No data to aggregate"):
            aggregate_obs(obs)


# ---------------------------------------------------------------------------
# Time binning
# ---------------------------------------------------------------------------


def make_times(times, site="A"):
    """Stationary obs at the given times, CH4 counting up from 0."""
    lat, lon, height = SITE_COORDS[site]
    return pd.DataFrame(
        {
            "Time_UTC": pd.to_datetime(times),
            "site": site,
            "instrument": "lgr_ugga",
            "is_mobile": False,
            "latitude": lat,
            "longitude": lon,
            "height": height,
            "CH4": np.arange(len(times), dtype=float),
        }
    )


class TestTimeBinning:
    def test_multi_minute_freq_bins(self):
        obs = make_times(["2024-01-01 00:07", "2024-01-01 00:12", "2024-01-01 00:29"])
        result = aggregate_obs(obs, freq="15min")
        assert list(result["Time_UTC"]) == [
            pd.Timestamp("2024-01-01 00:00"),
            pd.Timestamp("2024-01-01 00:15"),
        ]
        assert list(result["CH4"]) == [0.5, 2.0]

    def test_multi_hour_freq_bins(self):
        obs = make_times(["2024-01-01 00:30", "2024-01-01 01:30", "2024-01-01 02:30"])
        result = aggregate_obs(obs, freq="2h")
        assert list(result["Time_UTC"]) == [
            pd.Timestamp("2024-01-01 00:00"),
            pd.Timestamp("2024-01-01 02:00"),
        ]

    @pytest.mark.parametrize("freq", ["h", "1h", "D", "1D"])
    @pytest.mark.parametrize("tz", [None, "UTC", "America/Denver"])
    def test_single_unit_freq_matches_to_period(self, freq, tz):
        # Unit frequencies must bin exactly as the old to_period code did,
        # including dtype and dropping any timezone.
        times = pd.Series(
            pd.to_datetime(
                ["2024-01-01 00:07:31", "2024-01-01 05:59:00", "2024-01-02 00:00:00"]
            )
        )
        if tz is not None:
            times = times.dt.tz_localize(tz)
        obs = make_times(times)
        result = aggregate_obs(obs, freq=freq)
        expected = (
            times.dt.tz_localize(None).dt.to_period(freq).dt.to_timestamp().unique()
        )
        pd.testing.assert_series_equal(
            result["Time_UTC"],
            pd.Series(expected, name="Time_UTC"),
        )

    def test_calendar_freq_bins_by_period(self):
        obs = make_times(["2024-01-03", "2024-01-30", "2024-02-02"])
        result = aggregate_obs(obs, freq="M")
        assert list(result["Time_UTC"]) == [
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-02-01"),
        ]

    def test_min_fraction_with_calendar_freq_raises(self):
        obs = make_times(["2024-01-03", "2024-02-02"])
        with pytest.raises(ValueError, match="fixed-length freq"):
            aggregate_obs(obs, freq="W", stationary_min_fraction=0.5)

    def test_mobile_multi_minute_freq_bins(self):
        obs = make_mobile(n_per_bin=5, n_bins=3)  # 0 to 2.7 minutes
        result = aggregate_obs(obs, freq="2min", mobile_grid_res=10.0)
        assert list(result["Time_UTC"]) == [
            pd.Timestamp("2024-01-01 00:00"),
            pd.Timestamp("2024-01-01 00:02"),
        ]


# ---------------------------------------------------------------------------
# Input handling
# ---------------------------------------------------------------------------


class TestInputs:
    def test_obs_not_modified(self):
        obs = make_stationary(n_per_hour=10, hours=1, sites=("A",))
        obs["Time_UTC"] = obs["Time_UTC"].astype(str)
        before = obs.copy()
        aggregate_obs(obs, freq="h")
        pd.testing.assert_frame_equal(obs, before)

    @pytest.mark.parametrize("by", [("site",), ["site"], "site"])
    def test_by_accepts_str_list_tuple(self, by):
        stationary = make_stationary(n_per_hour=10, hours=1, sites=("A", "B"))
        mobile = make_mobile(n_per_bin=5, n_bins=2)
        obs = pd.concat([stationary, mobile], ignore_index=True)
        result = aggregate_obs(obs, by=by, mobile_grid_res=0.1)
        assert sorted(result["site"]) == ["A", "B", "mobile"]

    def test_mobile_points_skip_rows_without_position(self):
        obs = make_mobile(n_per_bin=5, n_bins=3)
        obs.loc[[0, 1], ["latitude", "longitude"]] = np.nan
        points = gpd.GeoDataFrame(
            geometry=[Point(-111.9, 40.7), Point(-111.85, 40.8), Point(-111.8, 40.9)],
            crs="EPSG:4326",
        )
        result = aggregate_obs(obs, mobile_points=points)
        assert len(result) == 3
        assert result["latitude"].notna().all()


def test_mobile_points_match_by_distance_on_the_ground():
    # A is 0.010 deg north (1.11 km), B 0.0125 deg east (1.05 km at 40.7 N): B is
    # nearer on the ground, though A is nearer in raw degrees
    obs = make_mobile(n_per_bin=1, n_bins=1).assign(longitude=-111.9, latitude=40.7)
    a, b = Point(-111.9, 40.71), Point(-111.8875, 40.7)
    points = gpd.GeoDataFrame(geometry=[a, b], crs="EPSG:4326")
    result = aggregate_obs(obs, mobile_points=points)
    assert result[["longitude", "latitude"]].to_numpy().tolist() == [[b.x, b.y]]


def test_mobile_rows_without_an_altitude_are_kept():
    obs = make_mobile(n_per_bin=2, n_bins=2)
    obs.loc[:1, "altitude_msl"] = np.nan  # merge_with_gps keeps fixes with no altitude
    # every row has its own position, so each is its own group: none may go
    assert len(aggregate_obs(obs)) == len(obs)
    assert len(aggregate_obs(obs, freq="1h")) == len(obs)


# ---------------------------------------------------------------------------
# Calls that used to return a wrong result without an error
# ---------------------------------------------------------------------------


def test_by_and_freq_together_raise():
    obs = make_stationary(n_per_hour=10, hours=2, sites=("A",))
    with pytest.raises(ValueError, match="not both"):
        aggregate_obs(obs, by="site", freq="1h")


def test_mobile_rows_pass_through_without_by_or_freq():
    # two fixes at one position, a minute apart: they were averaged into one row
    # with no time
    obs = make_mobile(n_per_bin=2, n_bins=1).assign(longitude=-111.9, latitude=40.7)
    result = aggregate_obs(obs)
    pd.testing.assert_frame_equal(result, obs)


@pytest.mark.parametrize("value", [75, 0, -0.5, 1.5])
def test_stationary_min_fraction_outside_zero_one_raises(value):
    obs = make_stationary(n_per_hour=309, hours=1, sites=("A",))
    with pytest.raises(ValueError, match=r"fraction.*0\.75.*got " + str(value)):
        aggregate_obs(obs, freq="h", stationary_min_fraction=value)


def test_stationary_min_fraction_one_is_allowed():
    obs = make_stationary(n_per_hour=309, hours=1, sites=("A",))
    assert len(aggregate_obs(obs, freq="h", stationary_min_fraction=1)) == 1
