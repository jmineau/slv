"""Tests for the local-time rule shared by the obs, receptor and mobile-obs readers."""

import pandas as pd

from slv._time import local_time
from slv.inversion.data import load_mobile_obs
from slv.measurements.mobile.receptors import filter_receptor_hours

TIMES = pd.date_range("2024-06-01 00:00", periods=24, freq="h")


def test_local_time_shifts_an_index_and_a_series():
    expected = TIMES - pd.Timedelta(hours=8)
    pd.testing.assert_index_equal(local_time(TIMES, -8), expected)
    pd.testing.assert_series_equal(
        local_time(pd.Series(TIMES), -8), pd.Series(expected)
    )


def test_readers_keep_the_same_hours_at_a_non_default_offset():
    hours = [12, 13, 14]
    want = list(TIMES[local_time(TIMES, -8).hour.isin(hours)])
    assert want == [pd.Timestamp(f"2024-06-01 {h:02d}:00") for h in (20, 21, 22)]

    rec = pd.DataFrame({"time": TIMES})
    got = filter_receptor_hours(rec, hours, utc_offset=-8)
    assert list(got["time"]) == want

    mobile = pd.DataFrame(
        {"CH4": 2.0},
        index=pd.MultiIndex.from_arrays(
            [["a"] * len(TIMES), TIMES], names=["obs_location", "obs_time"]
        ),
    )
    out = load_mobile_obs(
        mobile,
        ("2024-06-01", "2024-06-02"),
        subset_hours=hours,
        filter_pcaps=False,
        utc_offset=-8,
    )
    assert list(out.index.get_level_values("obs_time")) == want
