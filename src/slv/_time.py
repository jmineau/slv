"""Time helpers shared by the subpackages."""

import pandas as pd


def naive_utc(times) -> pd.DatetimeIndex:
    """``times`` as a DatetimeIndex in UTC with no time zone (aware times are converted)."""
    t = pd.DatetimeIndex(pd.to_datetime(times))
    return t.tz_convert("UTC").tz_localize(None) if t.tz is not None else t


def local_time(times, utc_offset: int):
    """
    ``times`` (naive UTC, an index or a Series) in local standard time: ``utc_offset``
    hours from UTC, fixed all year (no DST).
    """
    return times + pd.Timedelta(hours=utc_offset)
