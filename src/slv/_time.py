"""Time helpers shared by the subpackages."""

import pandas as pd


def naive_utc(times) -> pd.DatetimeIndex:
    """``times`` as a DatetimeIndex in UTC with no time zone (aware times are converted)."""
    t = pd.DatetimeIndex(pd.to_datetime(times))
    return t.tz_convert("UTC").tz_localize(None) if t.tz is not None else t
