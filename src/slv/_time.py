"""Time helpers shared by the subpackages."""

import pandas as pd


def local_time(times, utc_offset: int):
    """
    ``times`` (naive UTC, an index or a Series) in local standard time: ``utc_offset``
    hours from UTC, fixed all year (no DST).
    """
    return times + pd.Timedelta(hours=utc_offset)
