"""
CH4 point sources in the SLV (landfills, refineries, ...), packaged as
``ch4_point_sources.csv``.
"""

from functools import lru_cache
from importlib.resources import files

import pandas as pd


@lru_cache(maxsize=1)
def _load_points() -> pd.DataFrame:
    """Load the bundled CH4 point-sources CSV (cached after first read)."""
    csv_path = files("slv.emissions").joinpath("ch4_point_sources.csv")
    with csv_path.open("r") as f:
        return pd.read_csv(f)


def load_point_sources() -> pd.DataFrame:
    """
    The packaged SLV CH4 point sources.

    Returns a copy of ``ch4_point_sources.csv`` with ``category``, ``name``,
    ``longitude`` and ``latitude``. The categories are landfill, refinery,
    wastewater, powerplant, industrial, cng, lpg and unknown.

    The frame is copied on every call so a caller can add columns without
    disturbing the cached original.
    """
    return _load_points().copy()
