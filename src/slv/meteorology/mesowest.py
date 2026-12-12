"""
MesoWest surface observations for the SLV sites.

Reads the hourly station archives staged under ``$SLV_USER_DATA_DIR/mesowest``; either
one is enough:

- ``synoptic/``: a pull from the Synoptic API with ``lair.synoptic``.
  ``hourly/<STID>_hourly.parquet`` is ``lair.synoptic.hourly_mean`` of the station's
  ``lair.synoptic.timeseries``, and ``stations.csv`` is ``lair.synoptic.metadata`` for
  the stations pulled (``stid``, ``name``, ``latitude``, ``longitude``, ``elevation_ft``,
  ``network``). Used whenever it has the station.
- ``hourly/``: an older fixed pull of MesoWest hourly files (2015-01 -> 2025-09-30), with
  ``stations_metadata.csv`` (``station_code``, ``station_name``, ``LAT``, ``LON``,
  ``ELEVATION.ft``).

Each station is one parquet file of hourly values with a ``Time`` column in UTC; the
columns vary by station, but wind speed, wind direction and air temperature are
near-universal. Wind direction is always returned as the direction of the hourly
vector-mean wind (from ``Uwind``/``Vwind``): the files in ``hourly/`` store an arithmetic
mean of degrees, which is wrong whenever an hour straddles north.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lair.air import wind_direction as _uv_direction
from lair.clock import to_naive_utc

from slv import get_data_dir

#: Columns renamed on read, so callers do not carry MesoWest's ``_set_1`` suffixes.
_RENAME = {
    "wind_speed_set_1": "wind_speed",
    "wind_direction_set_1": "wind_direction",
    "air_temp_set_1": "air_temp",
    "relative_humidity_set_1": "relative_humidity",
    "pressure_set_1": "pressure",
    "solar_radiation_set_1": "solar_radiation",
    "ozone_concentration_set_1": "ozone",
    "PM_25_concentration_set_1": "pm25",
}


#: Hourly archive subdirectories of :func:`mesowest_dir`, in order of preference.
_ARCHIVES = ("synoptic/hourly", "hourly")


def mesowest_dir():
    """The staged MesoWest directory, ``$SLV_USER_DATA_DIR/mesowest``."""
    return get_data_dir("SLV_USER_DATA_DIR") / "mesowest"


def _hourly_path(station_code: str):
    """The station's hourly file from the first archive in ``_ARCHIVES`` that has it."""
    for sub in _ARCHIVES:
        path = mesowest_dir() / sub / f"{station_code}_hourly.parquet"
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No hourly archive for station {station_code!r} under "
        f"{mesowest_dir()} ({', '.join(_ARCHIVES)})"
    )


def load_station_metadata() -> pd.DataFrame:
    """
    Station code, name, latitude, longitude, elevation and network for the archived
    stations.

    Indexed by ``station_code``, with columns ``station_name``, ``latitude``,
    ``longitude``, ``elevation_ft`` and ``network`` (e.g. ``"UUNET"``, ``"UTAH DOT"``;
    NaN for a station only the fixed pull has, which names no network). Only stations
    with an hourly file are returned, so the table can be used directly to pick a
    station to read, or filtered to map some of them::

        meta = load_station_metadata()
        SaltLake().add_mesowest(meta[meta.network == "UTAH DOT"])
    """
    tables = []
    ours = mesowest_dir() / "synoptic" / "stations.csv"
    if ours.exists():  # ours first: it wins where both pulls have a station
        extra = pd.read_csv(ours).rename(
            columns={"stid": "station_code", "name": "station_name"}
        )[
            [
                "station_code",
                "station_name",
                "latitude",
                "longitude",
                "elevation_ft",
                "network",
            ]
        ]
        tables.append(extra)
    fixed = mesowest_dir() / "stations_metadata.csv"
    if fixed.exists():
        meta = pd.read_csv(fixed).rename(
            columns={
                "LAT": "latitude",
                "LON": "longitude",
                "ELEVATION.ft": "elevation_ft",
            }
        )
        tables.append(meta.assign(network=np.nan))  # the fixed pull names no network
    if not tables:
        raise FileNotFoundError(f"No {ours} or {fixed}: see slv.meteorology.mesowest")
    meta = pd.concat(tables).drop_duplicates("station_code")
    available = {
        p.name.replace("_hourly.parquet", "")
        for sub in _ARCHIVES
        for p in (mesowest_dir() / sub).glob("*_hourly.parquet")
    }
    meta = meta[meta["station_code"].isin(available)]
    return meta.set_index("station_code").sort_index()


def station_hourly(
    station_code: str,
    columns: list[str] | None = None,
    time_range: tuple | None = None,
) -> pd.DataFrame:
    """
    Hourly observations for one station, indexed by ``Time_UTC``.

    Columns are renamed out of MesoWest's ``_set_1`` convention where a standard
    name exists (see ``_RENAME``); anything else keeps its archive name. ``columns``
    selects a subset by the *renamed* name, dropping any the station does not carry.
    Reads our Synoptic pull when it has the station, else the fixed pull (module
    docstring). ``wind_direction`` is recomputed from ``Uwind``/``Vwind`` (the hourly
    vector mean) wherever both exist; ``lair.air.wind_direction`` gives a dead-calm
    hour (U = V = 0) NaN. Callers that bin by direction should still drop light winds.
    ``time_range`` is a ``(start, stop)`` pair, either end None for no bound: a naive
    time is UTC, a time zone-aware one is converted to UTC.

    Parameters
    ----------
    station_code : str
        The MesoWest station ID, e.g. ``"WBB"``.
    columns : list of str, optional
        The columns to keep, by their renamed names; default all.
    time_range : tuple, optional
        ``(start, stop)``, both included.

    Returns
    -------
    pd.DataFrame
    """
    df = pd.read_parquet(_hourly_path(station_code)).rename(columns=_RENAME)
    if {"Uwind", "Vwind"}.issubset(df.columns):
        u, v = df["Uwind"], df["Vwind"]
        uv = _uv_direction(u, v)
        have_uv = u.notna() & v.notna()
        if "wind_direction" in df.columns:
            df["wind_direction"] = uv.where(have_uv, df["wind_direction"])
        else:
            df["wind_direction"] = uv
    df["Time_UTC"] = pd.to_datetime(df.pop("Time"), utc=True).dt.tz_localize(None)
    df = df.set_index("Time_UTC").sort_index()

    if time_range is not None:
        start, stop = (None if t is None else to_naive_utc(t) for t in time_range)
        df = df.loc[start:stop]
    if columns is not None:
        df = df[[c for c in columns if c in df.columns]]
    return df


def wind_sector(direction: pd.Series, n_sectors: int = 16) -> pd.Series:
    """
    Compass sector label (N, NNE, ...) for a wind direction in degrees.

    Directions are binned centred on each label, so N covers 348.75-11.25 degrees for
    16 sectors.

    Parameters
    ----------
    direction : pd.Series
        Wind direction [degrees from north]; NaN gives no sector.
    n_sectors : int
        4, 8 or 16.

    Returns
    -------
    pd.Series
        The sector label of each direction.
    """
    labels = {
        4: ["N", "E", "S", "W"],
        8: ["N", "NE", "E", "SE", "S", "SW", "W", "NW"],
        16: [
            "N",
            "NNE",
            "NE",
            "ENE",
            "E",
            "ESE",
            "SE",
            "SSE",
            "S",
            "SSW",
            "SW",
            "WSW",
            "W",
            "WNW",
            "NW",
            "NNW",
        ],
    }[n_sectors]
    width = 360 / n_sectors
    index = (
        np.floor(((direction % 360) + width / 2) / width).astype("Int64") % n_sectors
    )
    return pd.Series(
        pd.Categorical(
            [labels[i] if pd.notna(i) else None for i in index], categories=labels
        ),
        index=direction.index,
    )
