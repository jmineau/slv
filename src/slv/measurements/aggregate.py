"""Aggregate observations in time (and space, for mobile platforms)."""

from collections.abc import Callable
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import KDTree

from slv.measurements import instruments


def _is_fixed_freq(freq: str) -> bool:
    """
    True if ``freq`` has a fixed length (e.g. "15min", "1h", "1D"), False for
    calendar frequencies such as "W" or "M".
    """
    try:
        return pd.tseries.frequencies.to_offset(freq).nanos > 0
    except ValueError:
        return False


def _bin_start(times: pd.Series, freq: str) -> pd.Series:
    """
    Start of the ``freq`` bin that each time falls in.

    Fixed frequencies are floored first so that multiples such as "15min" or
    "2h" bin correctly (``to_period`` alone only truncates to the base unit).
    Calendar frequencies bin by period. As with ``to_period``, any timezone is
    dropped and bins are taken in local wall time.
    """
    if times.dt.tz is not None:
        times = times.dt.tz_localize(None)
    if _is_fixed_freq(freq):
        times = times.dt.floor(freq)
    return times.dt.to_period(freq).dt.to_timestamp()


def _as_keys(by: str | list[str] | tuple | Callable) -> list:
    """Normalize a ``by`` argument to a list of group keys."""
    return list(by) if isinstance(by, (list, tuple)) else [by]


def aggregate_obs(
    obs: pd.DataFrame,
    by: str | list[str] | tuple[str, ...] | Callable | None = None,
    freq: str | None = None,
    func: str = "mean",
    mobile_points: gpd.GeoDataFrame | None = None,
    mobile_grid_res: float | None = None,
    stationary_min_fraction: float | None = None,
    mobile_min_count: int | None = None,
) -> pd.DataFrame:
    """
    Flexible aggregation for both stationary and mobile sites.
    - Stationary: group by site, time, and location columns (constant per site)
    - Mobile: group by spatial point/grid and time (or user grouping)
    Returns grouped DataFrame with original column names. ``obs`` is not modified.

    Give ``by`` (your own group keys) or ``freq`` (time bins), not both: a call with
    both raises. With neither, stationary rows pass through unchanged, and so do
    mobile rows unless ``mobile_points`` or ``mobile_grid_res`` bins them in space.

    ``freq`` may be a fixed frequency ("15min", "1h", "1D") or a calendar one
    ("W", "M"); ``stationary_min_fraction`` needs a fixed one. Mobile rows without
    a position are left out of the ``mobile_points`` match.

    ``stationary_min_fraction`` is the smallest share of the samples an instrument
    gives in a ``freq`` bin that a stationary bin must hold, as a fraction in (0, 1]:
    0.75 for 75 %. ``mobile_grid_res`` is the size of the mobile grid cells in
    degrees of latitude and longitude (0.01 is about 1 km), not meters.

    Parameters
    ----------
    obs : pd.DataFrame
        Obs as :func:`~slv.measurements.concentrations.load_concentrations` returns them.
    by : str, list of str, or callable, optional
        Group keys of your own, in place of ``freq``.
    freq : str, optional
        Pandas frequency of the time bins.
    func : str
        How each numeric column is combined within a group (``"mean"``, ``"median"``,
        ...: any name :meth:`pandas.core.groupby.DataFrameGroupBy.agg` takes).
    mobile_points : geopandas.GeoDataFrame, optional
        Points that each mobile row is assigned to, the nearest one.
    mobile_grid_res : float, optional
        Size of the mobile grid cells, in degrees.
    stationary_min_fraction : float, optional
        Smallest share of an instrument's samples that a stationary ``freq`` bin must hold.
    mobile_min_count : int, optional
        Mobile groups with fewer rows than this are dropped before they are combined.
    """
    if by is not None and freq is not None:
        raise ValueError(
            f"Give `by` or `freq`, not both: `freq` would be ignored (got by={by!r}, "
            f"freq={freq!r})."
        )
    if stationary_min_fraction is not None and not 0 < stationary_min_fraction <= 1:
        raise ValueError(
            f"stationary_min_fraction is a fraction in (0, 1] (0.75 for 75 %), "
            f"got {stationary_min_fraction!r}."
        )
    obs = obs.assign(Time_UTC=pd.to_datetime(obs["Time_UTC"]))

    if "is_mobile" in obs.columns:
        stationary = obs[~obs["is_mobile"]]
        mobile = obs[obs["is_mobile"]]
    else:
        stationary = obs
        mobile = pd.DataFrame()

    agg_frames: list[pd.DataFrame] = []

    # --- Stationary ---
    if not stationary.empty:
        if by is not None or freq is not None:
            if by is not None:
                group_keys = _as_keys(by)
            else:
                assert freq is not None  # `by` is None, so the test above held for it
                stationary = stationary.copy()
                stationary["agg_time"] = _bin_start(stationary["Time_UTC"], freq)
                group_keys = ["site", "agg_time"] + [
                    c
                    for c in [
                        "latitude",
                        "longitude",
                        "height",
                        "altitude_msl",
                        "is_mobile",
                    ]
                    if c in stationary.columns and bool(stationary[c].notna().any())
                ]

                if stationary_min_fraction is not None:
                    if not _is_fixed_freq(freq):
                        raise ValueError(
                            "stationary_min_fraction needs a fixed-length freq "
                            f"(e.g. '1h', '1D'), got {freq!r}."
                        )
                    freq_hours = pd.tseries.frequencies.to_offset(freq).nanos / 3.6e12
                    inst_expected = {}
                    for inst_name in stationary["instrument"].unique():
                        inst_cls = instruments.REGISTRY[inst_name]
                        if inst_cls.samples_per_hour is not None:
                            inst_expected[inst_name] = (
                                inst_cls.samples_per_hour * freq_hours
                            )
                        else:
                            inst_expected[inst_name] = (
                                freq_hours
                                * 3600
                                / pd.to_timedelta(inst_cls.sample_rate).total_seconds()
                            )
                    stationary["_expected"] = stationary["instrument"].map(
                        inst_expected
                    )
                    stationary = stationary.groupby(group_keys).filter(
                        lambda g: (
                            len(g) / g["_expected"].iloc[0] >= stationary_min_fraction
                        )
                    )
                    stationary = stationary.drop(columns="_expected")

            if not stationary.empty:
                numeric_cols = stationary.select_dtypes(include="number").columns
                agg_dict: dict[str, Any] = {
                    col: func for col in numeric_cols if col not in group_keys
                }
                agg_dict["instrument"] = lambda x: " ".join(sorted(x.unique()))
                grouped = stationary.groupby(group_keys).agg(agg_dict).reset_index()
                agg_frames.append(grouped.rename(columns={"agg_time": "Time_UTC"}))
        else:
            agg_frames.append(stationary)

    if mobile_points is not None and not mobile.empty:
        # Rows without a position can't be matched to a point
        mobile = mobile.dropna(subset=["longitude", "latitude"])

    # --- Mobile ---
    if not mobile.empty and (
        by is None
        and freq is None
        and mobile_points is None
        and mobile_grid_res is None
    ):
        # nothing to group on: pass through, as stationary does
        agg_frames.append(mobile)
    elif not mobile.empty:
        group_keys = ["is_mobile", "height"]

        if mobile_points is not None:
            obs_pts = mobile[["longitude", "latitude"]].to_numpy(dtype=float)
            agg_pts = np.column_stack(
                [mobile_points.geometry.x, mobile_points.geometry.y]
            )
            # a degree of longitude is shorter than one of latitude (84 vs 111 km at
            # 40.7 N): scale it so the nearest point is the nearest on the ground
            scale = np.array([np.cos(np.radians(agg_pts[:, 1].mean())), 1.0])
            _, idx = KDTree(agg_pts * scale).query(obs_pts * scale, k=1)
            mobile["agg_lat"] = mobile_points.geometry.y.values[idx]
            mobile["agg_lon"] = mobile_points.geometry.x.values[idx]
            group_keys.extend(["site", "agg_lat", "agg_lon"])
        elif mobile_grid_res is not None:
            mobile["grid_lat"] = (
                mobile["latitude"] / mobile_grid_res
            ).round() * mobile_grid_res
            mobile["grid_lon"] = (
                mobile["longitude"] / mobile_grid_res
            ).round() * mobile_grid_res
            group_keys.extend(["site", "grid_lat", "grid_lon"])
        else:
            # No spatial binning — group on exact lat/lon
            group_keys.extend(["site", "latitude", "longitude", "altitude_msl"])

        if by is not None or freq is not None:
            if by is not None:
                group_keys = _as_keys(by)
            else:
                assert freq is not None  # `by` is None, so the test above held for it
                mobile["agg_time"] = _bin_start(mobile["Time_UTC"], freq)
                group_keys.append("agg_time")

        if mobile_min_count is not None:
            mobile = mobile.groupby(group_keys, dropna=False).filter(
                lambda g: len(g) >= mobile_min_count
            )

        numeric_cols = mobile.select_dtypes(include="number").columns
        # When spatial binning is active, lat/lon come from renamed bin columns
        spatial_active = mobile_points is not None or mobile_grid_res is not None
        exclude = group_keys + (["latitude", "longitude"] if spatial_active else [])
        agg_dict: dict[str, Any] = {
            col: func for col in numeric_cols if col not in exclude
        }
        agg_dict["instrument"] = lambda x: " ".join(sorted(x.unique()))

        # dropna=False: a fix with no altitude is kept (merge_with_gps keeps them)
        grouped = mobile.groupby(group_keys, dropna=False).agg(agg_dict).reset_index()
        agg_frames.append(
            grouped.rename(
                columns={
                    "agg_time": "Time_UTC",
                    "agg_lat": "latitude",
                    "agg_lon": "longitude",
                    "grid_lat": "latitude",
                    "grid_lon": "longitude",
                }
            )
        )

    if not agg_frames:
        raise ValueError("No data to aggregate — all observations were filtered out.")
    return pd.concat(agg_frames, ignore_index=True)
