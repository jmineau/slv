"""Aggregate observations in time."""

from collections.abc import Callable
from typing import Any

import pandas as pd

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
    stationary_min_fraction: float | None = None,
) -> pd.DataFrame:
    """
    Aggregate observations in time per site, or by group keys of your own.

    Returns grouped DataFrame with original column names. ``obs`` is not modified.

    Give ``by`` (your own group keys) or ``freq`` (time bins), not both: a call with
    both raises. With neither, the rows pass through unchanged.

    ``freq`` may be a fixed frequency ("15min", "1h", "1D") or a calendar one
    ("W", "M"); ``stationary_min_fraction`` needs a fixed one. Where ``obs`` has
    ``Time_local``, fixed bins follow local time, as the inversion's do: a "1D" bin is a
    local day (07-07 UTC at UTC-7), labeled ``Time_UTC`` by its UTC start and
    ``Time_local`` by its local start. Calendar bins stay UTC and have
    no ``Time_local`` column. ``freq`` bins stationary
    sites only: a mobile row (``is_mobile``) moves within a bin, so it raises (TRAX obs
    are averaged per receptor by
    :func:`~slv.measurements.mobile.release_obs.trax_receptor_observations`).

    ``stationary_min_fraction`` is the smallest share of the samples an instrument
    gives in a ``freq`` bin that a bin must hold, as a fraction in (0, 1]:
    0.75 for 75 %.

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
        ...: any name ``pandas.core.groupby.DataFrameGroupBy.agg`` takes).
    stationary_min_fraction : float, optional
        Smallest share of an instrument's samples that a ``freq`` bin must hold.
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
    if obs.empty:
        raise ValueError("No data to aggregate — all observations were filtered out.")
    obs = obs.assign(Time_UTC=pd.to_datetime(obs["Time_UTC"]))
    if by is None and freq is None:
        return obs.reset_index(drop=True)

    if by is not None:
        group_keys = _as_keys(by)
    else:
        assert freq is not None  # `by` is None, so the test above held for it
        if "is_mobile" in obs.columns and obs["is_mobile"].any():
            raise ValueError(
                "freq bins stationary sites only, and obs has mobile rows (is_mobile): "
                "drop them, or average TRAX obs per receptor with "
                "trax_receptor_observations."
            )
        if "Time_local" in obs.columns and _is_fixed_freq(freq):
            # bins of local time (a day is 07-07 UTC at UTC-7), labeled by their UTC
            # start, as the inversion bins them
            shift = pd.to_datetime(obs["Time_local"]) - obs["Time_UTC"]
            obs["agg_time"] = _bin_start(obs["Time_UTC"] + shift, freq) - shift
            obs["Time_local"] = obs["agg_time"] + shift
        else:
            obs["agg_time"] = _bin_start(obs["Time_UTC"], freq)
        group_keys = ["site", "agg_time"] + [
            c
            for c in ["latitude", "longitude", "height", "altitude_msl", "is_mobile"]
            if c in obs.columns and bool(obs[c].notna().any())
        ]

        if stationary_min_fraction is not None:
            if not _is_fixed_freq(freq):
                raise ValueError(
                    "stationary_min_fraction needs a fixed-length freq "
                    f"(e.g. '1h', '1D'), got {freq!r}."
                )
            freq_hours = pd.tseries.frequencies.to_offset(freq).nanos / 3.6e12
            inst_expected = {}
            for inst_name in obs["instrument"].unique():
                inst_cls = instruments.REGISTRY[inst_name]
                if inst_cls.samples_per_hour is not None:
                    inst_expected[inst_name] = inst_cls.samples_per_hour * freq_hours
                else:
                    inst_expected[inst_name] = (
                        freq_hours
                        * 3600
                        / pd.to_timedelta(inst_cls.sample_rate).total_seconds()
                    )
            obs["_expected"] = obs["instrument"].map(inst_expected)
            obs = obs.groupby(group_keys).filter(
                lambda g: len(g) / g["_expected"].iloc[0] >= stationary_min_fraction
            )
            obs = obs.drop(columns="_expected")

    if obs.empty:
        raise ValueError("No data to aggregate — all observations were filtered out.")
    numeric_cols = obs.select_dtypes(include="number").columns
    agg_dict: dict[str, Any] = {
        col: func for col in numeric_cols if col not in group_keys
    }
    agg_dict["instrument"] = lambda x: " ".join(sorted(x.unique()))
    if freq is not None and _is_fixed_freq(freq) and "Time_local" in obs.columns:
        agg_dict["Time_local"] = "first"
    grouped = obs.groupby(group_keys).agg(agg_dict).reset_index()
    return grouped.rename(columns={"agg_time": "Time_UTC"})
