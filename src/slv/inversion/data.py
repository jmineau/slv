"""Observations for the inversion: tower and TRAX CH4, and the per-obs within-hour std."""

from pathlib import Path

import numpy as np
import pandas as pd

from slv._time import local_time, naive_utc
from slv.domain import UTC_OFFSET
from slv.inversion._once import once
from slv.measurements import aggregate_obs, load_concentrations
from slv.measurements.concentrations import _filter_times


def split_sites(
    sites: list[str], site_config: pd.DataFrame
) -> tuple[list[str], list[str]]:
    """Split ``sites`` into (stationary, mobile) by their ``site_config`` type."""
    mobile = [
        s
        for s in sites
        if s in site_config.index and site_config.at[s, "type"] == "mobile"
    ]
    return [s for s in sites if s not in mobile], mobile


def _hourly_std(obs: pd.DataFrame) -> pd.Series:
    """The std of each site's native CH4 within each hour, indexed ``(site, hour)``."""
    hour = pd.to_datetime(obs["Time_UTC"]).dt.floor("h").to_numpy()
    keys = [obs["site"].to_numpy(), hour]
    return obs["CH4"].groupby(keys).std().rename_axis(["site", "hour"])


def _drop_spike_days(
    obs: pd.DataFrame, percentile: float, utc_offset: int = UTC_OFFSET
) -> pd.DataFrame:
    """
    Drop (site, local day) obs whose within-hour CH4 variance is anomalously high.

    For each site, computes the within-hour std of the native CH4 record,
    averages it over each day, and flags days above ``percentile`` of that
    site's distribution. High within-hour variance signals a passing plume or
    non-steady conditions that a footprint (which convolves the period mean)
    cannot faithfully represent, so those obs are removed before aggregation.
    Days with no multi-point hour (std undefined) are left in.
    """
    if obs.empty:
        return obs
    hour_std = _hourly_std(obs)
    sites = hour_std.index.get_level_values("site")
    hours = pd.DatetimeIndex(hour_std.index.get_level_values("hour"))
    days = local_time(hours, utc_offset).floor("D")
    daily_spike = hour_std.groupby([sites, days]).mean()
    thr = daily_spike.groupby(level=0).transform(lambda s: s.quantile(percentile))
    flagged = daily_spike.index[daily_spike > thr]
    if len(flagged) == 0:
        return obs
    day = local_time(pd.to_datetime(obs["Time_UTC"]), utc_offset).dt.floor("D")
    keep = ~pd.MultiIndex.from_arrays([obs["site"], day]).isin(flagged)
    return obs[keep]


def load_mobile_obs(
    mobile_obs: str | Path | pd.DataFrame,
    time_range: tuple,
    subset_hours: list[int] | None = None,
    filter_pcaps: bool = True,
    utc_offset: int = UTC_OFFSET,
) -> pd.DataFrame:
    """
    Receptor-paired mobile observations, filtered like the stationary ones.

    ``mobile_obs`` is the output of
    :func:`slv.measurements.mobile.trax_receptor_observations` (or a parquet of it): indexed
    ``(obs_location, obs_time)`` with ``obs_location`` the receptor's PYSTILT location_id and
    ``obs_time`` its naive-UTC release time. Applies the same time range, local-hour window
    (``subset_hours`` in standard time, ``utc_offset`` from UTC) and PCAP-day exclusion the
    stationary path applies, and returns just the ``CH4`` column.
    """
    df = (
        pd.read_parquet(mobile_obs)
        if not isinstance(mobile_obs, pd.DataFrame)
        else mobile_obs
    )
    if list(df.index.names) != ["obs_location", "obs_time"]:
        df = df.set_index(["obs_location", "obs_time"])
    t = naive_utc(df.index.get_level_values("obs_time"))
    t0, t1 = (naive_utc([x])[0] for x in time_range)
    keep = np.asarray((t >= t0) & (t < t1))
    if subset_hours is not None:
        keep &= np.asarray(local_time(t, utc_offset).hour.isin(subset_hours))
    df = df.iloc[np.flatnonzero(keep)]
    if filter_pcaps and not df.empty:
        from slv.meteorology.pcaps import filter_pcap_events

        times = pd.DatetimeIndex(df.index.get_level_values("obs_time"))
        pos = pd.Series(np.arange(len(df)), index=times)
        df = df.iloc[np.sort(filter_pcap_events(pos).to_numpy())]
    return df[["CH4"]]


def _load_tower_ch4(
    sites: list[str],
    site_config: pd.DataFrame,
    time_range: tuple,
    subset_hours: list[int] | None,
    filter_pcaps: bool,
    num_processes: int,
    utc_offset: int,
) -> pd.DataFrame:
    """
    The native CH4 record of ``sites`` in ``subset_hours``, without PCAP events if
    ``filter_pcaps``.

    One run reads every hour once (the obs, the sub-hour std and the rolling background
    share it) and each caller keeps its own hours and events.
    """
    key = (
        "tower_ch4",
        tuple(sites),
        repr(time_range),
        utc_offset,
        id(site_config),  # num_processes changes only how fast it is read
    )
    record = once(
        key,
        lambda: load_concentrations(
            pollutants=["CH4"],
            sites=sites,
            time_range=time_range,
            site_config=site_config,
            num_processes=num_processes,
            utc_offset=utc_offset,
        ),
    )
    return _filter_times(record, subset_hours, filter_pcaps)


def get_slv_observations(
    sites: list[str],
    site_config: pd.DataFrame,
    time_range: tuple,
    subset_hours: list[int] | None = None,
    filter_pcaps: bool = True,
    filter_spikes: bool = False,
    spike_percentile: float = 0.90,
    num_processes: int = 1,
    mobile_obs: str | Path | pd.DataFrame | None = None,
    utc_offset: int = UTC_OFFSET,
) -> pd.DataFrame:
    """
    Fetches observations for the pipeline.

    Returns DataFrame indexed by (obs_location, obs_time) with a CH4 column.
    For stationary sites, obs_location is the site name (e.g. "wbb").
    For mobile sites, obs_location is the STILT location_id string, which directly
    matches the simulation location_id so no separate location mapper is needed.

    ``mobile_obs`` (receptor-paired observations, :func:`load_mobile_obs`) supplies the
    mobile sites' obs: each is keyed exactly like the receptor it pairs with (a crossing's
    multipoint location_id, a dwell's point location_id) at its actual release time. A
    mobile site needs it: ``ValueError`` without it, since the raw TRAX record that
    :func:`~slv.measurements.load_concentrations` reads has none of the QC
    ``obs.parquet`` applies (slope guard, dropout and pressure rules, location classifier,
    epoch offsets).
    """
    stationary, mobile_sites = split_sites(sites, site_config)
    if mobile_sites:
        if mobile_obs is None:
            raise ValueError(
                f"{mobile_sites} are mobile sites and mobile_obs is not set: give the "
                "receptor-paired obs (slv.measurements.mobile."
                "trax_receptor_observations, built from obs.parquet), which carry the "
                "TRAX QC."
            )
        parts = []
        if stationary:
            parts.append(
                get_slv_observations(
                    stationary,
                    site_config,
                    time_range,
                    subset_hours=subset_hours,
                    filter_pcaps=filter_pcaps,
                    filter_spikes=filter_spikes,
                    spike_percentile=spike_percentile,
                    num_processes=num_processes,
                    utc_offset=utc_offset,
                )
            )
        parts.append(
            load_mobile_obs(
                mobile_obs,
                time_range,
                subset_hours=subset_hours,
                filter_pcaps=filter_pcaps,
                utc_offset=utc_offset,
            )
        )
        return pd.concat(parts).sort_index()

    obs = _load_tower_ch4(
        sites,
        site_config,
        time_range,
        subset_hours,
        filter_pcaps,
        num_processes,
        utc_offset,
    )

    if filter_spikes:
        obs = _drop_spike_days(obs, spike_percentile, utc_offset)

    # stationary sites only from here: a tower obs is keyed by its site
    obs = aggregate_obs(obs, freq="1h", stationary_min_fraction=0.75)
    obs["obs_location"] = obs["site"]

    obs = obs.rename(columns={"Time_UTC": "obs_time"})
    return obs.set_index(["obs_location", "obs_time"])["CH4"].to_frame()


def _empty_subhour_std() -> pd.Series:
    index = pd.MultiIndex.from_arrays([[], []], names=["obs_location", "obs_time"])
    return pd.Series(dtype=float, index=index, name="subhour_std")


def get_slv_subhour_std(
    sites: list[str],
    site_config: pd.DataFrame,
    time_range: tuple,
    subset_hours: list[int] | None = None,
    filter_pcaps: bool = True,
    num_processes: int = 1,
    utc_offset: int = UTC_OFFSET,
) -> pd.Series:
    """
    Per-obs within-hour CH4 std -- the temporal representativeness error for the ``subhour``
    MDM component.

    Loads the native (sub-hourly) record and returns, for each hourly obs, the std of the
    sub-hour CH4 measurements in that hour: precisely the sub-hour signal an hour-mean footprint
    cannot represent (the same quantity the spike filter thresholds, kept per-obs instead of used
    to drop the top decile). Indexed (obs_location, obs_time) to match ``get_slv_observations``;
    hours with a single native point (std undefined) are NaN, so the caller can fill 0 (no
    representativeness penalty). Stationary sites only (obs_location == site); mobile obs return
    no rows and get 0 downstream, so mobile sites are not loaded at all (their record would go
    through the full GPS merge only to be discarded).
    """
    sites, _ = split_sites(sites, site_config)
    if not sites:
        return _empty_subhour_std()
    obs = _load_tower_ch4(
        sites,
        site_config,
        time_range,
        subset_hours,
        filter_pcaps,
        num_processes,
        utc_offset,
    )
    if obs.empty:
        return _empty_subhour_std()
    # stationary: obs_location == site
    std = _hourly_std(obs).rename_axis(["obs_location", "obs_time"])
    return std.rename("subhour_std")
