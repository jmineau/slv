"""Background (upwind) CH4 for the inversion: rolling baseline, NOAA GML or CT-STILT."""

import pandas as pd
from lair.background import rolling_baseline

from slv._time import local_time
from slv.domain import UTC_OFFSET
from slv.inversion.covariances import normalize_duration
from slv.inversion.data import _load_tower_ch4, split_sites
from slv.measurements import aggregate_obs
from slv.measurements.background import GMLDiscrete


def get_slv_background(
    background: str,
    obs_times,
    sites: list[str],
    site_config: pd.DataFrame,
    time_range: tuple,
    workers: int = 1,
    filter_pcaps: bool = False,
    utc_offset: int = UTC_OFFSET,
    **kwargs,
) -> pd.Series:
    """
    Dispatch background calculation by type.

    Returns Series with obs_time index and background concentration. The hourly rolling
    baseline is looked up for the hour each obs time falls in, so a mobile receptor released
    at 20:13 gets the 20:00 background (an exact-time join would leave it NaN and drop it).
    """
    if background == "rolling":
        hourly = get_rolling_background(
            sites=sites,
            site_config=site_config,
            time_range=time_range,
            workers=workers,
            filter_pcaps=filter_pcaps,
            utc_offset=utc_offset,
            **kwargs,
        )
        obs_times = pd.DatetimeIndex(obs_times)
        at_obs = pd.Series(
            hourly.reindex(obs_times.floor("h")).to_numpy(),
            index=obs_times,
            name="concentration",
        )
        at_obs.index.name = "obs_time"
        return at_obs
    elif background == "gml":
        return get_gml_background(obs_times=obs_times, **kwargs)
    elif background == "ct_stilt":
        return get_ct_stilt_background(
            obs_times=obs_times, utc_offset=utc_offset, **kwargs
        )
    else:
        raise ValueError(f"Unsupported background: {background}")


def get_rolling_background(
    sites: list[str],
    site_config: pd.DataFrame,
    time_range: tuple,
    workers: int = 1,
    filter_pcaps: bool = True,
    baseline_window: str = "14d",
    min_periods: int = int(24 * 3.5),
    background_sites: list[str] | None = None,
    utc_offset: int = UTC_OFFSET,
) -> pd.Series:
    """
    Hourly rolling 1st-percentile baseline, averaged over the stationary sites.

    The baseline comes from the towers: mobile sites in ``sites`` are left out (a train
    sampling the urban core is not a background site, and its per-grid-point rows do not
    form one hourly series). ``background_sites`` picks the sites explicitly instead, e.g.
    towers for a TRAX-only inversion (``background_kwargs={"background_sites": [...]}``).
    ``utc_offset`` is the config's: the baseline uses every hour and does not depend on it,
    but a run reads the tower record once only when the background and the obs agree on it.
    """
    if background_sites is None:
        background_sites, _ = split_sites(sites, site_config)
        if not background_sites:
            raise ValueError(
                f"No stationary sites in {sites} for the rolling background; set "
                'background_kwargs={"background_sites": [...]} to choose baseline sites.'
            )
    # the obs' record, every hour of it, when the sites are the same (one read per run)
    data = _load_tower_ch4(
        list(background_sites),
        site_config,
        time_range,
        None,
        filter_pcaps,
        workers,
        utc_offset,
    )
    data = aggregate_obs(data, freq="1h", stationary_min_fraction=0.75)
    data = data.rename(columns={"Time_UTC": "obs_time"})
    df = data.set_index(["obs_time", "site"])["CH4"].unstack(fill_value=None)

    bg_dict = {}
    for site in df.columns:
        bg_dict[site] = rolling_baseline(
            df[site],
            window=normalize_duration(baseline_window),
            min_periods=min_periods,
        )

    bg_df = pd.DataFrame(bg_dict)
    background = bg_df.mean(axis=1)
    background.name = "concentration"
    background.index.name = "obs_time"
    return background


def get_gml_background(
    obs_times,
    specie: str = "ch4",
    site: str = "mbo",
    **kwargs,
) -> pd.Series:
    """Thoning curve fit to GML discrete sample data."""
    if "sample_type" not in kwargs:
        if site.lower() == "mbo":
            sample_type = "pfp"
        elif site.lower() == "uta":
            sample_type = "flask"
        else:
            raise ValueError(f"Unsupported site for GML background: {site}")
    else:
        sample_type = kwargs.pop("sample_type")
    gml = GMLDiscrete(specie=specie, site=site, sample_type=sample_type)

    background = gml.thoning_curve(smooth_time=obs_times, **kwargs)
    background.name = "concentration"
    background.index.name = "obs_time"
    return background / 1000  # convert from ppb to ppm


def get_ct_stilt_background(
    obs_times,
    csv_path,
    value_col: str = "ct_ch4_ppm",
    utc_offset: int = UTC_OFFSET,
) -> pd.Series:
    """
    CarbonTracker-STILT endpoint background [ppm], joined to obs by local date.

    Reads the daily CT-STILT background product (built by sampling the
    CarbonTracker-CH4 field at STILT trajectory endpoints -- see
    ``lair.noaa.CarbonTracker.background`` + PYSTILT's ``particles.stilt.endpoints()``) and
    aligns it to ``obs_times`` (naive UTC) by their local date, ``utc_offset`` hours from
    UTC: the product's ``obs_time`` is the local date, so every obs of one local day gets
    that day's background, as the inversion's daily grouping expects. ``csv_path`` is
    passed explicitly (e.g. via ``background_kwargs``) so the package stays decoupled from
    any workspace layout. Obs whose date is absent from the product get NaN.
    """
    ct = pd.read_csv(csv_path)
    day = pd.to_datetime(ct["obs_time"], utc=True).dt.tz_localize(None).dt.normalize()
    daily = pd.Series(ct[value_col].to_numpy(), index=day)
    obs_times = pd.DatetimeIndex(obs_times)
    background = pd.Series(
        daily.reindex(local_time(obs_times, utc_offset).normalize()).to_numpy(),
        index=obs_times,
        name="concentration",
    )
    background.index.name = "obs_time"
    return background  # CSV is already ppm
