"""Background (upwind) CH4 for the inversion: rolling baseline, NOAA GML or CT-STILT."""

import datetime as dt
from functools import cached_property
from pathlib import Path

import pandas as pd
from lair import noaa
from lair.background import rolling_baseline, thoning

from slv import get_data_dir
from slv.domain import UTC_OFFSET
from slv.inversion.covariances import normalize_duration
from slv.inversion.data import _load_tower_ch4, split_sites
from slv.measurements import aggregate_obs


def get_slv_background(
    background: str,
    obs_times,
    sites: list[str],
    site_config: pd.DataFrame,
    time_range: tuple,
    num_processes: int = 1,
    filter_pcaps: bool = False,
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
            num_processes=num_processes,
            filter_pcaps=filter_pcaps,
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
        return get_ct_stilt_background(obs_times=obs_times, **kwargs)
    else:
        raise ValueError(f"Unsupported background: {background}")


def get_rolling_background(
    sites: list[str],
    site_config: pd.DataFrame,
    time_range: tuple,
    num_processes: int = 1,
    filter_pcaps: bool = True,
    baseline_window: str = "14d",
    min_periods: int = int(24 * 3.5),
    background_sites: list[str] | None = None,
) -> pd.Series:
    """
    Hourly rolling 1st-percentile baseline, averaged over the stationary sites.

    The baseline comes from the towers: mobile sites in ``sites`` are left out (a train
    sampling the urban core is not a background site, and its per-grid-point rows do not
    form one hourly series). ``background_sites`` picks the sites explicitly instead, e.g.
    towers for a TRAX-only inversion (``background_kwargs={"background_sites": [...]}``).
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
        num_processes,
        UTC_OFFSET,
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


def user_gml_dir() -> Path:
    """``$SLV_USER_DATA_DIR/gml``: where slv keeps the NOAA GML files it downloads."""
    return get_data_dir("SLV_USER_DATA_DIR") / "gml"


def lair_gml_dir() -> Path | None:
    """
    The directory of lair's NOAA GML data (the shared group copy), named by
    ``lair.noaa.GML_DIR_ENV`` (``$LAIR_GML_DIR``); None if unset.
    """
    try:
        return get_data_dir(noaa.GML_DIR_ENV)
    except ValueError:
        return None


class GMLDiscrete(noaa.GMLData):
    """
    NOAA GML discrete sample data with QC filtering and Thoning curve support.

    The file is read from :func:`user_gml_dir` if it is there, else from lair's group copy
    (:func:`lair_gml_dir`); if neither has it (or ``refresh``) it is downloaded over FTP
    into :func:`user_gml_dir`, never into the shared group directory. Compute nodes have
    no outbound network, so fetch a new file once on a login node
    (``GMLDiscrete("ch4", "mbo", sample_type="pfp", refresh=True)``). ``gml_dir`` pins
    one directory instead.
    """

    def __init__(
        self,
        specie: str,
        site: str,
        value_col: str = "value",
        include_preliminary: bool = True,
        gml_dir: str | Path | None = None,
        refresh: bool = False,
        **kwargs,
    ):
        if gml_dir is None:
            gml_dir = self._find(specie, site, refresh, **kwargs)
        super().__init__(specie=specie, site=site, gml_dir=gml_dir, **kwargs)

        if refresh or not self.filepath.exists():
            self.directory.mkdir(parents=True, exist_ok=True)
            try:
                self.download()
            except Exception as e:  # ftplib / socket errors
                raise RuntimeError(
                    f"Could not download {self.filename} from NOAA GML ({e}). Compute "
                    "nodes have no outbound network: fetch it once on a login node "
                    f"with GMLDiscrete({specie!r}, {site!r}, ..., refresh=True)."
                ) from e

        # Drop bad data
        flags = "..P" if include_preliminary else None
        raw = noaa.GMLData.apply_qaqc(self.data, flags=flags)
        assert isinstance(raw, pd.DataFrame)  # a GML text file is read as a frame
        self._raw = raw

        # Extract value column
        # lair types `data` as a frame; here it is the one column, a Series.
        # pyrefly: ignore[bad-assignment]
        self.data = raw.rename(columns={value_col: specie.upper()})[specie.upper()]

    @staticmethod
    def _find(specie, site, refresh, **kwargs) -> Path:
        """
        The directory to read from: the user cache, else the group copy, else the user
        cache (to download into).
        """
        try:
            user = user_gml_dir()
        except ValueError:
            user = None
        dirs = [d for d in (user, lair_gml_dir()) if d is not None]
        if not refresh:
            for d in dirs:
                probe = noaa.GMLData(specie=specie, site=site, gml_dir=d, **kwargs)
                if probe.filepath.exists():
                    return d
        if user is None:
            raise ValueError(
                f"No NOAA GML file for {specie} at {site} in {lair_gml_dir()}; set "
                "SLV_USER_DATA_DIR so it can be downloaded there."
            )
        return user

    @cached_property
    def latitude(self) -> float:
        """Latitude of the sampling site."""
        return self._raw.latitude.values[0]

    @cached_property
    def longitude(self) -> float:
        """Longitude of the sampling site."""
        return self._raw.longitude.values[0]

    def thoning_curve(
        self, smooth_time: list[dt.datetime] | None = None, **kwargs
    ) -> pd.Series:
        """
        Thoning curve fit to the discrete sample data.

        Parameters
        ----------
        smooth_time : list[dt.datetime] | None
            Times to evaluate the smooth curve at. If None, use the data times.
        **kwargs : dict
            Additional arguments to pass to the Thoning filter.

        Returns
        -------
        pd.Series
            Smoothed curve.
        """
        data = self.data
        assert isinstance(data, pd.Series)  # the value column (see `__init__`)
        return thoning(data, smooth_time=smooth_time, **kwargs)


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
    **kwargs,
) -> pd.Series:
    """
    CarbonTracker-STILT endpoint background [ppm], joined to obs by UTC date.

    Reads the daily CT-STILT background product (built by sampling the
    CarbonTracker-CH4 field at STILT trajectory endpoints -- see
    ``lair.noaa.CarbonTracker.background`` + PYSTILT's ``particles.stilt.endpoints()``) and
    aligns it to ``obs_times`` by date. ``csv_path`` is passed explicitly (e.g. via
    ``background_kwargs``) so the package stays decoupled from any workspace layout.
    Obs whose date is absent from the product get NaN.
    """
    ct = pd.read_csv(csv_path)
    day = pd.to_datetime(ct["obs_time"], utc=True).dt.tz_localize(None).dt.normalize()
    daily = pd.Series(ct[value_col].to_numpy(), index=day)
    obs_times = pd.DatetimeIndex(obs_times)
    background = pd.Series(
        daily.reindex(obs_times.normalize()).to_numpy(),
        index=obs_times,
        name="concentration",
    )
    background.index.name = "obs_time"
    return background  # CSV is already ppm
