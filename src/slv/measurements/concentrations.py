"""Load trace-gas concentrations for SLV sites (UATAQ via uataq, DAQ from files)."""

import warnings
from pathlib import Path

import pandas as pd
import uataq
from uataq.timerange import TimeRange

from slv import get_data_dir
from slv._time import local_time
from slv.domain import UTC_OFFSET
from slv.measurements import instruments
from slv.measurements.mobile import merge_with_gps
from slv.measurements.pollutants import normalize_pollutant
from slv.measurements.sites import load_site_config
from slv.meteorology.pcaps import filter_pcap_events


def _daq_month(path: Path) -> pd.Period:
    """The month of a DAQ file, from its name (``YYYY_MM_<lvl>.dat``)."""
    return pd.Period(path.name[:7].replace("_", "-"), freq="M")


def _filter_times(
    obs: pd.DataFrame, subset_hours: list[int] | None, filter_pcaps: bool
) -> pd.DataFrame:
    """
    The rows of ``obs`` in ``subset_hours`` (local standard time, its ``Time_local``)
    and, with ``filter_pcaps``, outside PCAP events, as :func:`load_concentrations` keeps them.
    """
    if subset_hours is not None:
        obs = obs[obs["Time_local"].dt.hour.isin(subset_hours)]
    if filter_pcaps and not obs.empty:
        obs = filter_pcap_events(obs.set_index("Time_UTC")).reset_index()
    return obs


def load_concentrations(
    pollutants: list[str] | str,
    orgs: list[str] | str | None = None,
    sites: list[str] | str | None = None,
    time_range: TimeRange | tuple | None = None,
    site_config: pd.DataFrame | None = None,
    include_location: bool = False,
    valid_range: dict[str, tuple[float, float]] | None = None,
    valid_flags: dict[str, set] | None = None,
    subset_hours: list[int] | None = None,
    filter_pcaps: bool = False,
    workers: int = 1,
    mobile_kwargs: dict | None = None,
    utc_offset: int = UTC_OFFSET,
) -> pd.DataFrame:
    """
    Concentrations for the requested sites in one long table.

    Each site's instruments (``site_config["instruments"]``) are read at the calibrated
    level (qaqc for instruments flagged uncalibrated): UATAQ sites through
    ``uataq.read_data``, DAQ Picarro G2307 sites from the files under
    ``$SLV_DAQ_DIR``. Concentration columns are renamed to the pollutant name and
    cleaned (:func:`~.normalize_pollutant`). Mobile sites are
    merged with their GPS (:func:`~.merge_with_gps`). An
    site or instrument that cannot be read (no instruments, an unknown instrument, files
    missing or unreadable, no data) is skipped with a ``UserWarning``; any other error in
    a reader is raised.

    Parameters
    ----------
    pollutants : str or list of str
        E.g. ``"CH4"``.
    orgs : str or list of str, optional
        Take every site of these organizations when ``sites`` is not given.
    sites : str or list of str, optional
        Site names (case-insensitive).
    time_range : TimeRange or tuple, optional
        Period to read.
    site_config : pd.DataFrame, optional
        Default :func:`~slv.measurements.sites.load_site_config`.
    include_location : bool
        Add ``latitude``, ``longitude`` and ``height`` (the inlet, m above ground);
        forced on when a site is mobile, which also adds ``is_mobile`` and the GPS
        ``altitude_msl`` (m above sea level).
    valid_range : dict, optional
        Pollutant -> ``(min, max)``; values outside become NaN.
    valid_flags : dict, optional
        Pollutant -> QC flag values to keep.
    subset_hours : list of int, optional
        Keep these local standard-time hours.
    filter_pcaps : bool
        Drop obs during persistent cold-air pool events.
    workers : int
        Processes for the uataq reads (uataq calls its keyword ``num_processes``).
    mobile_kwargs : dict, optional
        Passed to :func:`~.merge_with_gps`.
    utc_offset : int
        Hours from UTC to local standard time (the ``Time_local`` column).

    Returns
    -------
    pd.DataFrame
        One row per record: ``Time_UTC``, ``Time_local``, ``site``, ``org``,
        ``instrument``, one column per pollutant, and the location columns when
        requested. Sorted by time and site.

    Raises
    ------
    ValueError
        Neither ``sites`` nor ``orgs`` is given, a site is not in ``site_config``, or
        nothing loaded.
    """
    if site_config is None:
        site_config = load_site_config()

    if isinstance(pollutants, str):
        pollutants = [pollutants]

    if isinstance(orgs, str):
        orgs = [orgs]

    if sites is None:
        if orgs is None:
            raise ValueError("Must provide at least one of orgs or sites.")
        else:
            in_orgs = site_config["organization"].isin(orgs)
            sites = [str(s) for s in site_config.index[in_orgs]]
    else:
        if isinstance(sites, str):
            sites = [sites]
        sites = [s.lower() for s in sites]
        unknown = [s for s in sites if s not in site_config.index]
        if unknown:
            raise ValueError(
                f"Sites {unknown} are not in site_config; known sites: "
                f"{sorted(site_config.index.unique())}"
            )

    time_range = TimeRange(time_range)

    # Initial loop through sites to determine if any are mobile
    has_mobile = False
    for s in sites:
        if s in site_config.index and site_config.at[s, "type"] == "mobile":
            has_mobile = True

            # force include_location to True if any site is mobile
            include_location = True

    site_dfs: list[pd.DataFrame] = []
    for site in sites:
        config = site_config.loc[site]
        if isinstance(config, pd.DataFrame):
            config = config.iloc[0]

        org = config["organization"]
        site_type = config["type"]
        if org == "UWY":
            warnings.warn(
                f"{site}: the Wyoming mobile lab is not loaded here; read its files "
                "with slv.measurements.mobile.wyoming. Skipping.",
                stacklevel=2,
            )
            continue
        if pd.isna(config["instruments"]):
            warnings.warn(
                f"No instruments configured for site {site}. Skipping.", stacklevel=2
            )
            continue
        instrument_list = config["instruments"].split()

        inst_dfs: list[pd.DataFrame] = []
        for instr_name in instrument_list:
            # Find instrument class
            instr_class = instruments.REGISTRY.get(instr_name)
            if instr_class is None:
                warnings.warn(
                    f"Instrument {instr_name} not recognized for site {site}. Skipping.",
                    stacklevel=2,
                )
                continue

            # Check if instrument supports any of the requested pollutants
            supported_pollutants = [
                pol for pol in pollutants if pol in instr_class.pollutants
            ]
            if not supported_pollutants:
                warnings.warn(
                    f"Instrument {instr_name} does not support any requested "
                    f"pollutants for site {site}. Skipping.",
                    stacklevel=2,
                )
                continue

            # Load data based on organization and instrument
            lvl = "calibrated" if instr_class.calibrated else "qaqc"

            # --- UATAQ ---
            if org == "UATAQ":
                try:
                    df = uataq.read_data(
                        site,
                        instruments=instr_name,
                        lvl=lvl,
                        time_range=time_range,
                        num_processes=workers,
                    )[instr_name].reset_index()
                except (
                    FileNotFoundError,
                    KeyError,
                    ValueError,
                    uataq.errors.ReaderError,
                ) as e:
                    warnings.warn(
                        f"Failed to load {instr_name} for {site}: {e}", stacklevel=2
                    )
                    continue
                if instr_name.startswith("lgr_ugga") and "ID_CO2" in df.columns:
                    # the LGR files have no ID_H2O: H2O is blanked where CO2 is
                    df["ID_H2O"] = df["ID_CO2"]

            # -- DAQ with Picarro G2307 ---
            elif org == "DAQ" and instr_name == "picarro_g2307":
                data_dir = (
                    Path(get_data_dir("SLV_DAQ_DIR")) / "formaldehyde_methane/data"
                )
                pattern = f"{site}/picarro_g2307/{lvl}/*.dat"
                # one file a month, named YYYY_MM_<lvl>.dat: parse only the months in range
                start, stop = time_range.start, time_range.stop
                files = [
                    f
                    for f in data_dir.rglob(pattern)
                    if (start is None or _daq_month(f) >= pd.Period(start, "M"))
                    and (stop is None or _daq_month(f) <= pd.Period(stop, "M"))
                ]
                if not files:
                    warnings.warn(
                        f"No DAQ files found for {site}. Skipping instrument "
                        f"{instr_name}.",
                        stacklevel=2,
                    )
                    continue
                df = pd.concat(
                    [pd.read_csv(f, parse_dates=["Time_UTC"]) for f in files]
                )
                if time_range is not None:
                    df = df.set_index("Time_UTC").sort_index()
                    df = df.loc[time_range.start : time_range.stop].reset_index()

                # ID column is built from CH4
                df = df.rename(
                    columns={
                        "ID": "ID_CH4",
                    }
                )
                df["ID_H2CO"] = df["ID_CH4"]

            else:
                warnings.warn(
                    f"Unknown org/instrument combo for site {site}: {org}/{instr_name}. "
                    "Skipping.",
                    stacklevel=2,
                )
                continue

            if df.empty:
                warnings.warn(
                    f"No data for {site} instrument {instr_name}. Skipping.",
                    stacklevel=2,
                )
                continue

            df["Time_UTC"] = pd.to_datetime(df["Time_UTC"])
            df["instrument"] = instr_name

            # Normalize columns for each supported pollutant
            loaded_pollutants = []
            for pol in supported_pollutants:
                pol_range = valid_range.get(pol) if valid_range else None
                pol_flags = valid_flags.get(pol) if valid_flags else None
                conc_col = instr_class.pollutants[pol]
                if conc_col in df.columns:
                    df = df.rename(columns={conc_col: pol})
                if pol not in df.columns:
                    warnings.warn(
                        f"No {pol} column in {lvl} data for {site} instrument "
                        f"{instr_name}. Skipping {pol}.",
                        stacklevel=2,
                    )
                    continue
                df[pol] = normalize_pollutant(df, pol, pol_range, pol_flags)
                loaded_pollutants.append(pol)

            if not loaded_pollutants:
                continue

            # Drop rows where all pollutants are NaN
            df = df.dropna(subset=loaded_pollutants, how="all")

            inst_dfs.append(df)

        if inst_dfs:
            # Combine instruments for this site
            site_obs = pd.concat(inst_dfs, ignore_index=True)

            if site_type == "mobile":
                # For mobile sites, attempt to merge with GPS data
                site_obs = merge_with_gps(
                    site=site,
                    org=org,
                    obs=site_obs,
                    time_range=time_range,
                    workers=workers,
                    **mobile_kwargs if mobile_kwargs is not None else {},
                ).rename(
                    columns={
                        "Latitude_deg": "latitude",
                        "Longitude_deg": "longitude",
                        "Altitude_msl": "altitude_msl",
                    }
                )

            elif include_location:
                # For stationary sites, add location from config
                site_obs["latitude"] = config["latitude"]
                site_obs["longitude"] = config["longitude"]

            if site_type == "mobile" or include_location:
                # Add height above ground column
                site_obs["height"] = config["height_agl"]

            if has_mobile:
                # Add is_mobile column
                site_obs["is_mobile"] = site_type == "mobile"

            site_obs["site"] = site
            site_obs["org"] = org

            site_dfs.append(site_obs)

    if not site_dfs:
        raise ValueError("No data loaded for any requested sites/instruments.")

    # Combine all sites into single DataFrame
    obs = pd.concat(site_dfs, ignore_index=True)
    obs = obs.sort_values(["Time_UTC", "site"]).reset_index(drop=True)

    # Local standard time (the column keeps its MST name)
    # TODO any easy way to get Local Standard Time offset for each site?
    obs["Time_local"] = local_time(obs.Time_UTC, utc_offset)

    obs = _filter_times(obs, subset_hours, filter_pcaps)

    # Keep only requested columns
    column_order = (
        ["Time_UTC", "Time_local", "site", "org", "instrument"]
        + pollutants
        + ["is_mobile", "latitude", "longitude", "height", "altitude_msl"]
    )
    columns_to_keep = [c for c in column_order if c in obs.columns]
    obs = obs[columns_to_keep]

    # Force cols to numeric if possible
    for col in obs.columns:
        if col not in [
            "Time_UTC",
            "Time_local",
            "site",
            "org",
            "instrument",
            "is_mobile",
        ]:
            try:
                obs[col] = pd.to_numeric(obs[col], errors="raise")
            except Exception as e:
                warnings.warn(
                    f"Could not convert column {col} to numeric ({e}); keeping it as text.",
                    stacklevel=2,
                )

    return obs
