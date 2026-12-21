"""
The georeferenced TRAX CH4 observation record: build it from the pipeline levels,
tag every row with calibration provenance and location, cache it, and load it with a
location filter.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import uataq

from slv import get_data_dir
from slv._files import replacing
from slv.measurements.mobile.calibration import (
    apply_epoch_offset,
    epoch_offset_column,
    filter_cal_source,
    load_trax_uncalibrated_windows,
    select_uncalibrated,
)
from slv.measurements.mobile.gps import merge_with_gps, sort_by_time
from slv.measurements.mobile.location import (
    _location_states,
    filter_location,
    label_trax_location,
)
from slv.measurements.mobile.qc import (
    DROPOUT_WINDOW_MIN,
    LOW_PRESSURE_BAND,
    PRESSURE_BAND,
    SLOPE_TOL,
    apply_dropout_rule,
    apply_low_pressure_rule,
    apply_pressure_rule,
    apply_slope_guard,
    dropout_times,
    recover_hot_rows,
)


def _read_support(site, instrument, time_range, workers) -> pd.DataFrame:
    """
    Unvalidated qaqc columns the rules need: CH4 as reported, flag, cavity pressure, ID.

    Deliberately skips :func:`~.normalize_pollutant`: the dropout rule
    has to see the sub-1.70 ppm rows that validation removes, and the pressure rule has to see
    rows whose ``-63`` was overwritten by ``-64``.
    """
    try:
        df = uataq.read_data(
            site,
            instruments=instrument,
            level="qaqc",
            time_range=time_range,
            workers=workers,
        )[instrument]
    except (FileNotFoundError, KeyError, ValueError, uataq.errors.ReaderError) as exc:
        print(f"  no {instrument} qaqc support: {exc!r}", flush=True)
        return pd.DataFrame(
            {
                "Time_UTC": pd.to_datetime([]),
                "CH4_raw": pd.Series(dtype=float),
                "QAQC_Flag": pd.Series(dtype=float),
                "Cavity_P_torr": pd.Series(dtype=float),
                "ID_CH4": pd.Series(dtype=float),
            }
        )
    if "Time_UTC" not in df.columns:
        df = df.reset_index()
    df = df.rename(columns={"Internal_P_torr": "Cavity_P_torr", "CH4d_ppm": "CH4_raw"})
    for c in ("CH4_raw", "QAQC_Flag", "Cavity_P_torr", "ID_CH4"):
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    return pd.DataFrame(
        df[["Time_UTC", "CH4_raw", "QAQC_Flag", "Cavity_P_torr", "ID_CH4"]]
    ).reset_index(drop=True)


def _pressure_series(support: pd.DataFrame) -> pd.Series:
    """Cavity pressure indexed by ``Time_UTC`` (for :func:`apply_pressure_rule`)."""
    if support.empty:
        return pd.Series(dtype=float)
    s = support.dropna(subset=["Cavity_P_torr"]).drop_duplicates("Time_UTC")
    return pd.Series(
        s["Cavity_P_torr"].to_numpy(), index=pd.to_datetime(s["Time_UTC"]).to_numpy()
    )


def _read_lgr(
    site,
    instrument,
    lvl,
    value_col,
    time_range,
    workers,
    keep: tuple[str, ...] = (),
    valid_flags: set | None = None,
) -> pd.DataFrame:
    """
    Read one LGR level via uataq, validate CH4, return Time_UTC + CH4 (+ ``keep`` columns).

    Only the needed columns are retained, so the full-width uataq frame is released as soon
    as this returns.
    """
    from slv.measurements.pollutants import normalize_pollutant

    df = uataq.read_data(
        site,
        instruments=instrument,
        level=lvl,
        time_range=time_range,
        workers=workers,
    )[instrument]
    if "Time_UTC" not in df.columns:
        df = df.reset_index()
    # uataq names the cavity pressure Internal_P_torr; the pipeline files say Cavity_P_torr
    df = df.rename(columns={value_col: "CH4", "Internal_P_torr": "Cavity_P_torr"})
    df["CH4"] = normalize_pollutant(df, "CH4", valid_flags=valid_flags)
    cols = ["Time_UTC", "CH4", *[c for c in keep if c in df.columns]]
    return pd.DataFrame(df[cols]).reset_index(drop=True)


def _build_chunk(
    site,
    t0,
    t1,
    workers,
    windows,
    classify,
    low_pressure,
    slope_tol,
    gps_kwargs,
    last=True,
    pressure_band=PRESSURE_BAND,
    dropout_window=DROPOUT_WINDOW_MIN,
    recover_hot=True,
):
    """
    One time chunk of :func:`~.build_trax_obs` (see there); returns a plain DataFrame.

    uataq time ranges include both ends, so unless this is the ``last`` chunk, LGR rows at
    exactly ``t1`` are left to the next chunk.
    """
    from slv.measurements.pollutants import defaults

    time_range = (t0, t1)
    empty = pd.DataFrame(
        {"Time_UTC": pd.to_datetime([]), "CH4": pd.Series(dtype=float)}
    )
    print(
        f"[{t0:%Y-%m-%d} -> {t1:%Y-%m-%d}] qaqc support (dropouts, pressure) ...",
        flush=True,
    )
    # the support reaches past the chunk by the dropout window, so a dropout just
    # before t0 (or after t1) still masks this chunk's rows next to it
    pad = pd.Timedelta(minutes=dropout_window or 0)
    support_range = (t0 - pad, t1 + pad)
    support = pd.concat(
        [
            _read_support(site, "lgr_ugga", support_range, workers),
            _read_support(site, "lgr_ugga_manual_cal", support_range, workers),
        ],
        ignore_index=True,
    )
    drops = dropout_times(support) if dropout_window is not None else None

    print(f"[{t0:%Y-%m-%d} -> {t1:%Y-%m-%d}] calibrated LGR ...", flush=True)
    try:
        cal = _read_lgr(
            site,
            "lgr_ugga",
            "calibrated",
            "CH4d_ppm_cal",
            time_range,
            workers,
            keep=("CH4d_m", "CH4d_b", "QAQC_Flag"),
        )
    except (FileNotFoundError, KeyError, ValueError, uataq.errors.ReaderError) as exc:
        # only a missing or unreadable file is "no data"; an error in the rules below
        # must stop the build, not empty the chunk
        print(f"  no calibrated LGR data: {exc!r}", flush=True)
        cal = empty.assign(cal_source="pipeline")
    else:
        hot = recover_hot_rows(cal, support) if recover_hot else empty
        # before the slope guard: a recovered row is the reading over the same fitted slope,
        # so a slope the guard rejects miscalibrates it as much as a calibrated row
        cal.loc[hot.index, "CH4"] = hot["CH4"]
        cal = apply_slope_guard(cal, slope_tol)
        cal = cal.loc[cal.CH4.notna(), ["Time_UTC", "CH4"]].assign(
            cal_source="pipeline"
        )
        if len(hot):
            print(f"  recovered {len(hot):,} flag -64 rows (hot cavity)", flush=True)

    print(f"[{t0:%Y-%m-%d} -> {t1:%Y-%m-%d}] manual-cal LGR ...", flush=True)
    flags = {0, 1, 2, *defaults["CH4"]["valid_flags"]}
    if low_pressure is not None:
        flags.add(-63)
    try:
        man = _read_lgr(
            site,
            "lgr_ugga_manual_cal",
            "qaqc",
            "CH4d_ppm",
            time_range,
            workers,
            keep=("QAQC_Flag", "Cavity_P_torr"),
            valid_flags=flags,
        )
    except (FileNotFoundError, KeyError, ValueError, uataq.errors.ReaderError) as exc:
        print(f"  no manual-cal LGR data: {exc!r}", flush=True)
        man = empty.assign(cal_source="manual_cal")
    else:
        if "QAQC_Flag" in man.columns and "Cavity_P_torr" in man.columns:
            man = apply_low_pressure_rule(man, low_pressure)
        man = man[man.CH4.notna()].assign(cal_source="manual_cal")
        man = man[
            [
                "Time_UTC",
                "CH4",
                "cal_source",
                *(["low_pressure"] if "low_pressure" in man else []),
            ]
        ]

    parts = [cal, man]
    for i, (start, end) in enumerate(
        zip(windows["start"], windows["end"], strict=True)
    ):
        ws, we = max(start, t0), min(end, t1)
        if ws >= we:
            continue
        print(
            f"[{t0:%Y-%m-%d} -> {t1:%Y-%m-%d}] uncalibrated window {ws.date()} -> {we.date()} ...",
            flush=True,
        )
        try:
            q = _read_lgr(site, "lgr_ugga", "qaqc", "CH4d_ppm", (ws, we), workers)
        except (
            FileNotFoundError,
            KeyError,
            ValueError,
            uataq.errors.ReaderError,
        ) as exc:
            print(f"  no qaqc LGR data for the window: {exc!r}", flush=True)
            continue
        parts.append(
            select_uncalibrated(q, windows.iloc[[i]], exclude_times=cal.Time_UTC)
        )

    # stable sort: of rows sharing a time the first kept is the higher-priority source, in
    # the order of ``parts`` (pipeline > manual_cal > uncalibrated)
    obs = pd.concat(parts, ignore_index=True).sort_values("Time_UTC", kind="stable")
    obs = obs.drop_duplicates("Time_UTC", keep="first").rename(
        columns={"CH4": "CH4_ppm"}
    )
    if "low_pressure" in obs.columns:
        obs["low_pressure"] = obs["low_pressure"].fillna(False).astype(bool)
    else:
        obs["low_pressure"] = False
    if not last:
        obs = obs[obs["Time_UTC"] < t1]

    n0 = len(obs)
    obs = apply_pressure_rule(obs, _pressure_series(support), pressure_band)
    n1 = len(obs)
    if drops is not None and dropout_window is not None:  # both or neither
        obs = apply_dropout_rule(obs, drops, dropout_window)
    if n0:
        print(
            f"  pressure rule dropped {n0 - n1:,}; dropout rule dropped {n1 - len(obs):,}",
            flush=True,
        )
    obs["epoch_offset_ppm"] = epoch_offset_column(obs["Time_UTC"]).to_numpy()
    del parts, cal, man, support
    if obs.empty:
        return obs

    data = merge_with_gps(
        site,
        "UATAQ",
        obs,
        time_range=time_range,
        workers=workers,
        **gps_kwargs,
    )
    if classify:
        print(f"[{t0:%Y-%m-%d} -> {t1:%Y-%m-%d}] classifying location ...", flush=True)
        data = label_trax_location(
            data, site=site, time_range=time_range, workers=workers
        )
    return data


def build_trax_obs(
    site: str = "trx01",
    time_range=None,
    workers: int = 1,
    windows: pd.DataFrame | None = None,
    classify: bool = True,
    low_pressure: tuple[float, float] | None = LOW_PRESSURE_BAND,
    slope_tol: float | None = SLOPE_TOL,
    pressure_band: tuple[float, float] | None = PRESSURE_BAND,
    dropout_window: int | None = DROPOUT_WINDOW_MIN,
    recover_hot: bool = True,
    chunk: str = "YS",
    **gps_kwargs,
) -> gpd.GeoDataFrame:
    """
    Build the georeferenced TRAX CH4 record from the pipeline levels.

    Sources, each tagged in ``cal_source`` (see ``CAL_SOURCES``):
    ``lgr_ugga`` calibrated → ``pipeline``; ``lgr_ugga_manual_cal`` qaqc → ``manual_cal``;
    ``lgr_ugga`` qaqc inside the uncalibrated windows (default: the packaged table) →
    ``uncalibrated``. QC via :func:`~.normalize_pollutant` (flags {0,1,2,-64,-140}, ID −10,
    valid range). Manual-cal rows flagged −63 (cavity pressure outside 135–145 torr) are kept
    when the pressure is inside ``low_pressure`` (default :data:`~.LOW_PRESSURE_BAND`), and
    every manual-cal row whose measured pressure is inside that band and outside 135–145 torr is
    tagged ``low_pressure=True``, whatever its flag; a manual-cal row whose pressure is outside
    both is dropped, whatever its flag (:func:`~.apply_low_pressure_rule`);
    ``low_pressure=None`` drops the −63 rows and those outside 135–145 torr, and tags none.
    Pipeline-calibrated rows whose slope deviates more than ``slope_tol`` from the day's median
    slope, or from 1 where that median is itself more than ``slope_tol`` from 1,
    are dropped (:func:`~.apply_slope_guard`; one bad reference period
    otherwise miscalibrates the next hour by 20–100 %), the hot-cavity rows that
    :func:`~.recover_hot_rows` brings back included. Then merged with *every* GPS fix by :func:`~.merge_with_gps` (no route buffer,
    no storage-yard removal) and, with ``classify``, labelled per minute by
    :func:`~.label_trax_location` (``state``, ``indoor``, ``yard_name``) so that the location
    filter is applied at load time (:func:`~.load_trax_obs`). Pass ``routes`` /
    ``storage_polygon`` in ``gps_kwargs`` to restore the old pre-filtering.

    ``workers`` is the number of processes that read the pipeline files and, in
    the location step, that read the GPS files and measure the fixes' distance to the
    track and the yards (:func:`~.label_trax_location`).

    The archive is processed in ``chunk``-sized pieces (pandas offset alias, default one
    year) so that only one chunk of full-width pipeline files is in memory at a time (the
    whole-archive read peaked at 250 GB). Still heavy — run on a compute node.

    Parameters
    ----------
    site : str
        The TRAX site.
    time_range : tuple, optional
        The span to build; default 2014-12-01 to the end of today (UTC).
    workers : int
        Processes for the file reads and the distance step.
    windows : pd.DataFrame, optional
        The uncalibrated windows; default :func:`~.load_trax_uncalibrated_windows`.
    classify : bool
        Label every row's location (:func:`~.label_trax_location`).
    low_pressure : tuple of float or None
        The cavity-pressure band [torr] of the low-pressure rule
        (:func:`~.apply_low_pressure_rule`); ``None`` drops every −63 row and every
        manual-cal row outside :data:`~.PRESSURE_BAND`, and tags none.
    slope_tol : float or None
        The slope guard's tolerance (:func:`~.apply_slope_guard`); ``None`` turns it off.
    pressure_band : tuple of float or None
        Pipeline and uncalibrated rows whose cavity pressure [torr] is outside it are
        dropped (:func:`~.apply_pressure_rule`); ``None`` keeps them.
    dropout_window : int or None
        Minutes either side of a laser dropout that are dropped
        (:func:`~.apply_dropout_rule`); ``None`` keeps them.
    recover_hot : bool
        Calibrate the hot-cavity rows the pipeline blanked (:func:`~.recover_hot_rows`).
    chunk : str
        The pandas offset alias of the pieces built one at a time.
    **gps_kwargs
        Passed to :func:`~.merge_with_gps`.

    Returns
    -------
    GeoDataFrame
        One row per CH4 reading, with its position, ``cal_source``, ``low_pressure`` and,
        with ``classify``, the location columns.
    """
    if windows is None:
        windows = load_trax_uncalibrated_windows()
    gps_kwargs.setdefault("routes", False)
    gps_kwargs.setdefault("storage_polygon", False)

    if time_range is None:
        t0 = pd.Timestamp("2014-12-01")
        t1 = pd.Timestamp.now("UTC").tz_localize(None).ceil("D")
    else:
        t0, t1 = (pd.Timestamp(t) for t in time_range)
    edges = pd.date_range(t0, t1, freq=chunk)
    edges = pd.DatetimeIndex([t0, *edges[(edges > t0) & (edges < t1)], t1])

    parts = []
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        part = _build_chunk(
            site,
            a,
            b,
            workers,
            windows,
            classify,
            low_pressure,
            slope_tol,
            gps_kwargs,
            last=b == edges[-1],
            pressure_band=pressure_band,
            dropout_window=dropout_window,
            recover_hot=recover_hot,
        )
        if len(part):
            parts.append(pd.DataFrame(part))
    data = pd.concat(parts, ignore_index=True) if parts else _empty_obs(classify)
    return gpd.GeoDataFrame(
        data,
        geometry=gpd.points_from_xy(data.Longitude_deg, data.Latitude_deg),
        crs="EPSG:4326",
    )


def _empty_obs(classify: bool) -> pd.DataFrame:
    """The columns :func:`~.build_trax_obs` always returns, with no rows."""
    cols = {
        "Time_UTC": "datetime64[ns]",
        "CH4_ppm": float,
        "cal_source": object,
        "low_pressure": bool,
        "epoch_offset_ppm": float,
        "Latitude_deg": float,
        "Longitude_deg": float,
    }
    if classify:
        cols |= {"state": object, "indoor": "boolean", "yard_name": object}
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in cols.items()})


#: ``build_trax_obs`` arguments that ``load_trax_obs`` may be given while it reads the
#: cache: they change no value of the record it holds.
_CACHE_READ_KWARGS = frozenset({"site", "workers"})


def load_trax_obs(
    cache: str | Path | None = None,
    include_uncalibrated: bool = True,
    include_low_pressure: bool = True,
    epoch_offset: bool = True,
    location: str | tuple[str, ...] | None = "on_track",
    rebuild: bool = False,
    time_range: tuple | None = None,
    **build_kwargs,
) -> gpd.GeoDataFrame:
    """
    Load the cached TRAX CH4 record (``$SLV_USER_DATA_DIR/trax/obs.parquet``), building it if needed.

    ``include_uncalibrated=False`` drops the tank-out windows so their effect can be tested;
    the ``cal_source`` column is always present for finer filtering. ``location`` selects
    where the train was (``LOCATION_SETS``): ``"on_track"`` (default) keeps
    route / line / stopped, ``"outdoor"`` also keeps yard-parked minutes, ``"all"`` keeps
    everything (indoor shed air and untrusted positions included); the ``state``,
    ``indoor`` and ``yard_name`` columns are always present. ``include_low_pressure=False``
    drops the manual-cal rows measured at low cavity pressure (``low_pressure`` column,
    see :func:`~.build_trax_obs`). ``time_range=(start, end)`` reads only ``start <= Time_UTC <
    end`` from the cache (a parquet row-group filter: the file is time-ordered, so one year
    of the 92 M rows costs a few seconds and a few GB rather than the whole record).
    The default cache holds trx01's record: another ``site`` (in ``build_kwargs``) raises
    ``ValueError`` unless it is given its own ``cache``.

    ``CH4_ppm`` is corrected by the analyzer-epoch offset (``epoch_offset=False`` leaves it
    as stored): ``epoch_offset_applied_ppm`` holds the offset that was subtracted and
    ``epoch_offset_ppm`` is 0, whereas ``obs.parquet`` itself is uncorrected
    (see :func:`~.apply_epoch_offset`).

    ``build_kwargs`` are the settings of :func:`~.build_trax_obs` (``slope_tol``,
    ``low_pressure``, ``recover_hot``, ...). They take effect only when the cache is built,
    and the file does not record which settings built it, so a call that gives any of them
    while the cache exists and ``rebuild`` is false raises ``ValueError`` instead of
    returning a record they did not make: pass ``rebuild=True`` to rebuild (and overwrite)
    the cache with them. ``site`` and ``workers`` are not such settings (``site``
    names the record the cache holds, ``workers`` changes no value) and are accepted
    either way.

    Parameters
    ----------
    cache : str or Path, optional
        The record's file; default ``$SLV_USER_DATA_DIR/trax/obs.parquet``.
    include_uncalibrated : bool
        Keep the rows of the uncalibrated windows.
    include_low_pressure : bool
        Keep the manual-cal rows tagged ``low_pressure``.
    epoch_offset : bool
        Correct ``CH4_ppm`` by the analyzer-epoch offset.
    location : str, tuple of str or None
        A key of ``LOCATION_SETS``, the ``state`` values to keep, or ``None`` for all.
    rebuild : bool
        Build the record and overwrite the cache even when it exists.
    time_range : tuple, optional
        Keep ``start <= Time_UTC < end``.
    **build_kwargs
        Passed to :func:`~.build_trax_obs`.

    Returns
    -------
    GeoDataFrame
        The rows kept, with a point geometry in lon/lat.
    """
    if cache is None:
        site = build_kwargs.get("site", "trx01")
        if site != "trx01":
            raise ValueError(
                f"site={site!r}: the default cache, trax/obs.parquet, holds trx01's "
                "record; give another site its own cache="
            )
        cache = get_data_dir("SLV_USER_DATA_DIR") / "trax" / "obs.parquet"
    cache = Path(cache)
    if cache.exists() and not rebuild:
        ignored = sorted(set(build_kwargs) - _CACHE_READ_KWARGS)
        if ignored:
            raise ValueError(
                f"{', '.join(ignored)} would be ignored: {cache} exists and is read as it "
                "is, and the file does not record the settings that built it. Pass "
                "rebuild=True to rebuild it with these settings (this overwrites the "
                "cache), or leave them out to load it."
            )
        filters = None
        if time_range is not None:
            t0, t1 = (pd.Timestamp(t) for t in time_range)
            filters = [("Time_UTC", ">=", t0), ("Time_UTC", "<", t1)]
        data = pd.read_parquet(cache, filters=filters)
        if any(c not in data.columns for c in ("cal_source", "state", "low_pressure")):
            raise ValueError(
                f"{cache} predates cal_source / location / low_pressure tagging; call with rebuild=True"
            )
    else:
        data = pd.DataFrame(build_trax_obs(**build_kwargs).drop(columns="geometry"))
        cache.parent.mkdir(parents=True, exist_ok=True)
        print(f"Caching TRAX obs to {cache}")
        with replacing(cache) as tmp:
            data.to_parquet(tmp)
        if time_range is not None:
            t0, t1 = (pd.Timestamp(t) for t in time_range)
            data = data[(data.Time_UTC >= t0) & (data.Time_UTC < t1)]
    # Keep the rows first, then offset and locate only those: the whole record is 105 M
    # rows, half of them on track, and a point for each row costs more than the rest.
    data = filter_cal_source(data, include_uncalibrated)
    if not include_low_pressure and "low_pressure" in data.columns:
        data = data[~data["low_pressure"].astype(bool)]
    data = filter_location(data, location)
    data = apply_epoch_offset(data, epoch_offset)
    return gpd.GeoDataFrame(
        data,
        geometry=gpd.points_from_xy(data.Longitude_deg, data.Latitude_deg),
        crs="EPSG:4326",
    )


def load_trax_fixes(
    cache: str | Path | None = None, location: str | tuple[str, ...] | None = "on_track"
) -> pd.DataFrame:
    """
    ``Time_UTC``, ``Latitude_deg``, ``Longitude_deg`` of the ``location`` rows of the cached
    TRAX record (``obs.parquet``), one row per distinct second, time-sorted.

    Of two rows in one second it keeps the first in :func:`~.gps.sort_by_time`'s order
    (the lower latitude, then the lower longitude), so the fix kept for a second does not
    depend on the order of the rows in the file.

    Reads only those columns (pyarrow, filtered on ``state``) — the full parquet with CH4 is
    ~6 GB in memory, the fixes alone ~1 GB.

    Parameters
    ----------
    cache : str or Path, optional
        The record's file; default ``$SLV_USER_DATA_DIR/trax/obs.parquet``.
    location : str, tuple of str or None
        A key of ``LOCATION_SETS``, the ``state`` values to keep, or ``None`` for all.

    Returns
    -------
    pd.DataFrame
    """
    import pyarrow.parquet as pq

    cache = (
        get_data_dir("SLV_USER_DATA_DIR") / "trax" / "obs.parquet"
        if cache is None
        else Path(cache)
    )
    states = _location_states(location)
    filters = None if states is None else [("state", "in", list(states))]
    t = pq.read_table(
        cache,
        columns=["Time_UTC", "Latitude_deg", "Longitude_deg", "state"],
        filters=filters,
    )
    df = t.to_pandas().drop(columns="state")
    return sort_by_time(df).drop_duplicates("Time_UTC").reset_index(drop=True)
