"""Persistent cold-air pool (PCAP) events from SLC soundings, and filtering obs by them."""

import warnings
from pathlib import Path
from typing import TypeVar

import lair.pcaps
import lair.soundings
import pandas as pd

from slv import get_data_dir
from slv._files import replacing
from slv.domain import INTEGRATION_HEIGHT


def get_soundings(
    station="SLC",
    start=None,
    end=None,
    sounding_dir=None,
    months=None,
    driver="pandas",
    **kwargs,
):
    """
    Load upper-air soundings for ``station`` with ``lair.soundings.get_soundings``.

    If ``sounding_dir`` is not given, soundings are read from
    ``$SLV_SOUNDINGS_DIR/<station>``.

    Parameters
    ----------
    station : str
        The 3-letter station identifier.
    start, end : str or pd.Timestamp, optional
        The start and end of the period, both inclusive.
    sounding_dir : str or pathlib.Path, optional
        The folder with the station's files; ``$SLV_SOUNDINGS_DIR/<station>`` by default.
    months : list of int, optional
        Only these months.
    driver : {"pandas", "xarray"}
        Return the merged raw soundings as a DataFrame or the interpolated profiles as a
        Dataset.
    **kwargs
        Passed to ``lair.soundings.get_soundings``.
    """
    if sounding_dir is None:
        sounding_dir = get_data_dir("SLV_SOUNDINGS_DIR") / station
    return lair.soundings.get_soundings(
        station=station,
        start=start,
        end=end,
        sounding_dir=sounding_dir,
        months=months,
        driver=driver,
        **kwargs,
    )


_Data = TypeVar("_Data", pd.DataFrame, pd.Series)

DEFAULT_THRESHOLD = 4.04  # MJ m^-2 (valley heat deficit), Whiteman et al. (2014)
DEFAULT_MIN_PERIODS = 3


def _pcap_events_cache(threshold, min_periods) -> Path | None:
    """
    Cache file for PCAP events found with ``threshold`` and ``min_periods``, or
    None if ``SLV_USER_DATA_DIR`` is not set.

    The defaults use ``pcap_events.csv``; other parameters get their own file.
    """
    try:
        data_dir = get_data_dir("SLV_USER_DATA_DIR")
    except ValueError:
        return None
    if threshold == DEFAULT_THRESHOLD and min_periods == DEFAULT_MIN_PERIODS:
        return data_dir / "pcap_events.csv"
    return data_dir / f"pcap_events_t{threshold:g}_m{min_periods}.csv"


def _newest_sounding_file(folder: Path) -> pd.Timestamp | None:
    """
    The time the newest sounding file in ``folder`` was written (naive UTC), or None.

    Only ``SLC_<YYYYmmddHH>.csv`` files count: other files in the folder are not
    soundings. None for a missing or empty folder.
    """
    try:
        newest = max(p.stat().st_mtime for p in folder.glob("SLC_??????????.csv"))
    except (ValueError, OSError):  # no sounding files, or no folder
        return None
    return pd.Timestamp(newest, unit="s")


def _soundings_newer_than(cache: Path) -> pd.Timestamp | None:
    """
    When the newest sounding file was written, if that is after ``cache`` was.

    Such a sounding was added after the cache was built, so the cached events cannot
    use it. Its date does not matter: a backfilled year is dated before the cache, but
    written after it. None otherwise, or with no sounding folder.
    """
    try:
        folder = get_data_dir("SLV_SOUNDINGS_DIR") / "SLC"
    except ValueError:
        return None
    newest = _newest_sounding_file(folder)
    written = pd.Timestamp(cache.stat().st_mtime, unit="s")
    return newest if newest is not None and newest > written else None


SOUNDING_INTERVAL = pd.Timedelta(hours=12)  # soundings are launched at 00Z and 12Z


def _determine_pcap_events(time_range, threshold, min_periods, sounding_kwargs=None):
    """
    PCAP events from the soundings in ``time_range`` ((None, None) for all).

    The window is widened by ``min_periods`` soundings on each side, so that an event
    which overlaps ``time_range`` but starts or ends outside it still has the
    ``min_periods`` soundings it needs. An open end stays open.
    """
    margin = min_periods * SOUNDING_INTERVAL
    start, end = time_range
    start = None if start is None else pd.Timestamp(start) - margin
    end = None if end is None else pd.Timestamp(end) + margin
    driver = "xarray"  # Use xarray for aligned (interpolated values) soundings
    soundings = get_soundings(
        start=start, end=end, driver=driver, **(sounding_kwargs or {})
    )
    # `driver="xarray"` returns a Dataset; the stubs give the union of the drivers' types.
    # pyrefly: ignore[bad-argument-type]
    vhd = lair.pcaps.valleyheatdeficit(soundings, integration_height=INTEGRATION_HEIGHT)
    return lair.pcaps.determine_pcap_events(
        vhd, threshold=threshold, min_periods=min_periods
    )


def get_pcap_events(
    time_range,
    threshold=DEFAULT_THRESHOLD,
    min_periods=DEFAULT_MIN_PERIODS,
    sounding_kwargs=None,
):
    """
    Determines PCAP events based on valley heat deficit from soundings.

    Parameters
    ----------
    time_range : tuple
        (start, end) timestamps to define the period for which to determine PCAP events.
    threshold : float
        Valley heat deficit threshold [MJ m^-2] to identify PCAP events. Default is 4.04 MJ m^-2
        from Whiteman (2014).
    min_periods : int
        Minimum number of sounding periods that must exceed the threshold to define a PCAP event. Default is 3.
    sounding_kwargs : dict
        Additional keyword arguments to pass to the get_soundings function.

    Notes
    -----
    If the environment variable ``SLV_USER_DATA_DIR`` is set, events are cached per
    (threshold, min_periods): ``$SLV_USER_DATA_DIR/pcap_events.csv`` for the defaults,
    ``pcap_events_t<threshold>_m<min_periods>.csv`` otherwise. A missing cache file is
    built from the full sounding record, and every cached event is returned whatever
    the ``time_range``. When a sounding file in ``$SLV_SOUNDINGS_DIR/SLC`` was written
    after the cache file (soundings added since, of any date), a ``UserWarning`` says
    the cache is out of date (it is not rebuilt on its own: delete it to rebuild).
    Without the cache, or with ``sounding_kwargs``, events are determined from the
    soundings in ``time_range`` and the ``min_periods`` soundings (12 hours each)
    before and after it. An event that overlaps ``time_range`` is found even when it
    starts or ends outside it, and the events returned may reach outside ``time_range``.
    A missing sounding in those margins can still cut an event short at the edge of
    the soundings read.
    """
    cache = None
    if not sounding_kwargs:
        cache = _pcap_events_cache(threshold, min_periods)

    if cache is None:
        return _determine_pcap_events(
            time_range, threshold, min_periods, sounding_kwargs
        )

    if not cache.exists():
        events = _determine_pcap_events((None, None), threshold, min_periods)
        cache.parent.mkdir(parents=True, exist_ok=True)
        print(f"Saving PCAP events to {cache}")
        with replacing(cache) as tmp:
            events.to_csv(tmp, index=False)
    else:
        added = _soundings_newer_than(cache)
        if added is not None:
            warnings.warn(
                f"{cache} was built before the soundings added on {added:%Y-%m-%d}, so "
                "it has no PCAP events from them and filter_pcaps keeps those days. "
                "Delete the file to rebuild it from every sounding.",
                stacklevel=2,
            )
    print(f"Loading cached PCAP events from {cache}")
    return pd.read_csv(cache, parse_dates=["start", "end"])


def filter_pcap_events(data: _Data, level=None) -> _Data:
    """
    Drop the rows of ``data`` that fall within a PCAP event.

    The events are those of :func:`get_pcap_events` for the span of ``data``.

    Parameters
    ----------
    data : pd.Series or pd.DataFrame
        Indexed by time.
    level : str or int, optional
        For a MultiIndex, the time level.

    Returns
    -------
    pd.Series or pd.DataFrame
        ``data`` without the rows in an event.
    """
    times = data.index.get_level_values(level) if level is not None else data.index
    time_range = (times.min(), times.max())
    events = get_pcap_events(time_range)
    return lair.pcaps.filter_pcap_events(data, events=events, level=level)
