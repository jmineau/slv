"""
Calibration provenance of the TRAX CH4 record: ``cal_source`` tags and the windows
where the analyzer ran without a reference tank but its raw data are usable.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

import pandas as pd

CAL_SOURCES = ("pipeline", "manual_cal", "uncalibrated")
"""Provenance tag carried by every TRAX observation in ``cal_source``:

- ``pipeline``: pipeline-calibrated value (``CH4d_ppm_cal`` from the ``calibrated`` level).
- ``manual_cal``: the ``lgr_ugga_manual_cal`` instrument (installed 2023-11-18, when the
  on-board tank was removed; a tank ran again in 2024 and the last pipeline calibration is
  2024-08-20); the pipeline applies no calibration, so this is the analyzer's raw ``CH4d_ppm``.
- ``uncalibrated``: raw ``CH4d_ppm`` from the ``lgr_ugga`` qaqc level inside a window listed in
  ``trax_uncalibrated_windows.csv`` (tank empty, no valid reference). Same treatment as
  ``manual_cal``; the LGR's gain was within 0.5% of unity on either side of every window.
"""


def _in_window(t, start, end):
    """Boolean mask of ``t`` in ``[start, end)``: every window table's ``end`` is exclusive."""
    return (t >= start) & (t < end)


def _read_windows(
    packaged: str, path: str | Path | None, enabled_only: bool
) -> pd.DataFrame:
    """
    A table of time windows: ``path``, or the packaged CSV ``packaged``.

    ``start`` and ``end`` are parsed (ISO dates or date-times; a window is ``[start, end)``,
    so ``end`` is the first instant outside it and a date ``end`` stops at that midnight),
    ``enabled`` is read as a bool, and with ``enabled_only`` the disabled rows are dropped.
    """
    if path is None:
        with files("slv.measurements.mobile").joinpath(packaged).open("r") as f:
            df = pd.read_csv(f)
    else:
        df = pd.read_csv(path)
    df["start"] = pd.to_datetime(df["start"], format="ISO8601")  # dates or date-times
    df["end"] = pd.to_datetime(df["end"], format="ISO8601")
    df["enabled"] = df["enabled"].astype(str).str.lower().isin(("true", "1", "yes"))
    if enabled_only:
        df = df.loc[df["enabled"].to_numpy()]
    return pd.DataFrame(df).reset_index(drop=True)


def load_trax_uncalibrated_windows(
    path: str | Path | None = None, enabled_only: bool = True
) -> pd.DataFrame:
    """
    Windows where the LGR ran without a valid reference tank but the raw data are good.

    Packaged in ``trax_uncalibrated_windows.csv`` (columns: start, end, reason, enabled; start/end
    are ISO dates or date-times, e.g. ``2015-10-11T16:00``). A window is ``[start, end)``:
    ``end`` is the first instant outside it.
    Set ``enabled`` to false to drop a window without deleting the row.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        A CSV with the same columns to read instead of the packaged one.
    enabled_only : bool
        Drop the windows whose ``enabled`` is false.
    """
    return _read_windows("trax_uncalibrated_windows.csv", path, enabled_only)


def load_trax_epoch_offsets(
    path: str | Path | None = None, enabled_only: bool = True
) -> pd.DataFrame:
    """
    Analyzer-epoch offsets of the uncalibrated (manual-cal) era, ppm.

    Packaged in ``trax_epoch_offsets.csv`` (start, end, analyzer, offset_ppm, n_hours,
    enabled, note; an epoch is ``[start, end)``). Since the tank came off the train (2023-11-17) the pipeline applies no
    calibration at all, so each analyzer carries its own gain. ``offset_ppm`` is the epoch's
    median TRAX-minus-UOU afternoon difference measured where the train runs within 2 km of
    the UOU tower, against a tank-calibrated reference level of 0.000 ppm (the tank epochs
    sit at -0.005 to +0.009 ppm, which is the method's own uncertainty). Values are
    -0.002 to -0.024 ppm; :func:`~.apply_epoch_offset` subtracts them.

    Recompute the table after an analyzer swap or a rebuild of ``obs.parquet``.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        A CSV with the same columns to read instead of the packaged one.
    enabled_only : bool
        Drop the epochs whose ``enabled`` is false.
    """
    return _read_windows("trax_epoch_offsets.csv", path, enabled_only)


def epoch_offset_column(times, offsets: pd.DataFrame | None = None) -> pd.Series:
    """
    The epoch offset (ppm) in force at each time, 0.0 outside every epoch.

    Stored in ``obs.parquet`` as ``epoch_offset_ppm`` so the correction can be applied or
    removed at load time without rebuilding (:func:`~.apply_epoch_offset`).

    Parameters
    ----------
    times : array-like
        The times to look up.
    offsets : pd.DataFrame, optional
        The epoch table (``start``, ``end``, ``offset_ppm``); the packaged one
        (:func:`load_trax_epoch_offsets`) by default.
    """
    if offsets is None:
        offsets = load_trax_epoch_offsets()
    t = pd.DatetimeIndex(pd.to_datetime(times))
    out = pd.Series(0.0, index=range(len(t)))
    for start, end, off in zip(
        offsets["start"], offsets["end"], offsets["offset_ppm"], strict=True
    ):
        out[_in_window(t, start, end)] = float(off)
    return out


def apply_epoch_offset(df: pd.DataFrame, apply: bool = True) -> pd.DataFrame:
    """
    Subtract the analyzer-epoch offset from ``CH4_ppm`` (no-op when ``apply`` is False).

    Uses the ``epoch_offset_ppm`` column written by :func:`~.build_trax_obs`; a frame built
    before that column existed (``obs.parquet`` of 2026-09-21 and earlier) gets it computed
    here from the packaged table (:func:`epoch_offset_column`), so the correction is applied
    either way. The returned frame records what was done: ``epoch_offset_applied_ppm`` holds
    the offset that was subtracted and ``epoch_offset_ppm`` is 0 (nothing left to apply). A
    frame that has ``epoch_offset_applied_ppm`` is already corrected and is returned
    unchanged, so applying twice is the same as applying once. The uncorrected value is
    ``CH4_ppm + epoch_offset_applied_ppm`` on a corrected frame (``CH4_ppm +
    epoch_offset_ppm`` on a raw one), and ``load_trax_obs(epoch_offset=False)`` and ``True``
    differ only by this step.

    Parameters
    ----------
    df : pd.DataFrame
        TRAX obs with ``Time_UTC`` and ``CH4_ppm``.
    apply : bool
        Subtract the offset; ``False`` returns ``df`` as it is.
    """
    if not apply or "epoch_offset_applied_ppm" in df.columns:
        return df
    out = df.copy()
    if "epoch_offset_ppm" not in out.columns:
        out["epoch_offset_ppm"] = epoch_offset_column(out["Time_UTC"]).to_numpy()
    offset = pd.to_numeric(out["epoch_offset_ppm"], errors="coerce").fillna(0.0)
    out["CH4_ppm"] = out["CH4_ppm"] - offset
    out["epoch_offset_applied_ppm"] = offset
    out["epoch_offset_ppm"] = 0.0
    return out


def select_uncalibrated(
    qaqc: pd.DataFrame,
    windows: pd.DataFrame,
    exclude_times: pd.Index | pd.Series | None = None,
) -> pd.DataFrame:
    """
    Rows of a qaqc-level LGR frame that fall inside the uncalibrated windows.

    ``qaqc`` must have a ``Time_UTC`` column (or a datetime index) and a ``CH4`` column that
    has already passed :func:`~.normalize_pollutant`. Rows whose
    time is in ``exclude_times`` (e.g. times that do have a pipeline calibration) are dropped.
    Returns ``Time_UTC``, ``CH4`` and ``cal_source == "uncalibrated"``.

    Parameters
    ----------
    qaqc : pd.DataFrame
        A qaqc-level LGR frame, with ``Time_UTC`` as a column or the index and ``CH4``.
    windows : pd.DataFrame
        The uncalibrated windows (:func:`load_trax_uncalibrated_windows`).
    exclude_times : pd.Index or pd.Series, optional
        Times to drop from the result.
    """
    df = qaqc if "Time_UTC" in qaqc.columns else qaqc.reset_index()
    t = pd.to_datetime(df["Time_UTC"])
    mask = pd.Series(False, index=df.index)
    for start, end in zip(windows["start"], windows["end"], strict=True):
        mask |= _in_window(t, start, end)
    out = df.loc[mask & df["CH4"].notna(), ["Time_UTC", "CH4"]].copy()
    if exclude_times is not None and len(exclude_times):
        out = out[~out["Time_UTC"].isin(exclude_times)]
    out["cal_source"] = "uncalibrated"
    return pd.DataFrame(out).reset_index(drop=True)


def filter_cal_source(
    df: pd.DataFrame, include_uncalibrated: bool = True
) -> pd.DataFrame:
    """
    Drop the ``uncalibrated`` rows when ``include_uncalibrated`` is False.

    ``manual_cal`` rows are always kept: after the last pipeline calibration (2024-08-20)
    they are the only data.

    Parameters
    ----------
    df : pd.DataFrame
        TRAX obs with a ``cal_source`` column; a frame without one is returned as it is.
    include_uncalibrated : bool
        Keep the ``uncalibrated`` rows.
    """
    if include_uncalibrated or "cal_source" not in df.columns:
        return df
    return pd.DataFrame(df.loc[(df["cal_source"] != "uncalibrated").to_numpy()])
