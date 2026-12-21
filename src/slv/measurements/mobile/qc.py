"""
The QC rules applied to the TRAX CH4 record as it is built (:func:`~.obs.build_trax_obs`):
the cavity-pressure, laser-dropout and calibration-slope rules, the recovery of the hot
cavity rows, and their thresholds.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Cavity-pressure band (torr) inside which manual-cal rows outside the pipeline's 135–145 window
#: are kept, whatever their flag (−63, or −64 written over it); outside both they are dropped.
#: Manual-cal rows inside it and outside 135–145 torr are tagged ``low_pressure``
#: (:func:`~.apply_low_pressure_rule`). LGR 13-0221 ran at 131–134 torr
#: in Jan–Mar 2025 and 102–110 torr from Jul 2026 with CH4 within 0.02 ppm of its normal-pressure
#: behaviour; the 5–30 torr pressure
#: collapses of 2016/2017/2019 stay excluded.
LOW_PRESSURE_BAND: tuple[float, float] = (100.0, 145.0)


#: Cavity-pressure band (torr) the LGR is specified for; the pipeline's own ``-63`` flag uses the
#: same bounds. It has to be re-checked in the loader because ``lgr_ugga_qaqc.r`` assigns flags in
#: sequence, so ``-64`` (cavity T out of range) OVERWRITES ``-63`` on a row that fails both — and
#: ``-64`` is an accepted flag. 360 on-track minutes at 100-135 torr reached obs.parquet that way
#: (2016-12-30/31 and 2017-01-08, the sample line starving; low tail -0.10 ppm).
PRESSURE_BAND: tuple[float, float] = (135.0, 145.0)

#: An atmosphere row below this (ppm) is a CH4 laser dropout, not air. The global background is
#: ~1.85-2.0 ppm and the pipeline's valid range starts at 1.70, so the shoulder of a dropout passes
#: QC. Measured bias of the surviving rows: -0.29 ppm one minute out, -0.22 within 8 min, gone by 15.
DROPOUT_CH4_PPM: float = 1.70

#: Minutes either side of a dropout row that are dropped with it (:func:`apply_dropout_rule`).
DROPOUT_WINDOW_MIN: int = 8

#: Calibrated rows whose slope ``CH4d_m`` deviates more than this fraction from the day's median
#: slope are dropped, or from 1 on a day whose median is itself more than this from 1
#: (:func:`~.apply_slope_guard`). One bad reference period (a restart with air still in the line, a
#: dying tank) is interpolated over the next hour by the pipeline's single-tank calibration; the
#: ±100 ppm tolerances never catch it.
SLOPE_TOL: float | None = 0.05


def apply_slope_guard(df: pd.DataFrame, tol: float | None = SLOPE_TOL) -> pd.DataFrame:
    """
    Set ``CH4`` to NaN where ``CH4d_m`` differs from the same UTC day's median slope by more
    than ``tol`` (fraction).

    A median more than ``tol`` from 1 can't judge its day: reference periods that read near zero
    pull it to 0 or about half, and every row with a working calibration would then look wrong.
    On such a day each row is judged against 1 instead, so rows near 1 stay and rows on the
    failed calibration go, those matching the broken median included.

    ``df`` needs ``Time_UTC``, ``CH4`` and ``CH4d_m``; ``tol=None`` is a no-op. Days with fewer
    than 100 sloped rows are left alone (no robust median).

    Parameters
    ----------
    df : pd.DataFrame
        LGR rows with ``Time_UTC``, ``CH4`` and ``CH4d_m``; a frame without ``CH4d_m`` is
        returned as it is.
    tol : float, optional
        The largest fraction the slope may differ from the day's median (:data:`SLOPE_TOL`);
        ``None`` skips the guard.
    """
    if tol is None or "CH4d_m" not in df.columns:
        return df
    out = df.copy()
    # force plain float64 whatever uataq returned (object / Arrow strings with multiprocess reads)
    m = pd.Series(
        pd.to_numeric(out["CH4d_m"].astype(object), errors="coerce").to_numpy(
            dtype=float, na_value=np.nan
        ),
        index=out.index,
    )
    day = pd.to_datetime(out["Time_UTC"]).dt.floor("D")
    med = m.groupby(day).transform("median")
    n = m.notna().groupby(day).transform("sum")
    # a median this far from 1 is the failed calibration itself, so it can't judge the day's rows
    reference = med.where((med - 1).abs() <= tol, 1.0)
    bad = m.notna() & (n >= 100) & ((m / reference - 1).abs() > tol)
    out.loc[bad, "CH4"] = np.nan
    return out


def dropout_times(
    support: pd.DataFrame, threshold: float = DROPOUT_CH4_PPM
) -> pd.Series:
    """
    Times of atmosphere rows whose *unvalidated* CH4 is below ``threshold`` — laser dropouts.

    ``support`` is a ``.obs._read_support`` frame (``Time_UTC``, ``CH4_raw``, ``ID_CH4``).
    Rows at or above the pipeline's 1.70 ppm valid minimum are the ones that survive QC, so the
    dropouts themselves have to be found before validation and used to mask their neighbours
    (:func:`apply_dropout_rule`). Atmosphere is ``ID_CH4 == -10``, as in
    :func:`~.normalize_pollutant`: a missing ID is not atmosphere
    (the pipeline leaves it blank on reference rows that read 0 ppm).

    Parameters
    ----------
    support : pd.DataFrame
        The unvalidated LGR record, with ``Time_UTC``, ``CH4_raw`` and ``ID_CH4``.
    threshold : float
        CH4 [ppm] below which an atmosphere row is a dropout (:data:`DROPOUT_CH4_PPM`).
    """
    if support.empty:
        return pd.Series(dtype="datetime64[ns]")
    atm = support["ID_CH4"] == -10
    bad = atm & support["CH4_raw"].lt(threshold)
    return pd.Series(pd.to_datetime(support.loc[bad, "Time_UTC"]).to_numpy())


def apply_dropout_rule(
    df: pd.DataFrame, dropouts: pd.Series, window_min: int = DROPOUT_WINDOW_MIN
) -> pd.DataFrame:
    """
    Drop rows within ``window_min`` minutes of a CH4 laser dropout.

    The analyzer does not fail cleanly: on the way into (and out of) a dropout it reads a few
    per cent to 25 % low for minutes to hours, and everything it reports above 1.70 ppm passes
    QC. ``dropouts`` comes from :func:`dropout_times`.

    Parameters
    ----------
    df : pd.DataFrame
        LGR rows with ``Time_UTC``.
    dropouts : pd.Series
        The dropout times from :func:`dropout_times`.
    window_min : int
        Rows this many minutes or fewer from a dropout are dropped (:data:`DROPOUT_WINDOW_MIN`).
    """
    if df.empty or dropouts is None or len(dropouts) == 0:
        return df
    t = pd.to_datetime(df["Time_UTC"]).to_numpy("datetime64[m]").astype("int64")
    d = np.unique(pd.to_datetime(dropouts).to_numpy("datetime64[m]").astype("int64"))
    i = np.searchsorted(d, t)
    prev = np.abs(t - d[np.clip(i - 1, 0, len(d) - 1)])
    nxt = np.abs(d[np.clip(i, 0, len(d) - 1)] - t)
    return pd.DataFrame(df.loc[np.minimum(prev, nxt) > window_min])


def apply_pressure_rule(
    df: pd.DataFrame,
    pressure: pd.Series,
    band: tuple[float, float] | None = PRESSURE_BAND,
    sources: tuple[str, ...] = ("pipeline", "uncalibrated"),
) -> pd.DataFrame:
    """
    Drop ``sources`` rows whose cavity pressure is outside ``band`` (see :data:`PRESSURE_BAND`).

    ``pressure`` is indexed by ``Time_UTC``. Rows with no pressure reading are kept. The
    ``manual_cal`` rows are left alone by default: they are governed by
    :func:`~.apply_low_pressure_rule`, which deliberately keeps 100-135 torr for the analyzers that
    ran there (validated against UOU).

    Parameters
    ----------
    df : pd.DataFrame
        LGR rows with ``Time_UTC`` and ``cal_source``.
    pressure : pd.Series
        Cavity pressure [torr], indexed by ``Time_UTC``.
    band : tuple of float, optional
        ``(low, high)`` pressure [torr] a row must be inside; ``None`` skips the rule.
    sources : tuple of str
        The ``cal_source`` values the rule applies to.
    """
    if band is None or df.empty or pressure is None or len(pressure) == 0:
        return df
    p = pressure[~pressure.index.duplicated()]
    val = pd.to_numeric(
        p.reindex(pd.to_datetime(df["Time_UTC"])), errors="coerce"
    ).to_numpy()
    in_band = np.isnan(val) | ((val >= band[0]) & (val <= band[1]))
    keep = in_band | ~df["cal_source"].isin(sources).to_numpy()
    return pd.DataFrame(df.loc[keep])


def recover_hot_rows(
    cal: pd.DataFrame, support: pd.DataFrame, flag: int = -64
) -> pd.DataFrame:
    """
    Calibrate the rows the pipeline flagged ``-64`` (cavity T outside 5-45 C) itself.

    ``lgr_ugga_calibrate`` fits the line for these rows (``CH4d_m`` and ``CH4d_b`` are there)
    but blanks ``CH4d_ppm_cal``, so ~645 on-track hours of summer afternoons — the best-mixed
    hours of the record — never reach obs.parquet. The value is the pipeline's own calibration
    of the qaqc reading, ``(raw - CH4d_b) / CH4d_m``.
    Hot-cavity CH4 is unbiased: on the same days, the 10th percentile above 45 C differs from
    below by -0.002 ppm (IQR -0.008..+0.010, 65 days).

    A blank ``CH4`` does not mean the row was air: ``normalize_pollutant`` also blanks the rows
    measuring the reference tank or flushing toward it. So the recovered value goes through
    :func:`~.normalize_pollutant` with the qaqc row's ``ID_CH4``,
    the ID and range check every other source gets: only atmosphere rows (``ID_CH4 == -10``;
    a missing ID is not atmosphere) inside the valid range come back.

    Returns the recovered rows (``Time_UTC``, ``CH4``), indexed like ``cal``, which the
    caller writes into ``cal`` before :func:`~.apply_slope_guard`.

    Parameters
    ----------
    cal : pd.DataFrame
        The calibrated LGR rows, with ``Time_UTC``, ``CH4``, ``CH4d_m``, ``CH4d_b`` and
        ``QAQC_Flag``.
    support : pd.DataFrame
        The unvalidated LGR record, with ``Time_UTC``, ``CH4_raw`` and ``ID_CH4``.
    flag : int
        The ``QAQC_Flag`` of the rows to recover.
    """
    from slv.measurements.pollutants import normalize_pollutant

    empty = pd.DataFrame(
        {"Time_UTC": pd.to_datetime([]), "CH4": pd.Series(dtype=float)}
    )
    need = {"Time_UTC", "CH4d_m", "CH4d_b", "QAQC_Flag"}
    if cal.empty or support.empty or not need.issubset(cal.columns):
        return empty
    hot = cal[(cal["QAQC_Flag"] == flag) & cal["CH4"].isna()]
    if hot.empty:
        return empty
    m, b = (
        pd.to_numeric(pd.Series(hot[c].to_numpy(), dtype=object), errors="coerce")
        for c in ("CH4d_m", "CH4d_b")
    )
    qaqc = support.drop_duplicates("Time_UTC").set_index("Time_UTC")
    qaqc = qaqc.reindex(pd.to_datetime(hot["Time_UTC"]))
    val = pd.to_numeric(qaqc["CH4_raw"], errors="coerce")
    out = pd.DataFrame(
        {
            "Time_UTC": pd.to_datetime(hot["Time_UTC"]).to_numpy(),
            "CH4": (val.to_numpy() - b.to_numpy()) / m.to_numpy(),
            "ID_CH4": pd.to_numeric(qaqc["ID_CH4"], errors="coerce").to_numpy(),
        },
        index=hot.index,
    )
    out["CH4"] = normalize_pollutant(out, "CH4")
    return pd.DataFrame(out.loc[out["CH4"].notna(), ["Time_UTC", "CH4"]])


def apply_low_pressure_rule(
    df: pd.DataFrame, band: tuple[float, float] | None = LOW_PRESSURE_BAND
) -> pd.DataFrame:
    """
    Drop the rows whose ``Cavity_P_torr`` is outside ``band`` and is flagged −63 or outside
    :data:`PRESSURE_BAND`, and tag every row whose cavity pressure is low.

    ``df`` must carry ``CH4`` (already validated with −63 among the accepted flags),
    ``QAQC_Flag`` and ``Cavity_P_torr``. Rows flagged −63 outside the band (or with no
    pressure) get ``CH4 = NaN``, and so does any row whose measured pressure is outside
    both ``band`` and :data:`PRESSURE_BAND`, whatever its flag: the pipeline writes −64
    (hot cavity) over −63, and −64 is an accepted flag, so a row at a collapsed pressure
    on a hot afternoon has no −63 to show for it. Every row gets a boolean
    ``low_pressure`` column, True where the pressure is inside ``band`` and the row is
    flagged −63 or its pressure is outside :data:`PRESSURE_BAND`, whatever its flag.
    ``band=None`` drops all −63 rows and every row outside :data:`PRESSURE_BAND`, and
    tags none.

    Parameters
    ----------
    df : pd.DataFrame
        LGR rows with ``CH4``, ``QAQC_Flag`` and ``Cavity_P_torr``.
    band : tuple of float, optional
        ``(low, high)`` cavity pressure [torr] inside which a row flagged −63 or outside
        :data:`PRESSURE_BAND` is kept (:data:`LOW_PRESSURE_BAND`); ``None`` drops every
        such row.
    """
    out = df.copy()
    is63 = out["QAQC_Flag"] == -63
    p = pd.to_numeric(out["Cavity_P_torr"], errors="coerce")
    if band is None:
        inside = pd.Series(False, index=out.index)
    else:
        inside = p.between(band[0], band[1])
    off_normal = p.notna() & ~p.between(PRESSURE_BAND[0], PRESSURE_BAND[1])
    out.loc[(is63 | off_normal) & ~inside, "CH4"] = np.nan
    out["low_pressure"] = (inside & (is63 | off_normal)).to_numpy()
    return out
