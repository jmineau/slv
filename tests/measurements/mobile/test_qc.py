"""Tests for slv.measurements.mobile.qc: the build's QC rules."""

import numpy as np
import pandas as pd
import pytest


def test_low_pressure_rule_keeps_band_and_tags():
    from slv.measurements.mobile.qc import LOW_PRESSURE_BAND, apply_low_pressure_rule

    df = pd.DataFrame(
        {
            "Time_UTC": pd.date_range("2026-08-01", periods=5, freq="10s"),
            "CH4": [2.0, 2.1, 2.2, 2.3, 2.4],
            "QAQC_Flag": [0, -63, -63, -63, -63],
            "Cavity_P_torr": [140.0, 132.0, 105.0, 30.0, float("nan")],
        }
    )
    out = apply_low_pressure_rule(df, LOW_PRESSURE_BAND)
    # flag 0 untouched, -63 inside 100-145 kept and tagged, collapse (30 torr) and NaN dropped
    assert out.CH4.notna().tolist() == [True, True, True, False, False]
    assert out.low_pressure.tolist() == [False, True, True, False, False]
    # band=None drops every -63 row
    out2 = apply_low_pressure_rule(df, None)
    assert out2.CH4.notna().tolist() == [True, False, False, False, False]
    assert not out2.low_pressure.any()


def test_low_pressure_rule_tags_by_measured_pressure_whatever_the_flag():
    """The pipeline writes -64 (hot cavity) over -63, so the drop and the tag follow the pressure."""
    from slv.measurements.mobile.qc import LOW_PRESSURE_BAND, apply_low_pressure_rule

    rows = [  # (flag, torr, kept, tagged)
        (-63, 120.0, True, True),  # -63 inside the band, as before
        (-63, np.nan, False, False),  # -63 with no pressure: dropped, as before
        (-64, 108.0, True, True),  # hot cavity at low pressure: the miss
        (-64, 140.0, True, False),  # hot cavity at normal pressure
        (-64, np.nan, True, False),  # hot cavity, no pressure reading
        (0, 120.0, True, True),  # any flag at low pressure
        (0, 140.0, True, False),
        (-64, 100.0, True, True),  # band edges are inclusive, as Series.between
        (-64, 99.9, False, False),  # outside the band and PRESSURE_BAND: dropped
        (0, 134.9, True, True),  # the pipeline's own bounds (135, 145) are normal
        (0, 135.0, True, False),
        (0, 145.0, True, False),
        (-64, 60.0, False, False),  # collapsed pressure: dropped, as a -63 row is
        (0, 30.0, False, False),  # whatever the flag
    ]
    flag, torr, kept, tagged = zip(*rows, strict=True)
    df = pd.DataFrame(
        {
            "Time_UTC": pd.date_range("2026-08-01", periods=len(rows), freq="10s"),
            "CH4": 2.0,
            "QAQC_Flag": flag,
            "Cavity_P_torr": torr,
        }
    )
    out = apply_low_pressure_rule(df, LOW_PRESSURE_BAND)
    assert out.CH4.notna().tolist() == list(kept)
    assert out.low_pressure.tolist() == list(tagged)
    # band=None tags nothing, and drops every -63 row and every row outside 135-145 torr
    none = apply_low_pressure_rule(df, None)
    assert not none.low_pressure.any()
    ok = (df.QAQC_Flag != -63) & (
        df.Cavity_P_torr.between(135, 145) | df.Cavity_P_torr.isna()
    )
    assert none.CH4.notna().tolist() == ok.tolist()


def test_slope_guard_drops_outlier_slope_rows():
    from slv.measurements.mobile.qc import apply_slope_guard

    t = pd.date_range("2019-06-22", periods=300, freq="min")
    m = pd.Series(1.0, index=range(300))
    m.iloc[100:160] = 0.7  # one bad reference period interpolated over an hour
    df = pd.DataFrame({"Time_UTC": t, "CH4": 2.0, "CH4d_m": m})
    out = apply_slope_guard(df, 0.05)
    assert out.CH4.isna().sum() == 60 and out.CH4.iloc[:100].notna().all()
    # no-op cases: tol=None, missing column, too few rows for a daily median
    assert apply_slope_guard(df, None).CH4.notna().all()
    assert apply_slope_guard(df.drop(columns="CH4d_m"), 0.05).CH4.notna().all()
    assert apply_slope_guard(df.iloc[:50], 0.05).CH4.notna().all()


def _guard_day(slopes, day="2017-04-15"):
    """One day's rows at these slopes, each with a CH4, run through the guard at 5 %."""
    from slv.measurements.mobile.qc import apply_slope_guard

    t = pd.date_range(day, periods=len(slopes), freq="10s")
    df = pd.DataFrame({"Time_UTC": t, "CH4": 2.0, "CH4d_m": slopes})
    return apply_slope_guard(df, 0.05).CH4.notna().to_numpy()


@pytest.mark.parametrize(
    ("slopes", "kept"),
    [
        pytest.param(  # most of the day is a dead reference: median near 0
            np.r_[np.full(200, -0.004), np.full(100, 1.006)],
            [False] * 200 + [True] * 100,
            id="broken-median-keeps-rows-near-1",
        ),
        pytest.param(  # 0.37 is a failed calibration even when it is the day's median
            np.r_[np.full(200, 0.37), np.full(100, 1.006)],
            [False] * 200 + [True] * 100,
            id="broken-median-drops-a-row-matching-it",
        ),
        pytest.param(  # a day on a ramp, no working calibration: judged against 1
            np.r_[np.full(200, 0.03), np.full(100, 0.785)],
            [False] * 300,
            id="broken-median-drops-a-bad-slope",
        ),
        pytest.param(  # a median near 1 is still the reference (Aug 2020)
            np.r_[np.full(200, 0.99), np.full(100, 0.91)],
            [True] * 200 + [False] * 100,
            id="low-slope-on-a-sane-day-goes",
        ),
        pytest.param(  # a median 4.5 % from 1 stays the reference: rows 5 % off it go
            np.r_[np.full(200, 0.955), np.full(50, 0.948), np.full(50, 0.90)],
            [True] * 250 + [False] * 50,
            id="low-median-inside-the-tolerance",
        ),
    ],
)
def test_slope_guard_judges_a_day_by_its_median(slopes, kept):
    assert _guard_day(slopes).tolist() == kept


def test_slope_guard_decides_each_day_on_its_own_median():
    """A broken day beside a working one: the working day's rows are not judged against 1."""
    from slv.measurements.mobile.qc import apply_slope_guard

    t = pd.date_range("2019-01-23 22:00", periods=540, freq="min")  # 120 rows, then 420
    m = np.r_[np.full(120, 0.955), np.full(320, -0.004), np.full(100, 1.006)]
    df = pd.DataFrame({"Time_UTC": t, "CH4": 2.0, "CH4d_m": m})
    kept = apply_slope_guard(df, 0.05).CH4.notna().to_numpy()
    assert kept.tolist() == [True] * 120 + [False] * 320 + [True] * 100


def test_slope_guard_accepts_string_slopes():
    """Multiprocess uataq reads can hand back the slope column as strings."""
    from slv.measurements.mobile.qc import apply_slope_guard

    t = pd.date_range("2019-06-22", periods=200, freq="min")
    m = ["1.0"] * 150 + ["0.7"] * 50
    df = pd.DataFrame(
        {"Time_UTC": t, "CH4": 2.0, "CH4d_m": pd.array(m, dtype="string[pyarrow]")}
    )
    out = apply_slope_guard(df, 0.05)
    assert out.CH4.isna().sum() == 50


def test_dropout_rule_removes_the_window_around_a_laser_dropout():
    from slv.measurements.mobile.qc import apply_dropout_rule, dropout_times

    t = pd.date_range("2025-06-14", periods=40, freq="min")
    support = pd.DataFrame({"Time_UTC": [t[20]], "CH4_raw": [1.2], "ID_CH4": [-10.0]})
    drops = dropout_times(support)
    assert len(drops) == 1
    obs = pd.DataFrame({"Time_UTC": t, "CH4": 2.0, "cal_source": "manual_cal"})
    kept = apply_dropout_rule(obs, drops, window_min=8)
    # minutes 12..28 inclusive are dropped
    assert len(kept) == 40 - 17
    assert not ((kept.Time_UTC >= t[12]) & (kept.Time_UTC <= t[28])).any()


def test_dropout_rule_ignores_reference_rows():
    from slv.measurements.mobile.qc import dropout_times

    t = pd.date_range("2025-06-14", periods=2, freq="min")
    # a reference row (ID_CH4 = the tank value) below the threshold is tank gas, not a dropout
    support = pd.DataFrame(
        {"Time_UTC": t, "CH4_raw": [1.2, 1.2], "ID_CH4": [1.45, -10.0]}
    )
    assert len(dropout_times(support)) == 1


def test_dropout_rule_ignores_rows_without_an_atmosphere_id():
    """A missing ID is not atmosphere, as in normalize_pollutant: a blank-ID reference row at 0 ppm is no dropout."""
    from slv.measurements.mobile.qc import dropout_times

    t = pd.date_range("2026-06-07", periods=2, freq="min")
    support = pd.DataFrame(
        {"Time_UTC": t, "CH4_raw": [0.0, 1.2], "ID_CH4": [np.nan, -10.0]}
    )
    assert dropout_times(support).tolist() == [t[1]]


def test_pressure_rule_drops_pipeline_rows_outside_the_band_only():
    from slv.measurements.mobile.qc import apply_pressure_rule

    t = pd.date_range("2016-12-30", periods=4, freq="min")
    pressure = pd.Series([120.0, 140.0, 150.0, np.nan], index=t)
    obs = pd.DataFrame({"Time_UTC": t, "CH4_ppm": 2.0, "cal_source": "pipeline"})
    kept = apply_pressure_rule(obs, pressure)
    # 120 and 150 torr go; 140 and the row with no reading stay
    assert kept.Time_UTC.tolist() == [t[1], t[3]]
    # manual_cal rows are governed by the low-pressure rule instead
    manual = obs.assign(cal_source="manual_cal")
    assert len(apply_pressure_rule(manual, pressure)) == 4


def test_recover_hot_rows_applies_the_fitted_line():
    """The pipeline calibrates as (raw - b) / m; a hot row gets the same line."""
    from slv.measurements.mobile.qc import recover_hot_rows

    t = pd.date_range("2020-08-15T20:00", periods=3, freq="min")
    cal = pd.DataFrame(
        {
            "Time_UTC": t,
            "CH4": [np.nan, np.nan, 2.1],  # first two blanked by flag -64
            "CH4d_m": [0.98, 0.98, 0.98],
            "CH4d_b": [-0.02, -0.02, -0.02],
            "QAQC_Flag": [-64, -64, 0],
        }
    )
    support = pd.DataFrame(
        {"Time_UTC": t, "CH4_raw": [1.96, 0.5, 2.06], "ID_CH4": -10.0}
    )
    out = recover_hot_rows(cal, support)
    # the valid -64 row is recovered; the 0.5 ppm one falls outside the valid range
    assert out.Time_UTC.tolist() == [t[0]]
    assert out.CH4.iloc[0] == pytest.approx((1.96 + 0.02) / 0.98)


def _hot_frames(ids, raw=None):
    """A ``cal``/``support`` pair of hot (-64) rows, one per ID, blanked as the pipeline does."""
    n = len(ids)
    t = pd.date_range("2019-07-20 20:00:00", periods=n, freq="1s")
    cal = pd.DataFrame(
        {
            "Time_UTC": t,
            "CH4": [np.nan] * n,
            "CH4d_m": [1.004] * n,
            "CH4d_b": [0.0] * n,
            "QAQC_Flag": [-64] * n,
        }
    )
    support = pd.DataFrame(
        {
            "Time_UTC": t,
            "CH4_raw": raw if raw is not None else [1.92 + 0.01 * i for i in range(n)],
            "QAQC_Flag": [-64.0] * n,
            "Cavity_P_torr": [140.0] * n,
            "ID_CH4": ids,
        }
    )
    return t, cal, support


def test_recover_hot_rows_skips_reference_tank_and_flush_rows():
    """#80: a tank or flush row's CH4 is blank too; only the air row comes back."""
    from slv.measurements.mobile.qc import recover_hot_rows

    # air, flushing toward the tank, the 2.85 ppm tank
    t, cal, support = _hot_frames([-10.0, -99.0, 2.85], raw=[1.92, 2.40, 2.862])
    out = recover_hot_rows(cal, support)
    assert out.Time_UTC.tolist() == [t[0]]
    assert out.CH4.iloc[0] == pytest.approx(1.92 / 1.004)
    assert out.index.tolist() == [0]  # indexed like cal


def test_recover_hot_rows_skips_rows_without_an_atmosphere_id():
    """A missing ID is not atmosphere (as in normalize_pollutant), nor is a missing qaqc row."""
    from slv.measurements.mobile.qc import recover_hot_rows

    t, cal, support = _hot_frames([np.nan, -10.0, 2.66])
    out = recover_hot_rows(cal, support.iloc[:2])  # the 2.66 row has no qaqc reading
    assert out.Time_UTC.tolist() == [t[1]]


def test_recover_hot_rows_keeps_every_air_row_as_before():
    """An all-air frame recovers the same rows and values as the slope division alone."""
    from slv.measurements.mobile.qc import recover_hot_rows

    raw = [1.92, 2.05, 0.5, 2.40, 350.0]  # 0.5 and 350 ppm are outside the valid range
    t, cal, support = _hot_frames([-10.0] * 5, raw=raw)
    out = recover_hot_rows(cal, support)
    assert out.Time_UTC.tolist() == [t[0], t[1], t[3]]
    assert out.CH4.tolist() == [1.92 / 1.004, 2.05 / 1.004, 2.40 / 1.004]
