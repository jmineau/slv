"""Tests for slv.measurements.mobile.calibration: uncalibrated windows, sources, epoch offsets."""

import pandas as pd
import pytest

from slv.measurements.mobile.calibration import (
    CAL_SOURCES,
    filter_cal_source,
    load_trax_uncalibrated_windows,
    select_uncalibrated,
)


def test_packaged_windows_parse():
    w = load_trax_uncalibrated_windows(enabled_only=False)
    assert list(w.columns) == ["start", "end", "reason", "enabled"]
    assert (w.end > w.start).all()
    assert w.enabled.dtype == bool
    # the Jan-Feb 2016 tank-out window is the first row and enabled
    assert w.start.iloc[0] == pd.Timestamp("2016-01-01") and w.enabled.iloc[0]


def test_select_uncalibrated_respects_windows_and_exclusions():
    windows = pd.DataFrame(
        {
            "start": [pd.Timestamp("2016-01-01")],
            "end": [pd.Timestamp("2016-03-12")],
            "reason": ["test"],
            "enabled": [True],
        }
    )
    t = pd.to_datetime(
        [
            "2015-12-31 23:00",
            "2016-01-15 12:00",
            "2016-02-01 00:00",
            "2016-03-12 00:00",
            "2016-04-01 00:00",
        ]
    )
    qaqc = pd.DataFrame({"Time_UTC": t, "CH4": [2.0, 2.1, float("nan"), 2.2, 2.3]})
    out = select_uncalibrated(qaqc, windows)
    # inside the half-open window, non-NaN only
    assert list(out.Time_UTC) == [pd.Timestamp("2016-01-15 12:00")]
    assert (out.cal_source == "uncalibrated").all()
    # times that already have a pipeline calibration are dropped
    out2 = select_uncalibrated(
        qaqc, windows, exclude_times=pd.Index([pd.Timestamp("2016-01-15 12:00")])
    )
    assert out2.empty


def test_filter_cal_source_switch():
    df = pd.DataFrame({"CH4_ppm": [2.0, 2.1, 2.2], "cal_source": list(CAL_SOURCES)})
    assert len(filter_cal_source(df, include_uncalibrated=True)) == 3
    kept = filter_cal_source(df, include_uncalibrated=False)
    assert set(kept.cal_source) == {"pipeline", "manual_cal"}


def test_epoch_offset_is_stored_and_reversible():
    from slv.measurements.mobile.calibration import (
        apply_epoch_offset,
        epoch_offset_column,
        load_trax_epoch_offsets,
    )

    offsets = load_trax_epoch_offsets()
    assert (offsets.end > offsets.start).all()
    assert offsets.offset_ppm.abs().max() < 0.1  # ppm, a gain error not a blunder
    t = pd.to_datetime(
        ["2026-08-01", "2019-06-01"]
    )  # manual-cal era, then a tank epoch
    col = epoch_offset_column(t)
    assert col.iloc[0] == -0.024 and col.iloc[1] == 0.0
    df = pd.DataFrame(
        {"Time_UTC": t, "CH4_ppm": [2.0, 2.0], "epoch_offset_ppm": col.to_numpy()}
    )
    assert apply_epoch_offset(df).CH4_ppm.tolist() == pytest.approx([2.024, 2.0])
    assert apply_epoch_offset(df, apply=False).CH4_ppm.tolist() == [2.0, 2.0]


def test_apply_epoch_offset_marks_the_frame_and_is_idempotent():
    from slv.measurements.mobile.calibration import (
        apply_epoch_offset,
        epoch_offset_column,
    )

    t = pd.to_datetime(
        ["2026-08-01 20:00", "2019-06-01 20:00"]
    )  # offset -0.024, then none
    raw = pd.DataFrame({"Time_UTC": t, "CH4_ppm": [2.0, 2.0]})
    raw["epoch_offset_ppm"] = epoch_offset_column(t).to_numpy()  # as obs.parquet
    once = apply_epoch_offset(raw)
    assert once.CH4_ppm.tolist() == pytest.approx([2.024, 2.0])
    assert once.epoch_offset_applied_ppm.tolist() == [-0.024, 0.0]
    assert once.epoch_offset_ppm.tolist() == [0.0, 0.0]
    twice = apply_epoch_offset(once)
    pd.testing.assert_frame_equal(twice, once)
    # the input is untouched and an old-style frame (no column at all) corrects once
    assert raw.CH4_ppm.tolist() == [2.0, 2.0] and "epoch_offset_applied_ppm" not in raw
    old = apply_epoch_offset(raw.drop(columns="epoch_offset_ppm"))
    pd.testing.assert_frame_equal(old, once)
    # apply=False leaves a raw frame raw, so it can still be corrected afterwards
    assert apply_epoch_offset(raw, apply=False) is raw
    pd.testing.assert_frame_equal(
        apply_epoch_offset(apply_epoch_offset(raw, False)), once
    )
