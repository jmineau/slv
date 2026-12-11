"""
Tests for the inversion's obs loading (slv.inversion.data): the spike filter, tower-only
runs, receptor-paired mobile obs and the sub-hour std.
"""

import os
import time

import numpy as np
import pandas as pd
import pytest

from slv.inversion import background as bg
from slv.inversion import data as data_module
from slv.inversion._once import one_run
from slv.inversion.config import InversionConfig
from slv.inversion.data import (
    _drop_spike_days,
    get_slv_observations,
    get_slv_subhour_std,
    load_mobile_obs,
)
from slv.measurements import concentrations
from slv.measurements.sites import load_site_config

SITE_CONFIG = load_site_config()


def native_record(days=10, spiky_day=3, site="wbb"):
    """Four 15-min samples an hour, 20-21 UTC each day; one day with a plume."""
    rows = []
    for d in range(days):
        for i, minute in enumerate((0, 15, 30, 45)):
            ch4 = 2.0 + 0.001 * i
            if d == spiky_day and i == 2:
                ch4 += 0.5
            t = pd.Timestamp("2024-06-01 20:00") + pd.Timedelta(days=d, minutes=minute)
            local = t - pd.Timedelta(hours=7)
            rows.append({"Time_UTC": t, "Time_local": local, "site": site, "CH4": ch4})
    return pd.DataFrame(rows)


def test_spike_filter_drops_the_plume_day():
    obs = native_record()
    out = _drop_spike_days(obs, 0.9)
    days = pd.to_datetime(out.Time_UTC).dt.day.unique().tolist()
    assert 4 not in days and len(days) == 9  # 2024-06-04 is day index 3
    assert len(out) == len(obs) - 4


def test_spike_filter_is_per_site():
    obs = pd.concat(
        [native_record(site="wbb"), native_record(spiky_day=7, site="hdp")],
        ignore_index=True,
    )
    out = _drop_spike_days(obs, 0.9)
    dropped = obs.drop(out.index)
    assert dropped.groupby("site").Time_UTC.first().dt.day.to_dict() == {
        "hdp": 8,
        "wbb": 4,
    }


def test_spike_filter_drops_the_whole_local_day():
    # 23 and 00 UTC are 16:00 and 17:00 of one local day at UTC-7
    first, second = native_record(), native_record(spiky_day=-1)
    first["Time_UTC"] += pd.Timedelta(hours=3)
    second["Time_UTC"] += pd.Timedelta(hours=4)
    obs = pd.concat([first, second], ignore_index=True)
    dropped = obs.drop(_drop_spike_days(obs, 0.9, utc_offset=-7).index)
    local = dropped.Time_UTC - pd.Timedelta(hours=7)
    assert local.dt.day.unique().tolist() == [4] and len(dropped) == 8


def test_spike_filter_keeps_days_without_a_multi_point_hour():
    obs = (
        native_record(days=3)
        .groupby(pd.to_datetime(native_record(days=3).Time_UTC).dt.day)
        .head(1)
    )  # one sample per day: no within-hour std
    assert len(_drop_spike_days(obs, 0.5)) == len(obs)
    assert _drop_spike_days(obs.iloc[:0], 0.9).empty


@pytest.fixture
def aggregated(monkeypatch):
    """Native records in, aggregate_obs's arguments recorded (it passes rows through)."""
    seen = []

    def fake_aggregate(obs, **kwargs):
        seen.append(kwargs)
        return obs

    monkeypatch.setattr(
        data_module, "load_concentrations", lambda **kwargs: native_record()
    )
    monkeypatch.setattr(concentrations, "filter_pcap_events", lambda d: d)
    monkeypatch.setattr(data_module, "aggregate_obs", fake_aggregate)
    return seen


def test_tower_only_observations_need_no_trax_data(aggregated, monkeypatch):
    monkeypatch.delenv("SLV_USER_DATA_DIR", raising=False)
    monkeypatch.delenv("LINGROUP_DATA_DIR", raising=False)
    obs = get_slv_observations(["wbb"], SITE_CONFIG, ("2024-06-01", "2024-06-11"))
    assert "mobile_points" not in aggregated[0]
    assert obs.index.names == ["obs_location", "obs_time"]
    assert obs.index.get_level_values("obs_location").unique().tolist() == ["wbb"]


def test_a_mobile_site_needs_the_receptor_paired_obs(aggregated):
    # the raw TRAX record has none of obs.parquet's QC
    with pytest.raises(ValueError, match="mobile_obs"):
        get_slv_observations(
            ["wbb", "trx01"], SITE_CONFIG, ("2024-06-01", "2024-06-11")
        )


def test_spike_filter_is_applied_when_asked(aggregated):
    tr = ("2024-06-01", "2024-06-11")
    kept = get_slv_observations(["wbb"], SITE_CONFIG, tr, filter_spikes=True)
    assert len(kept) == 36  # the plume day's four samples are gone
    assert len(get_slv_observations(["wbb"], SITE_CONFIG, tr)) == 40


def test_mobile_obs_with_tz_aware_times():
    t = pd.DatetimeIndex(
        ["2024-06-01 19:30", "2024-06-01 20:30", "2024-06-02 20:30"], tz="UTC"
    )
    df = pd.DataFrame(
        {"obs_location": "-111.9_40.7_4", "obs_time": t, "CH4": [2.0, 2.1, 2.2]}
    )  # join keys as columns: set as the index
    out = load_mobile_obs(
        df,
        (pd.Timestamp("2024-06-01", tz="UTC"), pd.Timestamp("2024-06-02", tz="UTC")),
        subset_hours=[13],  # 20:30 UTC is 13:30 MST
        filter_pcaps=False,
    )
    assert out.CH4.tolist() == [2.1]


def test_subhour_std_without_data_is_empty(monkeypatch):
    monkeypatch.setattr(
        data_module, "load_concentrations", lambda **kwargs: native_record().iloc[:0]
    )
    out = get_slv_subhour_std(["wbb"], SITE_CONFIG, ("2024-06-01", "2024-06-02"))
    assert out.empty and out.index.names == ["obs_location", "obs_time"]


def test_one_run_reads_the_tower_record_once(aggregated, monkeypatch):
    # the obs, the sub-hour std and the rolling background each read it on their own
    reads = []

    def load(**kwargs):
        reads.append(kwargs)
        return native_record()

    monkeypatch.setattr(data_module, "load_concentrations", load)
    monkeypatch.setattr(bg, "aggregate_obs", lambda obs, **kwargs: obs)
    args = (["wbb"], SITE_CONFIG, ("2024-06-01", "2024-06-11"))

    def every_reader():
        return (
            get_slv_observations(*args),
            get_slv_subhour_std(*args),
            get_slv_subhour_std(*args, subset_hours=[13]),  # 20 UTC is 13 MST
            get_slv_subhour_std(*args, subset_hours=[14]),
            bg.get_rolling_background(*args, min_periods=1),
        )

    alone = every_reader()
    assert len(reads) == 5  # outside a run each reads for itself
    with one_run():
        shared = every_reader()
        get_slv_subhour_std(["hdp"], *args[1:])  # other sites are another record
    assert len(reads) == 7
    assert "subset_hours" not in reads[-1] and "filter_pcaps" not in reads[-1]
    assert len(shared[2]) == 10 and shared[3].empty  # each caller keeps its own hours
    for a, b in zip(alone, shared, strict=True):
        pd.testing.assert_series_equal(pd.Series(b.squeeze()), pd.Series(a.squeeze()))


def test_one_run_reads_the_tower_record_once_at_another_utc_offset(
    aggregated, monkeypatch
):
    reads = []

    def load(**kwargs):
        reads.append(kwargs["utc_offset"])
        return native_record()

    monkeypatch.setattr(data_module, "load_concentrations", load)
    monkeypatch.setattr(bg, "aggregate_obs", lambda obs, **kwargs: obs)
    args = (["wbb"], SITE_CONFIG, ("2024-06-01", "2024-06-11"))
    with one_run():
        get_slv_observations(*args, utc_offset=-8)
        shifted = bg.get_rolling_background(*args, min_periods=1, utc_offset=-8)
    assert reads == [-8]
    # the baseline uses every hour: the offset changes nothing in it
    pd.testing.assert_series_equal(
        shifted, bg.get_rolling_background(*args, min_periods=1)
    )


@pytest.mark.parametrize("sites", [["trx01"], []])
def test_subhour_std_skips_mobile_sites(monkeypatch, sites):
    monkeypatch.setattr(data_module, "load_concentrations", _must_not_load)
    assert get_slv_subhour_std(sites, SITE_CONFIG, ("2024-06-01", "2024-06-02")).empty


def _must_not_load(**kwargs):
    raise AssertionError("mobile sites should not be loaded")


def _mobile_obs():
    """Receptor-paired obs: two crossings and a dwell over one day (naive-UTC times)."""
    idx = pd.MultiIndex.from_tuples(
        [
            ("multi_aaaaaaaaaa", pd.Timestamp("2024-06-01 18:30")),  # 11:30 MST
            ("multi_aaaaaaaaaa", pd.Timestamp("2024-06-01 20:10")),  # 13:10 MST
            ("multi_bbbbbbbbbb", pd.Timestamp("2024-06-01 22:45")),  # 15:45 MST
            ("-111.92_40.72_4", pd.Timestamp("2024-06-02 00:20")),  # 17:20 MST
        ],
        names=["obs_location", "obs_time"],
    )
    return pd.DataFrame(
        {
            "CH4": [2.01, 2.02, 2.03, 2.04],
            "n": [18, 20, 19, 300],
            "kind": ["crossing"] * 3 + ["dwell"],
        },
        index=idx,
    )


def test_load_mobile_obs_returns_ch4_on_the_join_key():
    out = load_mobile_obs(
        _mobile_obs(), ("2024-06-01", "2024-06-03"), filter_pcaps=False
    )
    assert list(out.columns) == ["CH4"]
    assert out.index.names == ["obs_location", "obs_time"]
    assert len(out) == 4


def test_load_mobile_obs_time_range_is_half_open():
    out = load_mobile_obs(
        _mobile_obs(), ("2024-06-01 20:10", "2024-06-01 22:45"), filter_pcaps=False
    )
    assert out.index.get_level_values("obs_time").tolist() == [
        pd.Timestamp("2024-06-01 20:10")
    ]


def test_load_mobile_obs_local_hour_window():
    # afternoon 12-16 MST keeps 13:10 and 15:45, drops 11:30 and 17:20
    out = load_mobile_obs(
        _mobile_obs(),
        ("2024-06-01", "2024-06-03"),
        subset_hours=[12, 13, 14, 15, 16],
        filter_pcaps=False,
        utc_offset=-7,
    )
    local = (
        pd.DatetimeIndex(out.index.get_level_values("obs_time")) - pd.Timedelta(hours=7)
    ).hour
    assert sorted(local) == [13, 15]


def test_load_mobile_obs_accepts_tz_aware_range():
    rng = (pd.Timestamp("2024-06-01", tz="UTC"), pd.Timestamp("2024-06-03", tz="UTC"))
    assert len(load_mobile_obs(_mobile_obs(), rng, filter_pcaps=False)) == 4


def test_load_mobile_obs_applies_pcap_filter(monkeypatch):
    import slv.meteorology.pcaps as pcaps

    # pretend 2024-06-01 22:00-23:00 UTC is a PCAP event
    def fake(data, level=None):
        t = data.index
        return data[~((t >= "2024-06-01 22:00") & (t < "2024-06-01 23:00"))]

    monkeypatch.setattr(pcaps, "filter_pcap_events", fake)
    out = load_mobile_obs(
        _mobile_obs(), ("2024-06-01", "2024-06-03"), filter_pcaps=True
    )
    assert pd.Timestamp("2024-06-01 22:45") not in out.index.get_level_values(
        "obs_time"
    )
    assert len(out) == 3


def test_load_mobile_obs_reads_parquet(tmp_path):
    f = tmp_path / "trax_obs.parquet"
    _mobile_obs().to_parquet(f)
    assert (
        len(load_mobile_obs(f, ("2024-06-01", "2024-06-03"), filter_pcaps=False)) == 4
    )


def test_get_slv_observations_uses_mobile_obs_for_trax_only(monkeypatch):
    import slv.inversion.data as data
    from slv.measurements import load_site_config

    def boom(*a, **k):  # the slow GPS-merge path must not run when mobile_obs is given
        raise AssertionError(
            "load_concentrations should not be called for a TRAX-only run"
        )

    monkeypatch.setattr(data, "load_concentrations", boom)
    out = get_slv_observations(
        ["trx01"],
        load_site_config(),
        ("2024-06-01", "2024-06-03"),
        filter_pcaps=False,
        mobile_obs=_mobile_obs(),
    )
    assert set(out.index.get_level_values("obs_location")) == {
        "multi_aaaaaaaaaa",
        "multi_bbbbbbbbbb",
        "-111.92_40.72_4",
    }
    assert np.isclose(out.CH4.sum(), 2.01 + 2.02 + 2.03 + 2.04)


def test_mobile_obs_key_changes_when_the_file_is_rewritten(tmp_path):
    f = tmp_path / "trax_obs.parquet"
    _mobile_obs().to_parquet(f)
    cfg = InversionConfig(mobile_obs=f)
    k1 = cfg.mobile_obs_key
    assert k1 and str(f.resolve()) in k1
    time.sleep(0.01)
    _mobile_obs().assign(CH4=9.9).to_parquet(
        f
    )  # rebuilt in place, e.g. a new inlet lag
    os.utime(f)
    assert cfg.mobile_obs_key != k1
    assert InversionConfig().mobile_obs_key is None


def test_mobile_obs_key_is_a_forward_operator_dependency():
    from slv.inversion.cache import DEFAULT_COMPONENT_DEPS

    for comp in ("obs", "forward_operator", "modeldata_mismatch", "constant"):
        assert "mobile_obs_key" in DEFAULT_COMPONENT_DEPS[comp], comp


def test_split_sites():
    from slv.inversion.data import split_sites
    from slv.measurements.sites import load_site_config

    stationary, mobile = split_sites(["wbb", "trx01", "hw"], load_site_config())
    assert stationary == ["wbb", "hw"]
    assert mobile == ["trx01"]


def test_subhour_std_does_not_load_mobile_sites(monkeypatch):
    # mobile obs get 0 anyway; loading trx01 ran the full TRAX GPS merge for nothing
    import slv.inversion.data as data_module
    from slv.measurements.sites import load_site_config

    loaded = []

    def fake_load(pollutants, sites, **kwargs):
        loaded.append(list(sites))
        return pd.DataFrame(
            {
                "Time_UTC": pd.to_datetime(["2024-06-01 20:00", "2024-06-01 20:30"]),
                "site": "wbb",
                "CH4": [2.0, 2.2],
            }
        )

    monkeypatch.setattr(data_module, "load_concentrations", fake_load)
    monkeypatch.setattr(concentrations, "filter_pcap_events", lambda d: d)
    site_config = load_site_config()
    tr = ("2024-06-01", "2024-06-02")

    out = data_module.get_slv_subhour_std(["wbb", "trx01"], site_config, tr)
    assert loaded == [["wbb"]]
    assert out.loc[("wbb", pd.Timestamp("2024-06-01 20:00"))] > 0

    loaded.clear()
    out = data_module.get_slv_subhour_std(["trx01"], site_config, tr)
    assert loaded == []
    assert out.empty


def test_obs_hour_window_uses_the_configured_utc_offset(monkeypatch):
    # the obs filter used the fixed slv.domain offset whatever config.utc_offset said
    import slv.inversion.data as data_module
    from slv.measurements.sites import load_site_config

    seen = []

    def fake_load(pollutants, sites, **kwargs):
        seen.append(kwargs["utc_offset"])
        return pd.DataFrame(
            {
                "Time_UTC": pd.to_datetime(["2024-06-01 20:00"]),
                "site": ["wbb"],
                "CH4": [2.0],
            }
        )

    monkeypatch.setattr(data_module, "load_concentrations", fake_load)
    monkeypatch.setattr(concentrations, "filter_pcap_events", lambda d: d)
    monkeypatch.setattr(data_module, "aggregate_obs", lambda obs, **kwargs: obs)
    site_config = load_site_config()
    tr = ("2024-06-01", "2024-06-02")
    data_module.get_slv_observations(["wbb"], site_config, tr, utc_offset=-6)
    data_module.get_slv_subhour_std(["wbb"], site_config, tr, utc_offset=-6)
    assert seen == [-6, -6]
