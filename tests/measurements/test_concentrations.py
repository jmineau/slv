"""Tests for load_concentrations, with the UATAQ reader monkeypatched."""

import pandas as pd
import pytest
import uataq

from slv.domain import UTC_OFFSET
from slv.measurements import concentrations
from slv.measurements.concentrations import load_concentrations
from slv.measurements.sites import load_site_config


def fake_calibrated_lgr(site, instruments, **kwargs):
    """Stand-in for uataq.read_data: calibrated lgr_ugga columns (no H2O)."""
    df = pd.DataFrame(
        {
            "Time_UTC": pd.date_range("2024-01-01", periods=4, freq="1h"),
            "CO2d_ppm_cal": 420.0,
            "ID_CO2": -10.0,
            "CH4d_ppm_cal": [2.0, 2.1, 2.2, 2.3],
            "ID_CH4": -10.0,
            "QAQC_Flag": 0,
        }
    ).set_index("Time_UTC")
    return {instruments: df}


@pytest.fixture
def fake_uataq(monkeypatch):
    monkeypatch.setattr(concentrations.uataq, "read_data", fake_calibrated_lgr)


def test_org_without_instruments_skipped(fake_uataq):
    # uta (NOAA GML) has no instruments in site_config.csv
    with (
        pytest.warns(UserWarning, match="No instruments configured"),
        pytest.raises(ValueError, match="No data loaded"),
    ):
        load_concentrations("CH4", orgs="NOAA GML")


def test_site_without_instruments_skipped(fake_uataq):
    with pytest.warns(UserWarning, match="No instruments configured for site arc"):
        obs = load_concentrations("CH4", sites=["arc", "wbb"])
    assert set(obs["site"]) == {"wbb"}


def test_missing_pollutant_column_skipped(fake_uataq):
    # Calibrated lgr_ugga files have no H2O; CH4 should still load
    with pytest.warns(UserWarning, match="No H2O column"):
        obs = load_concentrations(["CH4", "H2O"], sites="wbb")
    assert "CH4" in obs.columns
    assert "H2O" not in obs.columns
    assert len(obs) == 4


def test_only_missing_pollutant_raises_no_data(fake_uataq):
    with (
        pytest.warns(UserWarning, match="No H2O column"),
        pytest.raises(ValueError, match="No data loaded"),
    ):
        load_concentrations("H2O", sites="wbb")


def test_time_local_uses_domain_offset(fake_uataq):
    obs = load_concentrations("CH4", sites="wbb")
    assert UTC_OFFSET == -7
    expected = obs["Time_UTC"] - pd.Timedelta(hours=7)
    pd.testing.assert_series_equal(obs["Time_local"], expected, check_names=False)


def test_non_numeric_column_warns_and_stays_text(fake_uataq):
    site_config = load_site_config().astype({"latitude": object})
    site_config.loc["wbb", "latitude"] = "n/a"
    with pytest.warns(UserWarning, match="Could not convert column latitude"):
        obs = load_concentrations(
            "CH4", sites="wbb", include_location=True, site_config=site_config
        )
    assert obs["latitude"].eq("n/a").all()


def test_wyoming_lab_points_to_its_own_reader(fake_uataq):
    with (
        pytest.warns(UserWarning, match="slv.measurements.mobile.wyoming"),
        pytest.raises(ValueError, match="No data loaded"),
    ):
        load_concentrations("CH4", sites="wyo")


def test_unknown_site_raises_naming_it(fake_uataq):
    with pytest.raises(ValueError, match="wbbb"):
        load_concentrations("CH4", sites=["wbb", "wbbb"])


def test_reader_without_files_warns_and_other_sites_load(monkeypatch):
    def read_data(site, instruments, **kwargs):
        if site == "hdp":
            raise uataq.errors.ReaderError("no files")
        return fake_calibrated_lgr(site, instruments)

    monkeypatch.setattr(concentrations.uataq, "read_data", read_data)
    with pytest.warns(UserWarning, match="Failed to load .* for hdp"):
        obs = load_concentrations("CH4", sites=["wbb", "hdp"])
    assert set(obs["site"]) == {"wbb"}


def test_reader_bug_is_raised(monkeypatch):
    def read_data(site, instruments, **kwargs):
        raise TypeError("a bug inside the reader")

    monkeypatch.setattr(concentrations.uataq, "read_data", read_data)
    with pytest.raises(TypeError, match="a bug"):
        load_concentrations("CH4", sites="wbb")


def test_daq_site_without_files_warns(monkeypatch, tmp_path):
    monkeypatch.setattr(concentrations, "get_data_dir", lambda name: tmp_path)
    with (
        pytest.warns(UserWarning, match="No DAQ files found for bv"),
        pytest.raises(ValueError, match="No data loaded"),
    ):
        load_concentrations("CH4", sites="bv")


def test_daq_site_reads_its_files_for_the_time_range(monkeypatch, tmp_path):
    """The DAQ branch: files under ``$SLV_DAQ_DIR``, cut to ``time_range``, ID flags honored."""
    monkeypatch.setattr(concentrations, "get_data_dir", lambda name: tmp_path)
    folder = tmp_path / "formaldehyde_methane/data/bv/picarro_g2307/calibrated"
    folder.mkdir(parents=True)
    pd.DataFrame(
        {
            "Time_UTC": pd.date_range("2024-01-01", periods=4, freq="1h"),
            "CH4d_ppm_cal": [2.0, 2.1, 2.2, 2.3],
            "H2COd_ppm_cal": 1.0,
            "ID": [-10.0, -10.0, 0.0, -10.0],  # the third is a zero or flush, not air
        }
    ).to_csv(folder / "2024_01_calibrated.dat", index=False)
    # a month outside the range is not parsed (this file would not parse)
    (folder / "2024_03_calibrated.dat").write_text("not a DAQ file\n")

    obs = load_concentrations(
        "CH4",
        sites="bv",
        time_range=(pd.Timestamp("2024-01-01 01:00"), pd.Timestamp("2024-01-01 03:00")),
    )

    # 00:00 is outside the range; 03:00, its end, is kept (a window includes its end);
    # 02:00 fails the ID check
    assert obs["Time_UTC"].tolist() == list(
        pd.to_datetime(["2024-01-01 01:00", "2024-01-01 03:00"])
    )
    assert obs["CH4"].tolist() == [2.1, 2.3]
    assert set(obs["site"]) == {"bv"} and set(obs["org"]) == {"DAQ"}
    assert set(obs["instrument"]) == {"picarro_g2307"}


def test_mobile_site_is_merged_with_its_gps_and_gets_its_location(monkeypatch):
    """The mobile branch: ``merge_with_gps`` is called and its fixes become lat/lon."""
    monkeypatch.setattr(concentrations.uataq, "read_data", fake_calibrated_lgr)
    seen = {}

    def fake_merge(site, org, obs, **kwargs):
        seen.update(site=site, org=org, **kwargs)
        return obs.assign(Latitude_deg=40.7, Longitude_deg=-111.9, Altitude_msl=1300.0)

    monkeypatch.setattr(concentrations, "merge_with_gps", fake_merge)
    # the fake qaqc files have no raw CH4 column, so lgr_ugga_manual_cal is skipped
    with pytest.warns(UserWarning, match="lgr_ugga_manual_cal"):
        obs = load_concentrations("CH4", sites=["trx01", "wbb"], mobile_kwargs={"x": 1})

    assert seen["site"] == "trx01" and seen["org"] == "UATAQ" and seen["x"] == 1
    mobile = obs[obs.site == "trx01"]
    assert mobile.is_mobile.all() and (mobile.latitude == 40.7).all()
    assert (mobile.longitude == -111.9).all() and (mobile.height == 4).all()
    # height above sea level is named so: a receptor's ``altitude`` is above ground
    assert (mobile.altitude_msl == 1300.0).all() and "altitude" not in obs
    station = obs[obs.site == "wbb"]
    assert not station.is_mobile.any()
    assert (station.latitude == 40.766189).all()  # from site_config


def test_lgr_h2o_is_blank_where_id_co2_marks_the_period_bad(monkeypatch):
    # #291: the qaqc files have ID_CO2 and ID_CH4 but no ID_H2O
    def fake_qaqc_lgr(site, instruments, **kwargs):
        df = pd.DataFrame(  # CO2 is a reference tank in the second row only
            {
                "Time_UTC": pd.date_range("2024-01-01", periods=2, freq="10s"),
                "CH4d_ppm": [2.05, 2.06],
                "CO2d_ppm": [420.0, 380.0],
                "H2O_ppm": [13770.0, 35.0],
                "ID_CH4": [-10.0, -10.0],
                "ID_CO2": [-10.0, 380.0],
                "QAQC_Flag": 0,
            }
        ).set_index("Time_UTC")
        return {instruments: df}

    monkeypatch.setattr(concentrations.uataq, "read_data", fake_qaqc_lgr)
    site_config = load_site_config()
    site_config.loc["wbb", "instruments"] = "lgr_ugga_manual_cal"
    obs = load_concentrations(["CH4", "H2O"], sites="wbb", site_config=site_config)
    assert obs["CH4"].tolist() == [2.05, 2.06]
    assert obs["H2O"].isna().tolist() == [False, True]
    assert obs["H2O"].iloc[0] == 13770.0
    h2o = load_concentrations("H2O", sites="wbb", site_config=site_config)
    assert h2o["H2O"].tolist() == [13770.0]


def qc_reader(**row1):
    """Reader of two 05:00 and 06:00 MST rows; row 1 gets ``row1`` columns."""

    def read(site, instruments, **kwargs):
        df = pd.DataFrame(
            {
                "Time_UTC": pd.date_range("2024-01-01 12:00", periods=2, freq="1h"),
                "CO2d_ppm_cal": 420.0,
                "ID_CO2": -10.0,
                "CH4d_ppm_cal": 2.0,
                "ID_CH4": -10.0,
                "QAQC_Flag": 0,
            }
        )
        for col, value in row1.items():
            df.loc[1, col] = value
        return {instruments: df.set_index("Time_UTC")}

    return read


@pytest.mark.parametrize(
    ("row1", "kwargs", "kept"),
    [
        ({}, {}, [0, 1]),
        ({"ID_CH4": 0}, {}, [0]),
        ({"QAQC_Flag": 7}, {}, [0]),
        ({"QAQC_Flag": -64}, {}, [0, 1]),  # CH4's extra default flags
        ({"CH4d_ppm_cal": -999.0}, {}, [0]),
        ({"CH4d_ppm_cal": 301.0}, {}, [0]),
        ({"CH4d_ppm_cal": 301.0}, {"valid_range": {"CH4": (1.7, 400)}}, [0, 1]),
        ({"CH4d_ppm_cal": 301.0}, {"valid_range": {"CO2": (400, 500)}}, [0]),
        ({"QAQC_Flag": 7}, {"valid_flags": {"CH4": {0, 7}}}, [0, 1]),
        ({}, {"valid_flags": {"CH4": {7}}}, []),
        ({}, {"subset_hours": [5]}, [0]),
        ({}, {"subset_hours": [5, 6]}, [0, 1]),
    ],
    ids=[
        "all-good",
        "bad-id",
        "bad-flag",
        "ch4-default-flag",
        "below-range",
        "above-range",
        "range-override",
        "range-override-other-pollutant",
        "flags-override",
        "flags-override-drops-every-row",
        "subset-hours-one",
        "subset-hours-both",
    ],
)
def test_concentration_qc(monkeypatch, row1, kwargs, kept):
    monkeypatch.setattr(concentrations.uataq, "read_data", qc_reader(**row1))
    times = pd.date_range("2024-01-01 12:00", periods=2, freq="1h")
    obs = load_concentrations("CH4", sites="wbb", **kwargs)
    assert list(obs["Time_UTC"]) == list(times[kept])


def test_bad_value_of_one_pollutant_keeps_the_other(monkeypatch):
    monkeypatch.setattr(
        concentrations.uataq, "read_data", qc_reader(ID_CO2=0, CH4d_ppm_cal=2.5)
    )
    obs = load_concentrations(["CH4", "CO2"], sites="wbb")
    assert list(obs["CH4"]) == [2.0, 2.5]
    assert obs["CO2"].isna().tolist() == [False, True]


@pytest.mark.parametrize(("filter_pcaps", "kept"), [(False, [0, 1]), (True, [1])])
def test_filter_pcaps_drops_the_pcap_hours(monkeypatch, filter_pcaps, kept):
    monkeypatch.setattr(concentrations.uataq, "read_data", qc_reader())
    # stand-in for the PCAP events (no sounding data in CI): the first hour is in one
    monkeypatch.setattr(concentrations, "filter_pcap_events", lambda df: df.iloc[1:])
    obs = load_concentrations("CH4", sites="wbb", filter_pcaps=filter_pcaps)
    times = pd.date_range("2024-01-01 12:00", periods=2, freq="1h")
    assert list(obs["Time_UTC"]) == list(times[kept])
