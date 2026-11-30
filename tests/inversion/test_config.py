"""Tests for InversionConfig and MDM component configuration."""

from pathlib import Path

import cartopy
import numpy as np
import pandas as pd
import pytest
from cartopy.io.img_tiles import GoogleTiles

from slv.inversion.config import InversionConfig
from slv.inversion.mdm import DEFAULT_MDM_CONFIG, get_mdm_comp_configs

# ---------------------------------------------------------------------------
# get_mdm_comp_configs
# ---------------------------------------------------------------------------


class TestGetMdmCompConfigs:
    def test_returns_all_default_components(self):
        components = get_mdm_comp_configs({})
        assert len(components) == len(DEFAULT_MDM_CONFIG)

    def test_component_order_matches_defaults(self):
        components = get_mdm_comp_configs({})
        assert [c["name"] for c in components] == list(DEFAULT_MDM_CONFIG.keys())

    def test_default_values_are_preserved(self):
        components = get_mdm_comp_configs({})
        for comp in components:
            defaults = DEFAULT_MDM_CONFIG[comp["name"]]
            for key, val in defaults.items():
                assert comp[key] == val

    def test_override_single_std(self):
        components = get_mdm_comp_configs({"part": {"std": 0.001}})
        part = next(c for c in components if c["name"] == "part")
        assert part["std"] == 0.001

    def test_override_does_not_affect_other_keys_in_same_component(self):
        components = get_mdm_comp_configs({"part": {"std": 0.001}})
        part = next(c for c in components if c["name"] == "part")
        assert part["correlated"] == DEFAULT_MDM_CONFIG["part"]["correlated"]

    def test_override_does_not_affect_other_components(self):
        components = get_mdm_comp_configs({"part": {"std": 0.001}})
        instr = next(c for c in components if c["name"] == "instr")
        assert instr["std"] == DEFAULT_MDM_CONFIG["instr"]["std"]

    def test_override_multiple_components(self):
        components = get_mdm_comp_configs(
            {"part": {"std": 0.001}, "bg": {"scale": "10d"}}
        )
        part = next(c for c in components if c["name"] == "part")
        bg = next(c for c in components if c["name"] == "bg")
        assert part["std"] == 0.001
        assert bg["scale"] == "10d"
        assert bg["std"] == DEFAULT_MDM_CONFIG["bg"]["std"]

    @pytest.mark.parametrize(
        "config, bad",
        [
            ({"transport": {"fracton": 0.1}}, "fracton"),
            ({"bg": {"sclae": "1d"}}, "sclae"),
            ({"bg": {"shraed": True}}, "shraed"),
            ({"part": {"fraction": 0.1}}, "fraction"),  # part is not multiplicative
            ({"part": {"new_key": "foo"}}, "new_key"),
        ],
    )
    def test_unknown_parameter_raises_naming_it(self, config, bad):
        with pytest.raises(
            ValueError, match=rf"component '\w+' has no parameter.*{bad}"
        ):
            get_mdm_comp_configs(config)
        with pytest.raises(ValueError, match=bad):
            InversionConfig(mdm_config=config)

    def test_parameters_of_each_component_type_are_accepted(self):
        get_mdm_comp_configs(
            {
                "transport": {"fraction": 0.5, "scale_on": "obs", "scale": "1d"},
                "subhour": {"fraction": 1.0},
                "bg": {
                    "std": 0.02,
                    "interday": False,
                    "correlated": True,
                    "shared": True,
                },
                "aggr": {"multiplicative": True, "fraction": 1.0},
            }
        )


# ---------------------------------------------------------------------------
# InversionConfig — basic defaults
# ---------------------------------------------------------------------------


class TestInversionConfigDefaults:
    def test_default_instantiation(self):
        config = InversionConfig()
        assert config.tstart == "2015-06-01"
        assert config.tend == "2025-02-01"
        assert config.sites == ["wbb"]
        assert config.flux_freq == "MS"
        assert config.cache is False

    def test_default_mdm_config_is_empty_dict(self):
        config = InversionConfig()
        assert config.mdm_config == {}

    def test_default_mdm_components_count(self):
        config = InversionConfig()
        assert len(config.mdm_components) == len(DEFAULT_MDM_CONFIG)

    def test_default_cache_overwrite_is_empty_list(self):
        config = InversionConfig()
        assert config.cache_overwrite == []

    def test_bias_std_is_none_by_default(self):
        config = InversionConfig()
        assert config.bias_std is None

    def test_bias_freq_is_none_by_default(self):
        config = InversionConfig()
        assert config.bias_freq is None
        assert config.bias_time_bins.equals(config.flux_time_bins)


class TestChecksAtConstruction:
    """Settings that used to fail only after the obs, prior and Jacobian were built."""

    def test_aggregate_obs_true_raises(self):
        with pytest.raises(TypeError, match="aggregate_obs.*True"):
            InversionConfig(aggregate_obs=True)

    def test_aggregate_obs_non_string_raises(self):
        with pytest.raises(TypeError, match="aggregate_obs"):
            InversionConfig(aggregate_obs=24)

    @pytest.mark.parametrize("value", [False, None, "1D", "12h"])
    def test_aggregate_obs_valid_values(self, value):
        assert InversionConfig(aggregate_obs=value).aggregate_obs == value

    @pytest.mark.parametrize("pct", [-1, 100.1, 150])
    def test_jacobian_coverage_percentile_out_of_range_raises(self, pct):
        with pytest.raises(ValueError, match="jacobian_coverage_percentile.*0 to 100"):
            InversionConfig(jacobian_coverage_percentile=pct)

    @pytest.mark.parametrize("pct", [None, 0, 10, 100])
    def test_jacobian_coverage_percentile_valid_values(self, pct):
        InversionConfig(jacobian_coverage_percentile=pct)

    @pytest.mark.parametrize("hours", [[24], [12, -1], [0, 13, 25]])
    def test_subset_hours_out_of_range_raises(self, hours):
        with pytest.raises(ValueError, match="subset_hours.*0 to 23"):
            InversionConfig(subset_hours=hours)

    @pytest.mark.parametrize("hours", [[0], [23], list(range(24))])
    def test_subset_hours_valid_values(self, hours):
        InversionConfig(subset_hours=hours)


class TestBiasStd:
    def test_one_std_is_kept_as_given(self):
        assert InversionConfig(bias_std=1).bias_std == 1
        assert type(InversionConfig(bias_std=1).bias_std) is int

    def test_a_dict_becomes_a_series_by_interval_start(self):
        config = InversionConfig(bias_std={"2020-01-02": 0.02, "2020-01-01": 0.01})
        std = config.bias_std
        assert isinstance(std, pd.Series)
        assert list(std.index) == list(pd.to_datetime(["2020-01-01", "2020-01-02"]))
        assert std.index.name == "obs_time"
        assert std.tolist() == [0.01, 0.02]

    def test_the_callers_series_is_not_changed(self):
        given = pd.Series([0.02, 0.01], index=["2020-01-02", "2020-01-01"])
        InversionConfig(bias_std=given)
        assert list(given.index) == ["2020-01-02", "2020-01-01"]

    def test_setting_it_later_is_checked_too(self):
        config = InversionConfig()
        config.bias_std = {"2020-01-01": 0.01}
        assert isinstance(config.bias_std, pd.Series)
        with pytest.raises(ValueError, match="not negative"):
            config.bias_std = -1.0

    def test_a_start_given_twice_raises(self):
        index = pd.to_datetime(["2020-01-01", "2020-01-01"])
        with pytest.raises(ValueError, match="twice"):
            InversionConfig(bias_std=pd.Series([0.01, 0.02], index=index))


def test_default_tiler_survives_a_race_for_the_cache_folder(tmp_path, monkeypatch):
    """
    Another process makes cartopy's tile cache folder between cartopy's check for it
    and its own ``mkdir``: two test workers, or two sweep jobs on one node, each
    building a config.
    """
    cache_dir = tmp_path / "cartopy_cache"
    monkeypatch.setitem(cartopy.config, "cache_dir", cache_dir)
    real_mkdir = Path.mkdir
    raced = []

    def mkdir_after_the_other_process(self, *args, **kwargs):
        if not raced:
            raced.append(self)
            real_mkdir(self, parents=True, exist_ok=True)  # the other process wins
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", mkdir_after_the_other_process)

    config = InversionConfig()

    # The folder cartopy lost the race for was its tile cache, so the race was run.
    assert raced and raced[0].is_relative_to(cache_dir)
    assert isinstance(config.tiler, GoogleTiles)
    assert config.tiler.cache_path == cache_dir


# ---------------------------------------------------------------------------
# InversionConfig — mdm_config override
# ---------------------------------------------------------------------------


class TestInversionConfigMdm:
    def test_mdm_override_std(self):
        config = InversionConfig(mdm_config={"part": {"std": 0.001}})
        part = next(c for c in config.mdm_components if c["name"] == "part")
        assert part["std"] == 0.001

    def test_mdm_override_does_not_change_other_components(self):
        config = InversionConfig(mdm_config={"part": {"std": 0.001}})
        bg = next(c for c in config.mdm_components if c["name"] == "bg")
        assert bg["std"] == DEFAULT_MDM_CONFIG["bg"]["std"]


# ---------------------------------------------------------------------------
# InversionConfig — time properties
# ---------------------------------------------------------------------------


class TestInversionConfigTime:
    def test_time_range_returns_timestamps(self):
        config = InversionConfig(tstart="2020-01-01", tend="2021-01-01")
        t0, t1 = config.time_range
        assert t0 == pd.Timestamp("2020-01-01")
        assert t1 == pd.Timestamp("2021-01-01")

    def test_flux_times_monthly_length(self):
        config = InversionConfig(tstart="2020-01-01", tend="2020-04-01", flux_freq="MS")
        assert len(config.flux_times) == 3

    def test_flux_times_monthly_values(self):
        config = InversionConfig(tstart="2020-01-01", tend="2020-04-01", flux_freq="MS")
        assert config.flux_times[0] == pd.Timestamp("2020-01-01")
        assert config.flux_times[-1] == pd.Timestamp("2020-03-01")

    def test_flux_time_bins_count(self):
        config = InversionConfig(tstart="2020-01-01", tend="2020-04-01", flux_freq="MS")
        assert len(config.flux_time_bins) == 3

    def test_subset_hours_utc_conversion(self):
        # Mountain Standard Time is UTC-7
        config = InversionConfig(subset_hours=[12, 13], utc_offset=-7)
        assert config.subset_hours_utc == [19, 20]

    def test_subset_hours_utc_wraps_midnight(self):
        config = InversionConfig(subset_hours=[23], utc_offset=-1)
        # 23 - (-1) = 24 -> wraps to 0
        assert config.subset_hours_utc == [0]


# ---------------------------------------------------------------------------
# InversionConfig — spatial properties
# ---------------------------------------------------------------------------


class TestInversionConfigSpatial:
    @pytest.fixture
    def config(self):
        return InversionConfig(
            xmin=-112.0, xmax=-110.0, ymin=39.0, ymax=41.0, dx=0.1, dy=0.05
        )

    def test_bbox(self, config):
        assert config.bbox == (-112.0, 39.0, -110.0, 41.0)

    def test_extent(self, config):
        assert config.extent == (-112.0, -110.0, 39.0, 41.0)

    def test_map_extent_adds_buffer(self, config):
        xmin, xmax, ymin, ymax = config.map_extent
        assert xmin < config.xmin
        assert xmax > config.xmax
        assert ymin < config.ymin
        assert ymax > config.ymax

    def test_resolution(self, config):
        assert config.resolution == "0.1x0.05"


# ---------------------------------------------------------------------------
# InversionConfig — grid / state_grid
# ---------------------------------------------------------------------------

RESOLUTIONS = [0.002, 0.005, 0.01, 0.02, 0.025, 0.03, 0.05, 0.1, 0.15]


class TestInversionConfigGrid:
    """
    The prior's grid and the Jacobian's state_grid must enumerate the same cells:
    the Jacobian is placed on the prior's cells, a cell it lacks getting zeros.
    """

    @pytest.mark.parametrize("d", RESOLUTIONS)
    def test_grid_matches_state_grid(self, d):
        config = InversionConfig(dx=d, dy=d)
        x, y = config.state_grid.axes
        np.testing.assert_array_equal(config.grid["lon"].values, x)
        np.testing.assert_array_equal(config.grid["lat"].values, y)

    @pytest.mark.parametrize("d", RESOLUTIONS)
    def test_cells_cover_domain_snapped_outward(self, d):
        config = InversionConfig(dx=d, dy=d)
        x, y = config.state_grid.axes
        for centres, lo, hi in (
            (x, config.xmin, config.xmax),
            (y, config.ymin, config.ymax),
        ):
            assert centres[0] - d / 2 == pytest.approx(lo)
            assert centres[-1] + d / 2 >= hi - 1e-9  # the domain is covered
            assert centres[-1] - d / 2 < hi - 1e-9  # by no more than one extra cell

    @pytest.mark.parametrize("d", [0.05, 0.1])
    def test_production_resolutions_unchanged(self, d):
        # The grid used to come from lair.geo.generate_regular_grid; keep those cells.
        from lair.geo import generate_regular_grid

        config = InversionConfig(dx=d, dy=d)
        old = generate_regular_grid(
            config.xmin,
            config.xmax,
            d,
            config.ymin,
            config.ymax,
            d,
            x_label="lon",
            y_label="lat",
        )
        np.testing.assert_array_equal(config.grid["lon"].values, old["lon"].values)
        np.testing.assert_array_equal(config.grid["lat"].values, old["lat"].values)

    def test_float_error_does_not_drop_last_row(self):
        # (40.93 - 40.45) / 0.01 = 47.99999999999969: stilt used to count 47 rows.
        config = InversionConfig(dx=0.01, dy=0.01)
        assert len(config.state_grid.axes[1]) == 48

    def test_centres_are_not_rounded_off(self):
        # lair rounded 0.025-deg centres to 3 decimals (40.9125 -> 40.912).
        lat = InversionConfig(dx=0.025, dy=0.025).grid["lat"].values
        assert 40.9125 in lat
        assert lat[-1] == pytest.approx(40.9375)

    def test_grid_crs(self):
        grid = InversionConfig().grid
        assert grid.dims == ("lat", "lon")
        assert grid.rio.crs.to_epsg() == 4326


# ---------------------------------------------------------------------------
# InversionConfig — cache_overwrite variants
# ---------------------------------------------------------------------------


class TestInversionConfigCacheOverwrite:
    def test_cache_overwrite_list(self):
        config = InversionConfig(cache_overwrite=["obs", "prior_error"])
        assert config.cache_overwrite == ["obs", "prior_error"]

    def test_cache_overwrite_all_string(self):
        config = InversionConfig(cache_overwrite="all")
        assert config.cache_overwrite == "all"

    def test_cache_overwrite_single_string(self):
        config = InversionConfig(cache_overwrite="obs")
        assert config.cache_overwrite == "obs"


def test_stilt_project_dir_env_override(monkeypatch):
    from pathlib import Path

    from slv.inversion.config import DEFAULT_STILT_PROJECT, stilt_project_dir

    monkeypatch.delenv("SLV_STILT_DIR", raising=False)
    assert stilt_project_dir() == Path(DEFAULT_STILT_PROJECT)
    monkeypatch.setenv("SLV_STILT_DIR", "/tmp/other_stilt")
    assert stilt_project_dir() == Path("/tmp/other_stilt")


def test_stilt_project_dir_empty_variable_counts_as_unset(monkeypatch):
    from slv.inversion.config import DEFAULT_STILT_PROJECT, stilt_project_dir

    # An empty variable (`export SLV_STILT_DIR=`) is not the current directory.
    monkeypatch.setenv("SLV_STILT_DIR", "")
    assert stilt_project_dir() == Path(DEFAULT_STILT_PROJECT)


def test_config_stilt_project_empty_variable_counts_as_unset(monkeypatch):
    from slv.inversion.config import DEFAULT_STILT_PROJECT

    monkeypatch.setenv("SLV_STILT_DIR", "")
    assert InversionConfig().stilt_project == DEFAULT_STILT_PROJECT


def test_config_stilt_project_follows_the_variable(monkeypatch):
    # The config keeps the string as given (the cache keys see it).
    monkeypatch.setenv("SLV_STILT_DIR", "/tmp/other_stilt/")
    assert InversionConfig().stilt_project == "/tmp/other_stilt/"


# ---------------------------------------------------------------------------
# InversionConfig — validation and derived values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        {"flux_freq": "W"},
        {"bias_grouping": "org"},
        {"background": "ctstilt"},
        {"prior": "vulcan"},
        {"mdm_config": {"transport_pbl": {"std": 0.1}}},
        {"dx": 0.0},
        {"xmin": -111.0, "xmax": -112.0},
        {"bias_freq": "W"},
        {"bias_std": -0.1},
        {"bias_std": float("nan")},
        {"bias_std": {"2020-01-01": 0.01, "2020-01-02": float("nan")}},
        {"bias_std": {"2020-01-01": 0.01, "2020-01-02": -0.01}},
        # daily fluxes from mid-January, monthly offsets: not whole months
        {
            "flux_freq": "D",
            "tstart": "2020-01-15",
            "tend": "2020-02-01",
            "bias_freq": "MS",
        },
    ],
)
def test_invalid_settings_fail_at_construction(bad):
    # these used to fail only after the Jacobian build or the solve
    with pytest.raises(ValueError):
        InversionConfig(**bad)


def test_min_sims_per_interval_is_gone():
    # it was read and never applied (#45); a config that sets it now fails loudly
    with pytest.raises(TypeError, match="min_sims_per_interval"):
        InversionConfig(min_sims_per_interval=70)


@pytest.mark.parametrize(
    ("kwargs", "covered"),
    [
        # 2W is anchored on Sundays: 2016-01-01 is a Friday
        (
            {"tstart": "2016-01-01", "tend": "2016-03-01", "flux_freq": "2W"},
            "2016-01-03 00:00:00 to 2016-02-28",
        ),
        (
            {"tstart": "2016-01-15", "tend": "2016-04-15", "flux_freq": "MS"},
            "2016-02-01 00:00:00 to 2016-04-01",
        ),
        # the default range, 2015-06-01 to 2025-02-01, is not on year boundaries
        ({"flux_freq": "YS"}, "2016-01-01 00:00:00 to 2025-01-01"),
        (
            {"tstart": "2016-02-01", "tend": "2017-01-01", "flux_freq": "QS"},
            "2016-04-01 00:00:00 to 2017-01-01",
        ),
        ({"tstart": "2016-02-01", "tend": "2016-03-01", "flux_freq": "YS"}, "be empty"),
    ],
)
def test_flux_time_bins_off_the_flux_freq_boundaries_raise(kwargs, covered):
    # whole periods would cover less than tstart..tend, leaving obs with no flux to fit
    with pytest.raises(ValueError, match="must be on flux_freq") as error:
        InversionConfig(**kwargs)
    assert covered in str(error.value)


def test_flux_time_bins_off_the_boundaries_raise_after_a_change():
    config = InversionConfig(tstart="2016-01-01", tend="2024-01-01", flux_freq="YS")
    config.tstart = "2016-02-01"
    with pytest.raises(ValueError, match="must be on flux_freq"):
        _ = config.flux_time_bins


@pytest.mark.parametrize(
    ("flux_freq", "n"),
    [("YS", 8), ("QS", 32), ("MS", 96), ("D", 2922)],
)
def test_flux_time_bins_cover_the_time_range(flux_freq, n):
    # paper 1's range (2016 to 2023)
    config = InversionConfig(
        tstart="2016-01-01", tend="2024-01-01", flux_freq=flux_freq
    )
    bins = config.flux_time_bins
    assert len(bins) == n
    assert bins[0].left == pd.Timestamp("2016-01-01")
    assert bins[-1].right == pd.Timestamp("2024-01-01")
    assert bins.is_non_overlapping_monotonic


def test_biweekly_flux_time_bins_start_on_a_sunday():
    config = InversionConfig(tstart="2016-01-03", tend="2016-02-28", flux_freq="2W")
    assert [str(b.left.date()) for b in config.flux_time_bins] == [
        "2016-01-03",
        "2016-01-17",
        "2016-01-31",
        "2016-02-14",
    ]


def test_derived_values_follow_field_changes():
    config = InversionConfig(dx=0.05, dy=0.05)
    assert config.grid.sizes["lon"] == 9
    config.dx = 0.1
    assert config.grid.sizes["lon"] == 5
    assert config.state_grid.xres == 0.1


def test_location_site_map_matches_within_a_metre():
    from slv.inversion.pipelines import build_location_site_map
    from slv.measurements.sites import load_site_config

    site_config = load_site_config()
    exact = "-111.847672_40.766189_35"
    off_50m = "-111.848272_40.766189_35"  # 0.0006 deg of longitude
    mapper = build_location_site_map([exact, off_50m], site_config)
    assert mapper == {exact: "wbb"}


def test_defaults_are_the_setup_the_mdm_was_calibrated_on():
    # DEFAULT_MDM_CONFIG's subhour and transport fractions were tuned on daily means
    cfg = InversionConfig()
    assert cfg.aggregate_obs == "1D"
    assert cfg.min_obs_per_interval == 1
