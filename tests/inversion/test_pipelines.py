"""Tests for the inversion pipeline: the component cache, the bias block and the problem."""

import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fips import Operator, Problem, Space

from slv.inversion import mdm, pipelines
from slv.inversion.cache import _pkg_rev, _version_tag, fips_cache
from slv.inversion.config import InversionConfig
from slv.inversion.coverage import check_state_cells
from slv.inversion.pipelines import build_problem, get_bias, get_bias_std, obs_sites

from .conftest import (
    LATS,
    LONS,
    NO_BACKGROUND,
    NO_FOOTPRINT,
    OBS_INDEX,
    TIMES,
    jacobian,
    prior_series,
)

# ---------------------------------------------------------------------------
# fips_cache decorator
# ---------------------------------------------------------------------------


class TestFipsCache:
    """Test caching behaviour of the fips_cache decorator."""

    @staticmethod
    def component(calls):
        @fips_cache("test_data")
        def compute(config):
            calls.append(1)
            return {"value": 99}

        return compute

    def test_caching_disabled_always_calls_the_function(self):
        calls = []
        compute = self.component(calls)
        config = InversionConfig(cache=False)
        compute(config)
        compute(config)
        assert len(calls) == 2

    def test_first_call_saves_cache(self, tmp_path):
        self.component([])(InversionConfig(cache=str(tmp_path)))
        # flat (un-hashed) components live under .fips/<fips+pystilt version tag>/
        assert (tmp_path / ".fips" / _version_tag() / "test_data.pkl").exists()

    def test_second_call_loads_from_cache(self, tmp_path):
        calls = []
        compute = self.component(calls)
        assert compute(InversionConfig(cache=str(tmp_path))) == {"value": 99}
        assert compute(InversionConfig(cache=str(tmp_path))) == {"value": 99}
        assert len(calls) == 1

    @pytest.mark.parametrize(
        ("overwrite", "calls"),
        [("all", 2), (["test_data"], 2), ("test_data", 2), (["other_data"], 1)],
    )
    def test_cache_overwrite(self, tmp_path, overwrite, calls):
        seen = []
        compute = self.component(seen)
        config = InversionConfig(cache=str(tmp_path), cache_overwrite=overwrite)
        compute(config)
        compute(config)
        assert len(seen) == calls


def test_package_release_rekeys_obs_but_not_the_jacobian(tmp_path, monkeypatch):
    import slv.inversion.cache as cache

    @fips_cache("obs")
    def get_obs(config):
        return "obs"

    @fips_cache("forward_operator")
    def get_fo(config):
        return "fo"

    def files(component):
        return sorted((tmp_path / ".fips").glob(f"*/{component}/*.pkl"))

    config = InversionConfig(cache=str(tmp_path))
    monkeypatch.setattr(cache, "_release", lambda p: "2026.12.2")
    get_obs(config)
    get_fo(config)
    monkeypatch.setattr(cache, "_release", lambda p: "2026.12.3")  # a new lair release
    get_obs(config)
    get_fo(config)
    assert len(files("obs")) == 2
    assert len(files("forward_operator")) == 1


def test_filter_pcaps_rekeys_the_obs_but_not_the_jacobian():
    # the Jacobian has a row for every receptor of the obs' locations, whichever obs the
    # filter keeps, so toggling it must not rebuild the Jacobian
    from slv.inversion.cache import DEFAULT_COMPONENT_DEPS, _component_hash

    on, off = InversionConfig(filter_pcaps=True), InversionConfig(filter_pcaps=False)
    for component, rekeyed in [
        ("obs", True),
        ("constant", True),
        ("modeldata_mismatch", True),
        ("forward_operator", False),
    ]:
        deps = DEFAULT_COMPONENT_DEPS[component]
        assert (_component_hash(on, deps) != _component_hash(off, deps)) is rekeyed


def test_a_cached_operator_loads_as_it_was(tmp_path):
    @fips_cache("forward_operator")
    def get_fo(config):
        return jacobian()

    config = InversionConfig(cache=str(tmp_path))
    built, loaded = get_fo(config), get_fo(config)
    assert loaded is not built
    assert loaded.rows == built.rows and loaded.cols == built.cols
    np.testing.assert_array_equal(loaded.dense(), built.dense())


# ---------------------------------------------------------------------------
# Cache version tag: _pkg_rev
# ---------------------------------------------------------------------------


def _git(cwd, *args):
    subprocess.run(
        ["git", "-C", str(cwd), "-c", "user.name=t", "-c", "user.email=t@t", *args],
        check=True,
        capture_output=True,
    )


def _repo_with_package(root, pkg_parent, name, tag):
    """A git repo at *root* holding package *name* under *pkg_parent*, tagged *tag*."""
    pkg = pkg_parent / name
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "init")
    _git(root, "tag", tag)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
class TestPkgRev:
    def test_installed_copy_ignores_enclosing_repo(self, tmp_path, monkeypatch):
        # slv's own .venv sits inside the slv repo: git must not answer for fips there.
        site = tmp_path / ".venv" / "lib" / "python3.12" / "site-packages"
        _repo_with_package(tmp_path, site, "slvtest_installed_pkg", "v9.9.9")
        monkeypatch.syspath_prepend(str(site))
        try:
            assert _pkg_rev("slvtest_installed_pkg", "slvtest-installed-pkg") == (
                "unknown"
            )
        finally:
            sys.modules.pop("slvtest_installed_pkg", None)

    def test_installed_release_is_named_as_its_tag(self, tmp_path, monkeypatch):
        # A release names one cache folder, installed (metadata "9.9.9") or checked
        # out (git describe "v9.9.9").
        site = tmp_path / ".venv" / "lib" / "python3.12" / "site-packages"
        _repo_with_package(tmp_path, site, "slvtest_release_pkg", "v0.0.1")
        monkeypatch.syspath_prepend(str(site))
        monkeypatch.setattr("slv.inversion.cache._dist_version", lambda name: "9.9.9")
        try:
            assert _pkg_rev("slvtest_release_pkg", "slvtest-release-pkg") == "v9.9.9"
        finally:
            sys.modules.pop("slvtest_release_pkg", None)

    def test_source_checkout_uses_git_describe(self, tmp_path, monkeypatch):
        src = tmp_path / "src"
        _repo_with_package(tmp_path, src, "slvtest_checkout_pkg", "v1.2.3")
        monkeypatch.syspath_prepend(str(src))
        try:
            assert _pkg_rev("slvtest_checkout_pkg", "slvtest-checkout-pkg") == "v1.2.3"
        finally:
            sys.modules.pop("slvtest_checkout_pkg", None)


# ---------------------------------------------------------------------------
# The bias block
# ---------------------------------------------------------------------------


def obs_space(locations, times):
    index = pd.MultiIndex.from_arrays(
        [locations, pd.to_datetime(times)], names=["obs_location", "obs_time"]
    )
    return Space({"concentration": index})


def bias_frame(config, space):
    """The bias block's forward operator as a DataFrame (obs by bias label)."""
    prior, forward = get_bias(config, space)
    assert (prior.values == 0.0).all()
    frame = forward.to_frame()
    frame.index = frame.index.droplevel("block")
    frame.columns = frame.columns.droplevel("block")
    return frame


def config(**kwargs):
    defaults = dict(
        tstart="2020-01-01", tend="2020-04-01", flux_freq="MS", bias_std=0.5
    )
    return InversionConfig(**(defaults | kwargs))


class TestTimeBias:
    def test_one_bias_per_month_with_obs(self):
        space = obs_space(["a", "b", "c"], ["2020-01-15", "2020-02-10", "2020-02-20"])
        frame = bias_frame(config(), space)
        # March has no obs, so no bias
        assert list(frame.columns) == list(pd.to_datetime(["2020-01-01", "2020-02-01"]))
        assert frame.columns.name == "obs_time"
        assert (frame.sum(axis=1) == 1.0).all()
        assert frame.loc[("b", pd.Timestamp("2020-02-10")), pd.Timestamp("2020-02-01")]


class TestSiteGroupBias:
    @pytest.fixture
    def cfg(self):
        return config(
            sites=["wbb", "hw"],  # UATAQ and DAQ
            bias_grouping="site_group",
            location_site_map={"wbb_loc": "wbb", "hw_loc": "hw"},
        )

    def test_obs_map_to_their_organization(self, cfg):
        space = obs_space(
            ["wbb_loc", "hw_loc", "wbb_loc"], ["2020-01-15", "2020-02-10", "2020-03-05"]
        )
        frame = bias_frame(cfg, space)
        assert frame.columns.names == ["obs_time", "site_group"]
        assert (frame.sum(axis=1) == 1.0).all()
        jan, feb = pd.Timestamp("2020-01-01"), pd.Timestamp("2020-02-01")
        assert frame.loc[("wbb_loc", pd.Timestamp("2020-01-15")), (jan, "UATAQ")] == 1
        assert frame.loc[("hw_loc", pd.Timestamp("2020-02-10")), (feb, "DAQ")] == 1


def test_site_bias_maps_receptors_to_the_mobile_site():
    # "site" grouping keyed obs_location; a TRAX receptor matched no bias column
    cfg = config(
        bias_grouping="site",
        sites=["wbb", "trx01"],
        tstart="2024-06-01",
        tend="2024-07-01",
    )
    frame = bias_frame(cfg, TRAX_SPACE)
    june = pd.Timestamp("2024-06-01")
    assert frame[(june, "trx01")].tolist() == [0.0, 1.0]
    assert frame[(june, "wbb")].tolist() == [1.0, 0.0]


class TestDailySharedBias:
    """``bias_freq="D"`` with the default grouping: one offset a day for every site."""

    @staticmethod
    def cfg(**kwargs):
        settings = dict(
            sites=["wbb", "trx01"],
            tstart="2024-06-01",
            tend="2024-07-01",
            bias_freq="D",
        )
        return config(**(settings | kwargs))

    SPACE = obs_space(
        ["wbb", "multi_aaaaaaaaaa", "wbb", "multi_aaaaaaaaaa"],
        [
            "2024-06-02 20:00",
            "2024-06-02 20:13",
            "2024-06-03 21:00",
            "2024-06-05 19:00",
        ],
    )

    def test_one_column_per_day_with_obs_and_1_for_every_obs_that_day(self):
        frame = bias_frame(self.cfg(), self.SPACE)
        days = pd.to_datetime(["2024-06-02", "2024-06-03", "2024-06-05"])
        assert list(frame.columns) == list(days)
        assert frame.columns.name == "obs_time"
        # the tower and the TRAX receptor share the offset of 2024-06-02
        expected = [[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
        np.testing.assert_array_equal(frame.to_numpy(), expected)

    def test_bias_freq_none_is_the_flux_interval(self):
        default = bias_frame(self.cfg(bias_freq=None), self.SPACE)
        monthly = bias_frame(self.cfg(bias_freq="MS"), self.SPACE)
        pd.testing.assert_frame_equal(default, monthly)
        assert list(default.columns) == [pd.Timestamp("2024-06-01")]

    def test_a_std_per_day_goes_to_each_day_with_obs(self):
        days = pd.date_range("2024-06-01", "2024-06-30")
        std = pd.Series(np.arange(len(days)) * 0.001 + 0.01, index=days)
        cfg = self.cfg(bias_std=std)
        prior, _ = get_bias(cfg, self.SPACE)
        got = get_bias_std(cfg, prior)
        assert got.index.equals(prior.space.select("bias"))
        np.testing.assert_allclose(got, [0.011, 0.012, 0.014])

    def test_one_std_is_returned_as_given(self):
        cfg = self.cfg(bias_std=0.03)
        prior, _ = get_bias(cfg, self.SPACE)
        assert get_bias_std(cfg, prior) == 0.03

    def test_a_day_with_obs_and_no_std_raises(self):
        std = pd.Series(0.01, index=pd.to_datetime(["2024-06-02", "2024-06-03"]))
        cfg = self.cfg(bias_std=std)
        prior, _ = get_bias(cfg, self.SPACE)
        with pytest.raises(ValueError, match=r"no std for 1 bias interval.*2024-06-05"):
            get_bias_std(cfg, prior)

    def test_per_site_offsets_take_their_day_std(self):
        std = pd.Series(
            [0.01, 0.02, 0.03],
            index=pd.to_datetime(["2024-06-02", "2024-06-03", "2024-06-05"]),
        )
        cfg = self.cfg(bias_std=std, bias_grouping="site")
        prior, _ = get_bias(cfg, self.SPACE)
        got = get_bias_std(cfg, prior)
        assert got.xs(pd.Timestamp("2024-06-02"), level="obs_time").tolist() == [
            0.01,
            0.01,
        ]


# ---------------------------------------------------------------------------
# State cells: prior vs Jacobian columns
# ---------------------------------------------------------------------------


def flux_index(lats=LATS, lons=LONS):
    return pd.MultiIndex.from_product([TIMES, lats, lons], names=["time", "lat", "lon"])


def jacobian_columns(lats=LATS, lons=LONS):
    return pd.MultiIndex.from_product([lons, lats, TIMES], names=["lon", "lat", "time"])


class TestCheckStateCells:
    def test_same_cells_pass(self):
        check_state_cells(flux_index(), jacobian_columns())

    def test_only_the_flux_block_is_compared(self):
        state = Space(
            {"flux": flux_index(), "bias": pd.Index(TIMES, name="obs_time")}
        ).index
        check_state_cells(state, jacobian_columns())

    def test_prior_cell_missing_from_jacobian_raises(self):
        # e.g. a Jacobian cached before the state grid gained its top row
        with pytest.raises(ValueError, match="2 prior cells have no Jacobian column"):
            check_state_cells(flux_index(), jacobian_columns(lats=[40.5]))

    def test_jacobian_cell_missing_from_prior_raises(self):
        with pytest.raises(ValueError, match="2 Jacobian cells are not in the prior"):
            check_state_cells(flux_index(lats=[40.5]), jacobian_columns())

    def test_build_problem_runs_the_check(self, synthetic, monkeypatch):
        J = jacobian()
        flux = J.cols.select("flux")
        keep = flux.get_level_values("lat") == LATS[0]
        part = Operator(
            J.sparse()[:, np.flatnonzero(keep)],
            J.rows,
            Space({"flux": flux[keep]}),
        )
        monkeypatch.setattr(pipelines, "_project_jacobian", lambda c, p, locs: part)
        with pytest.raises(ValueError, match="State cells disagree"):
            build_problem(synthetic())


# ---------------------------------------------------------------------------
# build_problem on the made-up inversion
# ---------------------------------------------------------------------------


def test_build_problem_puts_every_input_on_the_obs_and_the_state(synthetic, capsys):
    problem = build_problem(synthetic())
    assert isinstance(problem, Problem)
    assert problem.prior.space.names == ("flux",)
    assert problem.obs.space.names == ("concentration",)
    assert len(problem.prior) == len(TIMES) * len(LATS) * len(LONS)
    # the obs without a background and the one whose receptor has no footprint are
    # dropped: a row of zeros would say it saw no emissions
    obs = problem.obs.space.select("concentration")
    assert NO_BACKGROUND not in obs and NO_FOOTPRINT not in obs
    assert len(obs) == len(OBS_INDEX) - 2
    out = capsys.readouterr().out
    assert "Dropping 1/6 obs with missing background" in out
    assert "Dropping 1/5 obs whose receptor has no footprint" in out
    # the background is the offset
    np.testing.assert_allclose(problem.offset.values, 1.95)


def test_the_prior_and_jacobian_cells_meet_after_rounding(synthetic):
    # the prior's latitudes carry float noise (a regrid); the Jacobian's do not
    problem = build_problem(synthetic())
    lats = problem.prior.space.select("flux").get_level_values("lat")
    assert sorted(set(lats)) == LATS
    J = jacobian()
    receptor = OBS_INDEX[0]
    H = problem.forward.to_frame()
    H.index = H.index.droplevel("block")
    H.columns = H.columns.droplevel("block")
    expected = J.to_frame().droplevel("block").loc[receptor]
    expected.index = expected.index.droplevel("block")
    expected = expected.reorder_levels(H.columns.names)
    np.testing.assert_allclose(H.loc[receptor, expected.index], expected.to_numpy())


def test_an_obs_with_an_empty_footprint_keeps_a_row_of_zeros(synthetic, monkeypatch):
    # an empty footprint (its particles left the domain) is a real zero: the obs stays
    J = jacobian()
    empty = OBS_INDEX[0]
    rows = J.rows.select("concentration")
    data = J.dense()
    data[rows.get_loc(empty)] = 0.0
    zeroed = Operator(data, J.rows, J.cols, name=J.name)
    monkeypatch.setattr(
        pipelines, "_project_jacobian", lambda config, project, locs: zeroed
    )
    problem = build_problem(synthetic())
    H = problem.forward.to_frame()
    H.index = H.index.droplevel("block")
    assert empty in H.index
    assert (H.loc[empty] == 0).all()
    assert (H.drop(empty).sum(axis=1) > 0).all()


def test_the_prior_error_is_kept_as_kronecker_factors(synthetic):
    from fips.linalg import KroneckerOperator

    problem = build_problem(synthetic())
    assert isinstance(problem.prior_cov.data, KroneckerOperator)
    prior = prior_series()
    std = 0.01 + 0.5 * prior.to_numpy()
    np.testing.assert_allclose(problem.prior_cov.variances.values, std**2, rtol=1e-6)


def test_the_bias_block_joins_the_state(synthetic):
    problem = build_problem(synthetic(bias_std=0.0))
    assert problem.prior.space.names == ("flux", "bias")
    assert len(problem.prior["bias"]) == 2  # the two months with obs
    np.testing.assert_allclose(problem.prior_cov["bias", "bias"].dense(), 0.0)
    assert (problem.forward["concentration", "bias"].dense().sum(axis=1) == 1).all()


def _dense_parts(problem):
    """Every array of a problem, for comparing two problems exactly."""
    return {
        "prior": problem.prior.values,
        "prior_cov": np.asarray(problem.prior_cov.dense()),
        "obs": problem.obs.values,
        "obs_cov": np.asarray(problem.obs_cov.dense()),
        "forward": np.asarray(problem.forward.dense()),
        "offset": problem.offset.values,
        "state": problem.prior.space.index,
        "obs_labels": problem.obs.space.index,
    }


@pytest.mark.parametrize("grouping", [None, "time", "site", "site_group"])
def test_an_existing_bias_config_builds_the_same_problem(synthetic, grouping):
    # bias_freq left out is the flux interval: the problem is the one built with the
    # flux bins and one std for every offset, as before bias_freq existed
    import fips
    from fips import Covariance, Independent

    cfg = synthetic(bias_std=0.5, bias_grouping=grouping)
    problem = build_problem(cfg)
    same = build_problem(
        synthetic(bias_std=0.5, bias_grouping=grouping, bias_freq="MS")
    )
    for name, value in _dense_parts(problem).items():
        other = _dense_parts(same)[name]
        if isinstance(value, pd.Index):
            assert value.equals(other), name
        else:
            np.testing.assert_array_equal(value, other, err_msg=name)
    bias = problem.prior.space.select("bias")
    assert list(bias.get_level_values("obs_time").unique()) == list(
        pd.to_datetime(["2020-01-01", "2020-02-01"])
    )
    np.testing.assert_array_equal(
        problem.prior_cov["bias", "bias"].variances.values, 0.25
    )
    # the forward block is fips's offset block on the flux intervals
    if grouping in (None, "time"):
        _, expected = fips.offset_block(
            problem.obs.space, by=[cfg.flux_time_bins.rename("obs_time")], block="bias"
        )
        np.testing.assert_array_equal(
            problem.forward["concentration", "bias"].dense(), expected.dense()
        )
        model = Covariance.block_diag(
            flux=problem.prior_cov["flux", "flux"], bias=Independent().with_std(0.5)
        )
        np.testing.assert_array_equal(
            problem.prior_cov.dense(), model.build(problem.prior.space).dense()
        )


def test_a_daily_shared_offset_with_a_std_per_day(synthetic):
    days = pd.to_datetime(["2020-01-05", "2020-01-06", "2020-01-07", "2020-02-05"])
    std = pd.Series([0.01, 0.02, 0.03, 0.04], index=days)
    problem = build_problem(synthetic(bias_std=std, bias_freq="D", aggregate_obs="1D"))
    # the days left with obs (one obs has no background, one no footprint)
    kept = pd.to_datetime(["2020-01-05", "2020-01-06", "2020-02-05"])
    assert list(problem.prior.space.select("bias")) == list(kept)
    np.testing.assert_allclose(
        problem.prior_cov["bias", "bias"].dense(), np.diag([0.01, 0.02, 0.04]) ** 2
    )
    np.testing.assert_array_equal(problem.prior_cov["flux", "bias"].dense(), 0.0)
    # each daily obs has 1 for its own day's offset
    obs_days = problem.obs.space.select("concentration").get_level_values("obs_time")
    H = problem.forward["concentration", "bias"].dense()
    np.testing.assert_array_equal(
        H, (obs_days.values[:, None] == kept.values).astype(float)
    )


def test_a_daily_offset_missing_a_std_raises_before_the_solve(synthetic):
    std = pd.Series(0.01, index=pd.to_datetime(["2020-01-05", "2020-02-05"]))
    with pytest.raises(ValueError, match="no std for 1 bias interval"):
        build_problem(synthetic(bias_std=std, bias_freq="D"))


def test_the_obs_are_averaged_to_days(synthetic):
    hourly = build_problem(synthetic())
    daily = build_problem(synthetic(aggregate_obs="1D"))
    days = daily.obs.space.select("concentration").get_level_values("obs_time")
    assert list(days) == list(
        pd.to_datetime(["2020-01-05", "2020-01-06", "2020-02-05"])
    )
    z = hourly.obs.values
    # 01-06 has one obs left (its 20:00 obs had no background)
    np.testing.assert_allclose(daily.obs.values, [z[:2].mean(), z[2], z[3:].mean()])
    np.testing.assert_allclose(daily.offset.values, 1.95)


def test_filter_state_space_keeps_only_the_time_range():
    cfg = config(tstart="2020-01-01", tend="2020-03-01", min_obs_per_interval=1)
    times = pd.to_datetime(
        ["2019-12-31 20:00", "2020-01-05 20:00", "2020-02-05 20:00", "2020-03-01 20:00"]
    )
    obs = pd.Series(
        [1.0, 2.0, 3.0, 4.0],
        index=obs_space(["wbb"] * 4, times).select("concentration"),
    )
    prior = pd.Series(
        1.0,
        index=pd.MultiIndex.from_product(
            [
                pd.to_datetime(["2019-12-01", "2020-01-01", "2020-02-01"]),
                [40.5],
                [-112.0],
            ],
            names=["time", "lat", "lon"],
        ),
    )
    obs, prior = pipelines.filter_state_space(cfg, obs, prior)
    assert obs.tolist() == [2.0, 3.0]
    assert len(prior) == 2


def test_filter_state_space_drops_obs_within_the_footprint_length_of_tstart(
    monkeypatch, capsys
):
    # a 24-h footprint released at 2020-01-01 20:00 reaches back to 2019-12-31 20:00,
    # hours the flux intervals do not hold, so the Jacobian leaves them out
    monkeypatch.setattr(pipelines, "footprint_hours", lambda config: 24)
    cfg = config(tstart="2020-01-01", tend="2020-03-01", min_obs_per_interval=1)
    times = pd.to_datetime(["2020-01-01 20:00", "2020-01-02 00:00", "2020-01-05 20:00"])
    obs = pd.Series(
        [1.0, 2.0, 3.0], index=obs_space(["wbb"] * 3, times).select("concentration")
    )
    obs, _ = pipelines.filter_state_space(cfg, obs, prior_series())
    assert obs.tolist() == [2.0, 3.0]
    assert "Dropping 1 obs before 2020-01-02" in capsys.readouterr().out


def test_footprint_hours_is_the_longest_backward_run(monkeypatch):
    import stilt

    hours = {"a": -24, "b": -72, "c": 6}

    def fake_project(path):
        variant = SimpleNamespace(
            footprint=object(), transport=SimpleNamespace(n_hours=hours[str(path)])
        )
        return SimpleNamespace(variants={"hrrr": variant})

    monkeypatch.undo()  # the autouse fixture's stub: this test wants the real function
    monkeypatch.setattr(stilt, "Project", fake_project)
    for names, expected in [(["a"], 24), (["a", "b"], 72), (["c"], 0)]:
        cfg = InversionConfig(
            tstart="2020-01-01", tend="2020-03-01", stilt_project=names
        )
        assert pipelines.footprint_hours(cfg) == expected


def test_filter_state_space_leaves_the_count_to_build_problem():
    cfg = config(tstart="2020-01-01", tend="2020-03-01", min_obs_per_interval=2)
    times = pd.to_datetime(["2020-01-05 20:00", "2020-01-06 20:00", "2020-02-05 20:00"])
    obs = pd.Series(
        [1.0, 2.0, 3.0], index=obs_space(["wbb"] * 3, times).select("concentration")
    )
    obs, prior = pipelines.filter_state_space(cfg, obs, prior_series())
    assert obs.tolist() == [1.0, 2.0, 3.0]
    assert len(prior) == len(prior_series())


def test_drop_sparse_intervals_drops_the_obs_of_sparse_intervals():
    cfg = config(tstart="2020-01-01", tend="2020-03-01", min_obs_per_interval=2)
    times = pd.to_datetime(["2020-01-05 20:00", "2020-01-06 20:00", "2020-02-05 20:00"])
    obs = pd.Series(
        [1.0, 2.0, 3.0], index=obs_space(["wbb"] * 3, times).select("concentration")
    )
    # February has one obs: dropped; its flux stays in the state, held by the prior
    assert pipelines._drop_sparse_intervals(cfg, obs).tolist() == [1.0, 2.0]


def test_build_problem_counts_the_obs_that_are_left(synthetic, capsys):
    # January has 4 obs, one without a background; February has 2, one without a
    # footprint. February has one obs left, so with a threshold of 2 it goes.
    problem = pipelines.build_problem(synthetic(min_obs_per_interval=2))
    times = problem.obs.space.select("concentration").get_level_values("obs_time")
    assert times.to_period("M").value_counts().to_dict() == {pd.Period("2020-01"): 3}
    assert "Dropping 1/4 obs in flux intervals with fewer than 2 obs" in (
        capsys.readouterr().out
    )
    # a threshold the obs left meet keeps them all
    problem = pipelines.build_problem(synthetic(min_obs_per_interval=1))
    assert len(problem.obs.space.select("concentration")) == 4


def test_filter_state_space_counts_an_obs_at_midnight_in_its_own_month():
    # the flux intervals are closed on the left; the filter's own bins were closed on
    # the right, so the 01-01 obs fell in no bin and the 02-01 one counted for January
    cfg = config(tstart="2020-01-01", tend="2020-03-01", min_obs_per_interval=2)
    times = pd.to_datetime(
        ["2020-01-01 00:00", "2020-01-05 20:00", "2020-02-01 00:00", "2020-02-05 20:00"]
    )
    obs = pd.Series(
        [1.0, 2.0, 3.0, 4.0],
        index=obs_space(["wbb"] * 4, times).select("concentration"),
    )
    obs, _ = pipelines.filter_state_space(cfg, obs, prior_series())
    assert obs.tolist() == [1.0, 2.0, 3.0, 4.0]


def test_get_obs_passes_the_config_to_the_loader(monkeypatch):
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        return pd.DataFrame({"CH4": [2.0, 2.5]}, index=OBS_INDEX[:2])

    monkeypatch.setattr(pipelines, "get_slv_observations", fake)
    cfg = InversionConfig(
        tstart="2020-01-01",
        tend="2020-03-01",
        sites=["wbb", "hdp"],
        subset_hours=[13, 14],
        utc_offset=-6,
        filter_pcaps=False,
        mobile_obs="receptor_obs.parquet",
    )
    obs = pipelines.get_obs(cfg)
    assert obs.tolist() == [2.0, 2.5] and obs.name == "obs"
    assert seen["sites"] == ["wbb", "hdp"]
    assert seen["subset_hours"] == [13, 14]
    assert seen["utc_offset"] == -6
    assert seen["filter_pcaps"] is False
    assert seen["mobile_obs"] == "receptor_obs.parquet"
    assert seen["time_range"] == (
        pd.Timestamp("2020-01-01"),
        pd.Timestamp("2020-03-01"),
    )


# ---------------------------------------------------------------------------
# Multiplicative MDM scales
# ---------------------------------------------------------------------------


def test_scale_on_prior_matches_by_label():
    J = jacobian()
    prior = prior_series()
    prior.index = flux_index()  # the Jacobian's own cells, in another level order
    obs = pd.Series(1.0, index=OBS_INDEX)
    cells = J.cols.select("flux")
    x = prior.reorder_levels(cells.names).reindex(cells).to_numpy()
    expected = np.abs(J.dense() @ x)
    positional = np.abs(J.dense() @ prior.to_numpy())
    assert not np.allclose(expected, positional)  # the orders really differ here

    got = mdm.multiplicative_scale(
        obs, "prior", prior=prior, jacobian=J, constant=pd.Series(dtype=float)
    )
    receptors = J.rows.select("concentration")
    on_obs = pd.Series(expected, index=receptors).reindex(OBS_INDEX).fillna(0.0)
    np.testing.assert_allclose(got, on_obs.to_numpy())


def test_scale_on_prior_matches_labels_that_differ_in_the_last_digit():
    # prior_series() carries 1e-9 of noise in its latitudes, as a regrid leaves
    J = jacobian()
    obs = pd.Series(2.0, index=OBS_INDEX.drop(NO_FOOTPRINT))
    got = mdm.multiplicative_scale(
        obs, "prior", prior=prior_series(), jacobian=J, constant=pd.Series(dtype=float)
    )
    exact = prior_series()
    exact.index = flux_index()
    want = mdm.multiplicative_scale(
        obs, "prior", prior=exact, jacobian=J, constant=pd.Series(dtype=float)
    )
    assert (want > 0).all()
    np.testing.assert_allclose(got, want)


def test_scale_on_prior_raises_when_no_prior_cell_matches():
    prior = prior_series()
    prior.index = prior.index.set_levels(prior.index.levels[1] + 1.0, level="lat")
    with pytest.raises(ValueError, match="No prior cell matches"):
        mdm.multiplicative_scale(
            pd.Series(1.0, index=OBS_INDEX),
            "prior",
            prior=prior,
            jacobian=jacobian(),
            constant=pd.Series(dtype=float),
        )


def test_scale_on_the_footprint_is_zero_without_one():
    J = jacobian()
    obs = pd.Series(1.0, index=OBS_INDEX)
    got = mdm.multiplicative_scale(
        obs, "footprint", prior=prior_series(), jacobian=J, constant=pd.Series()
    )
    rows = np.abs(J.dense()).sum(axis=1) * float(np.mean(prior_series().values))
    expected = pd.Series(rows, index=J.rows.select("concentration")).reindex(OBS_INDEX)
    np.testing.assert_allclose(got, expected.fillna(0.0).to_numpy())
    assert got[OBS_INDEX.get_loc(NO_FOOTPRINT)] == 0.0


def test_scale_on_obs_is_the_enhancement():
    obs = pd.Series(2.0, index=OBS_INDEX)
    constant = pd.Series(1.9, index=OBS_INDEX.drop(NO_BACKGROUND))
    got = mdm.multiplicative_scale(
        obs, "obs", prior=prior_series(), jacobian=jacobian(), constant=constant
    )
    expected = np.where(OBS_INDEX == NO_BACKGROUND, 0.0, 0.1)
    np.testing.assert_allclose(got, expected)


# ---------------------------------------------------------------------------
# get_flux_jacobian leaves the config alone
# ---------------------------------------------------------------------------


def test_auto_location_map_is_not_written_to_config(monkeypatch):
    import stilt

    from slv.inversion.sweep import config_id

    seen = {}
    cfg = InversionConfig(tstart="2020-01-01", tend="2020-03-01")

    def fake_project(path):
        bins = cfg.flux_time_bins
        when = bins[0].left + pd.Timedelta(hours=cfg.subset_hours_utc[0])
        return SimpleNamespace(
            simulations=pd.DataFrame(
                {
                    "receptor": ["r0"],
                    "variant": "hrrr",
                    "time": [when],
                    "location": "loc_a",
                }
            ),
            variants={"hrrr": SimpleNamespace(footprint=object())},
        )

    def fake_project_jacobian(project, sel, target, bins, **kwargs):
        seen.update(kwargs)
        return jacobian()

    monkeypatch.setattr(stilt, "Project", fake_project)
    monkeypatch.setattr(pipelines, "project_jacobian", fake_project_jacobian)
    monkeypatch.setattr(
        pipelines,
        "build_location_site_map",
        lambda ids, site_config: {"loc_a": "wbb"},
    )
    before = config_id(cfg)
    pipelines.get_flux_jacobian(cfg, pd.Series(1.0, index=OBS_INDEX))

    assert seen["location_mapper"] == {"loc_a": "wbb"}
    assert cfg.location_site_map == {}
    assert config_id(cfg) == before


# ---------------------------------------------------------------------------
# Mobile (TRAX) obs through the MDM and the background
# ---------------------------------------------------------------------------

TRAX_OBS_INDEX = pd.MultiIndex.from_arrays(
    [
        ["wbb", "multi_aaaaaaaaaa"],
        pd.to_datetime(["2024-06-02 20:00", "2024-06-02 20:13"]),
    ],
    names=["obs_location", "obs_time"],
)
TRAX_SPACE = Space({"concentration": TRAX_OBS_INDEX})


def trax_obs():
    """A tower obs and a TRAX receptor obs (keyed by its PYSTILT location_id)."""
    return pd.Series([2.0, 2.1], index=TRAX_OBS_INDEX, name="obs")


class TestMobileObsInPipeline:
    def test_obs_sites_resolves_receptors_to_the_mobile_site(self):
        cfg = InversionConfig(sites=["wbb", "trx01"])
        locations = TRAX_OBS_INDEX.get_level_values("obs_location")
        assert obs_sites(cfg, locations).tolist() == ["wbb", "trx01"]

    def test_obs_sites_without_a_mobile_site_raises(self):
        cfg = InversionConfig(sites=["wbb"])
        with pytest.raises(ValueError, match="0 mobile sites"):
            obs_sites(cfg, TRAX_OBS_INDEX.get_level_values("obs_location"))

    def test_default_mdm_builds_with_mobile_obs(self, monkeypatch):
        # the default `instr` term looked up each obs_location's organization: KeyError
        cfg = InversionConfig(sites=["wbb", "trx01"])
        zeros = lambda obs, *a, **k: np.zeros(len(obs))  # noqa: E731
        monkeypatch.setattr(mdm, "multiplicative_scale", zeros)
        monkeypatch.setattr(mdm, "per_obs_std", lambda config, obs, src: zeros(obs))
        obs = trax_obs()
        S = mdm.get_modeldata_mismatch(
            cfg,
            obs,
            prior=None,
            jacobian=None,
            constant=None,
            obs_sites=obs_sites(cfg, obs.index.get_level_values("obs_location")),
        )
        diag = S.variances.values
        assert len(diag) == 2
        assert (diag > 0).all()
        assert S.name == "modeldata_mismatch"

    def test_constant_keeps_mobile_obs(self, monkeypatch):
        # hourly background joined on exact obs_time left the 20:13 receptor NaN -> dropped
        from slv.inversion import background as bg

        hourly = pd.Series(
            [1.90, 1.95], index=pd.to_datetime(["2024-06-02 19:00", "2024-06-02 20:00"])
        )
        monkeypatch.setattr(bg, "get_rolling_background", lambda **kwargs: hourly)
        cfg = InversionConfig(sites=["wbb", "trx01"])
        constant = pipelines.get_constant(cfg, trax_obs())
        assert constant.index.get_level_values("obs_location").tolist() == [
            "wbb",
            "multi_aaaaaaaaaa",
        ]
        assert constant.tolist() == [1.95, 1.95]
        assert constant.name == "background"


def test_total_units_are_mass_per_interval():
    from slv.inversion.report import total_units

    config = InversionConfig(tstart="2016-01-01", tend="2024-01-01", flux_freq="QS")
    assert total_units(config) == "Gg per QS interval"


# ---------------------------------------------------------------------------
# Package releases in the component cache keys
# ---------------------------------------------------------------------------


def _checkout(root, name, pyproject):
    """An editable-style checkout: <root>/pyproject.toml and <root>/src/<name>/."""
    (root / "src" / name).mkdir(parents=True)
    (root / "src" / name / "__init__.py").write_text("")
    (root / "pyproject.toml").write_text(pyproject)
    return root / "src"


class TestPkgVersion:
    def test_static_pyproject_version(self, tmp_path, monkeypatch):
        from slv.inversion.cache import _pkg_version

        src = _checkout(
            tmp_path, "slvtest_static_pkg", '[project]\nname = "x"\nversion = "1.2.3"\n'
        )
        monkeypatch.syspath_prepend(str(src))
        try:
            assert _pkg_version("slvtest_static_pkg", "x") == "1.2.3"
        finally:
            sys.modules.pop("slvtest_static_pkg", None)

    @pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
    def test_scm_version_is_the_latest_tag(self, tmp_path, monkeypatch):
        # a setuptools-scm checkout: the release is the latest tag, not the commit
        from slv.inversion.cache import _pkg_version

        src = _checkout(
            tmp_path,
            "slvtest_scm_pkg",
            '[project]\nname = "x"\ndynamic = ["version"]\n',
        )
        _git(tmp_path, "init", "-q")
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-qm", "init")
        _git(tmp_path, "tag", "v2026.12.3")
        (tmp_path / "later.txt").write_text("after the release")
        _git(tmp_path, "add", "-A")
        _git(tmp_path, "commit", "-qm", "work after the release")
        monkeypatch.syspath_prepend(str(src))
        try:
            assert _pkg_version("slvtest_scm_pkg", "x") == "2026.12.3"
        finally:
            sys.modules.pop("slvtest_scm_pkg", None)
