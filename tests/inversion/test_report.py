"""Tests for the reports: Desroziers diagnostics, domain totals, the printed summary."""

import cartopy
import fips
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from cartopy.io.img_tiles import GoogleTiles
from fips import Covariance, Independent, Operator, Problem, Vector

from slv.inversion import report
from slv.inversion.config import InversionConfig

from .conftest import (
    SOLVED_YEARS,
    obs_index,
    solve_flux,
    solved_two_months,
    solved_two_months_config,
    solved_year,
)

OBS_INDEX = obs_index(
    ["wbb", "wbb", "hdp", "hdp"],
    pd.to_datetime(["2020-01-05", "2020-02-05", "2020-01-05", "2020-02-05"]),
)


def flux(values, times, lons=(-112.0, -111.9)):
    index = pd.MultiIndex.from_product(
        [pd.DatetimeIndex(times), [40.5], list(lons)], names=["time", "lat", "lon"]
    )
    return pd.Series(np.repeat(values, len(lons)), index=index, dtype=float)


H = np.random.default_rng(0).random((4, 6))


def solved(prior, obs_std=(1.0, 1.0, 2.0, 2.0), gamma=1.0):
    """A posterior of four obs that see every flux element."""
    return solve_flux(
        prior,
        OBS_INDEX,
        [2.0, 3.0, 1.5, 2.5],
        H[:, : len(prior)],
        obs_std=obs_std,
        offset=1.0,
        gamma=gamma,
    )


@pytest.fixture
def post():
    return solved(flux([0.1, 0.2], ["2020-01-01", "2020-02-01"]))


def test_desroziers_per_obs_is_the_product_of_the_residuals(post):
    out = report.desroziers_diagnostic(post, groupby=None)
    problem = post.problem
    before = problem.obs.values - problem.predict(problem.prior).values
    after = problem.obs.values - post.modeled_obs.values
    np.testing.assert_allclose(out["diagnosed"], after * before)
    np.testing.assert_allclose(out["specified"], [1.0, 1.0, 4.0, 4.0])
    np.testing.assert_allclose(out["ratio"], out["diagnosed"] / out["specified"])


def test_desroziers_by_site(post):
    per_obs = report.desroziers_diagnostic(post, groupby=None)
    out = report.desroziers_diagnostic(post)
    assert list(out.index) == ["hdp", "wbb"]
    wbb = per_obs.xs("wbb", level="obs_location")
    np.testing.assert_allclose(out.loc["wbb", "diagnosed"], wbb["diagnosed"].mean())
    assert out.loc["wbb", "specified"] == 1.0


def test_desroziers_by_month_only(post):
    out = report.desroziers_diagnostic(post, groupby=None, freq="MS")
    assert list(out.index) == list(pd.to_datetime(["2020-01-01", "2020-02-01"]))
    np.testing.assert_allclose(out["specified"], [2.5, 2.5])


def test_desroziers_by_site_and_month(post):
    out = report.desroziers_diagnostic(post, freq="MS")
    assert out.index.names == ["obs_location", "obs_time"]
    assert out.loc[("hdp", pd.Timestamp("2020-02-01")), "specified"] == 4.0


def test_desroziers_specified_is_the_error_the_solve_used():
    # with gamma, the obs error the solve used is the mismatch divided by gamma
    post = solved(flux([0.1, 0.2], ["2020-01-01", "2020-02-01"]), gamma=4.0)
    out = report.desroziers_diagnostic(post, groupby=None)
    np.testing.assert_allclose(out["specified"], [0.25, 0.25, 1.0, 1.0])


def test_total_flux_is_mass_per_interval():
    config = InversionConfig(tstart="2020-01-01", tend="2020-04-01", flux_freq="MS")
    times = pd.DatetimeIndex(["2020-01-01", "2020-02-01", "2020-03-01"])
    index = pd.MultiIndex.from_product(
        [times, [40.525, 40.575], [-111.975, -111.925]], names=["time", "lat", "lon"]
    )
    fluxes = pd.Series(1.0, index=index, name="flux")  # 1 umol/m2/s everywhere

    total = report.calculate_total_flux(config, fluxes, units="Gg/m2/s")

    # 0.1 x 0.1 deg on a sphere, 16.04 g/mol, each month's seconds
    r = 6371008.8
    area = (
        r**2 * np.radians(0.1) * (np.sin(np.radians(40.6)) - np.sin(np.radians(40.5)))
    )
    seconds = np.array([31, 29, 31]) * 86400
    expected = area * 1e-6 * 16.04 * seconds / 1e9
    assert list(total.index) == list(times)
    np.testing.assert_allclose(total.to_numpy(), expected, rtol=2e-3)


TIMES = ["2020-01-01", "2021-01-01", "2022-01-01"]


@pytest.fixture
def config(summing):
    """The config the report tests summarize, its totals summed over the cells."""
    return InversionConfig(tstart="2020-01-01", tend="2023-01-01", flux_freq="YS")


def test_summarize_prints_the_fit_totals_and_trend(config, capsys):
    post = solved(flux([1.0, 1.0, 1.0], TIMES))
    report.summarize(config, post)
    out = capsys.readouterr().out
    assert "FLUX INVERSION SUMMARY REPORT" in out
    assert "State Vector Size (n):       6" in out
    assert "Observation Vector Size (m): 4" in out
    assert f"Degrees of Freedom (DOFS):   {post.dofs:.2f}" in out
    assert f"Reduced Chi-Square:          {post.reduced_chi2:.3f}" in out
    assert "DOMAIN TOTAL EMISSIONS [Gg per flux interval (YS)]" in out
    assert "Mean Prior:     2.00" in out  # two cells of 1
    estimate = post.estimate.to_series()
    mean_total = estimate.groupby(level="time").sum().mean()
    assert f"Mean Posterior: {mean_total:.2f}" in out
    assert "Trend:" in out
    # one RMSE line per state, in the concentration block: no second "Bayesian RMSE"
    assert "Bayesian RMSE" not in out
    assert (
        f"RMSE (Posterior):     {report.fit_metrics(post).loc['posterior', 'conc_rmse']:.4f}"
        in out
    )


def test_summarize_totals_cover_the_cells_left_out(config, capsys):
    full = solved(flux([5.0, 5.0, 5.0], TIMES)).problem
    # the coverage filter left out lon -112.0, held at its prior of 5
    keep = full.prior.space.select("flux")
    keep = fips.Space({"flux": keep[keep.get_level_values("lon") == -111.9]})
    post = fips.solve(full.restrict(keep))

    report.summarize(config, post, full)

    out = capsys.readouterr().out
    kept = post.estimate.to_series().groupby(level="time").sum()
    assert "Mean Prior:     10.00" in out  # 5 + 5 per year
    assert f"Mean Posterior: {(kept + 5.0).mean():.2f}" in out


# ---------------------------------------------------------------------------
# fit_metrics and the printed fit (#57)
# ---------------------------------------------------------------------------

FIT_OBS_INDEX = obs_index(["wbb"] * 4, pd.date_range("2020-01-05", periods=4))
FIT_CELLS = pd.MultiIndex.from_product(
    [pd.to_datetime(["2020-01-01"]), [40.5], [-112.0, -111.9]],
    names=["time", "lat", "lon"],
)
FIT_H = np.array([[1.0, 0.5], [0.2, 1.0], [0.7, 0.7], [0.3, 0.9]])
FIT_X0 = np.array([2.0, 1.0])
FIT_BACKGROUND = np.array([1.0, 3.0, 2.0, 4.0])  # varies from obs to obs


def fit_problem_solved(truth_scale):
    """
    A solved problem with a varying background and a known high or low prior.

    The observations are ``H (truth_scale x0) + background``, so with
    ``truth_scale < 1`` the prior's model is above them everywhere.
    """
    x0 = Vector.from_series(pd.Series(FIT_X0, index=FIT_CELLS), block="flux")
    z = FIT_H @ (truth_scale * FIT_X0) + FIT_BACKGROUND
    z = z + np.array([0.05, -0.1, 0.1, -0.05])  # noise, so no fit is exact
    obs = Vector.from_series(pd.Series(z, index=FIT_OBS_INDEX), block="concentration")
    background = Vector.from_series(
        pd.Series(FIT_BACKGROUND, index=FIT_OBS_INDEX), block="concentration"
    )
    problem = Problem(
        prior=x0,
        prior_cov=Independent().with_std(0.2),
        obs=obs,
        obs_cov=Independent().with_std(0.1),
        forward=Operator(FIT_H, obs.space, x0.space),
        offset=background,
    )
    return fips.solve(problem), z


class TestFitMetrics:
    def test_bias_is_model_minus_obs(self):
        # the prior is twice the truth: its model is above the observations
        post, z = fit_problem_solved(truth_scale=0.5)
        prior_model = FIT_H @ FIT_X0 + FIT_BACKGROUND
        fit = report.fit_metrics(post)
        assert (prior_model > z).all()
        assert fit.loc["prior", "conc_mean_bias"] == pytest.approx(
            np.mean(prior_model - z)
        )
        assert fit.loc["prior", "conc_mean_bias"] > 0
        post_model = post.modeled_obs.values
        assert fit.loc["posterior", "conc_mean_bias"] == pytest.approx(
            np.mean(post_model - z)
        )

    def test_bias_is_negative_when_the_model_is_low(self):
        post, _ = fit_problem_solved(truth_scale=2.0)
        assert report.fit_metrics(post).loc["prior", "conc_mean_bias"] < 0

    def test_rmse_is_the_root_mean_square_of_the_residual(self):
        post, z = fit_problem_solved(truth_scale=0.5)
        prior_model = FIT_H @ FIT_X0 + FIT_BACKGROUND
        fit = report.fit_metrics(post)
        assert fit.loc["prior", "conc_rmse"] == pytest.approx(
            np.sqrt(np.mean((prior_model - z) ** 2))
        )
        assert fit.loc["posterior", "conc_rmse"] == pytest.approx(post.rmse)

    def test_the_two_r2_are_the_hand_formulas(self):
        post, z = fit_problem_solved(truth_scale=0.5)
        enhancement = z - FIT_BACKGROUND
        models = {
            "prior": FIT_H @ FIT_X0,
            "posterior": post.modeled_obs.values - FIT_BACKGROUND,
        }
        fit = report.fit_metrics(post)
        for state, modeled in models.items():
            ss_res = np.sum((enhancement - modeled) ** 2)
            ss_tot = np.sum((enhancement - enhancement.mean()) ** 2)
            assert fit.loc[state, "enh_r2"] == pytest.approx(1 - ss_res / ss_tot)
            corr = np.corrcoef(enhancement, modeled)[0, 1]
            assert fit.loc[state, "enh_corr2"] == pytest.approx(corr**2)
        # the squared correlation is fips's R2, and ignores that the prior is
        # twice too large; the variance R2 does not
        assert fit.loc["posterior", "enh_corr2"] == pytest.approx(post.r2)
        assert fit.loc["prior", "enh_corr2"] > 0.95
        assert fit.loc["prior", "enh_r2"] < 0.5 * fit.loc["prior", "enh_corr2"]

    def test_r2_is_of_the_enhancement_not_the_concentration(self):
        # a background that follows the observations would give a high R2 of the
        # concentration whatever the state does
        post, z = fit_problem_solved(truth_scale=0.5)
        prior_model = FIT_H @ FIT_X0 + FIT_BACKGROUND
        conc_r2 = 1 - np.sum((z - prior_model) ** 2) / np.sum((z - z.mean()) ** 2)
        assert report.fit_metrics(post).loc["prior", "enh_r2"] < conc_r2 - 0.1

    def test_a_constant_enhancement_has_no_r2(self):
        x0 = Vector.from_series(pd.Series(FIT_X0, index=FIT_CELLS), block="flux")
        obs = Vector.from_series(
            pd.Series(2.0, index=FIT_OBS_INDEX), block="concentration"
        )
        problem = Problem(
            prior=x0,
            prior_cov=Independent().with_std(0.2),
            obs=obs,
            obs_cov=Independent().with_std(0.1),
            forward=Operator(FIT_H, obs.space, x0.space),
        )
        fit = report.fit_metrics(fips.solve(problem))
        assert fit["enh_r2"].isna().all()
        assert fit["enh_corr2"].isna().all()
        assert fit["conc_rmse"].notna().all()


def test_summarize_prints_the_bias_as_model_minus_obs_and_both_r2(config, capsys):
    post, _ = fit_problem_solved(truth_scale=0.5)
    fit = report.fit_metrics(post)

    report.summarize(config, post)

    out = capsys.readouterr().out
    assert (
        f"Mean Bias, model - obs (Prior):     {fit.loc['prior', 'conc_mean_bias']:.4f}"
        in out
    )
    assert (
        f"Mean Bias, model - obs (Posterior): {fit.loc['posterior', 'conc_mean_bias']:.4f}"
        in out
    )
    assert fit.loc["prior", "conc_mean_bias"] > 0
    assert f"(Prior):     {fit.loc['prior', 'enh_r2']:.3f}" in out
    assert f"(Posterior): {fit.loc['posterior', 'enh_r2']:.3f}" in out
    assert "Enhancement corr^2 (Posterior):" in out
    assert "R^2 (Prior):" not in out and "Bayesian R^2" not in out


# ---------------------------------------------------------------------------
# run_metrics: the numbers of the sweep table
# ---------------------------------------------------------------------------


def test_fit_metrics_are_the_posterior_s(summing):
    post = solved_two_months()
    row = report.run_metrics(InversionConfig(), post)
    assert row["reduced_chi2"] == pytest.approx(post.reduced_chi2)
    assert row["chi2_distance"] == pytest.approx(abs(post.reduced_chi2 - 1))
    assert row["posterior_enh_corr2"] == pytest.approx(post.r2)
    assert row["posterior_conc_rmse"] == pytest.approx(post.rmse)
    assert "RMSE" not in row
    assert row["DOFS"] == pytest.approx(post.dofs)
    assert row["n_obs"] == 4 and row["n_state"] == 4


def test_n_state_counts_the_bias_states(summing):
    # the whole state, as DOFS counts it: two flux cells and one bias offset
    cells = pd.MultiIndex.from_product(
        [pd.to_datetime(["2023-01-01"]), [40.5], [-112.0, -111.9]],
        names=["time", "lat", "lon"],
    )
    obs_rows = obs_index(["wbb"] * 3, pd.date_range("2023-01-05", periods=3, freq="5D"))
    bias = pd.Index(["wbb"], name="obs_location")
    H = np.random.default_rng(0).random((3, 2))
    problem = Problem(
        prior=Vector.from_blocks(
            {"flux": pd.Series(1.0, cells), "bias": pd.Series(0.0, bias)}
        ),
        prior_cov=Covariance.block_diag(
            flux=Independent().with_std(0.5), bias=Independent().with_std(0.1)
        ),
        obs=Vector.from_series(
            pd.Series([2.1, 2.3, 2.2], obs_rows), block="concentration"
        ),
        obs_cov=Independent().with_std(0.05),
        forward=Operator.from_blocks(
            {
                ("concentration", "flux"): pd.DataFrame(H, obs_rows, cells),
                ("concentration", "bias"): pd.DataFrame(1.0, obs_rows, bias),
            }
        ),
        offset=1.9,
    )
    row = report.run_metrics(solved_two_months_config(), fips.solve(problem))
    assert row["n_state"] == 3


def test_flux_totals(summing):
    post = solved_two_months()
    row = report.run_metrics(solved_two_months_config(), post)
    # the interval totals (1 + 2, 1.5 + 2.5) summed, over the 59 days in years
    assert row["prior_total_Gg_per_yr"] == pytest.approx(7 / SOLVED_YEARS)
    totals = post.estimate.to_series().groupby(level="time").sum()
    assert row["posterior_total_Gg_per_yr"] == pytest.approx(
        totals.sum() / SOLVED_YEARS
    )
    for old in ("prior_flux_mean", "posterior_flux_mean", "posterior_flux_std"):
        assert old not in row


def test_flux_totals_do_not_depend_on_flux_freq():
    rows = [
        report.run_metrics(
            InversionConfig(tstart="2020-01-01", tend="2021-01-01", flux_freq=freq),
            solved_year(freq),
        )
        for freq in ("MS", "QS", "YS")
    ]
    # 1 umol/m2/s over a 0.1 x 0.1 deg box on a sphere, 16.04 g/mol, in Gg per year
    r = 6371008.8
    area = (
        r**2 * np.radians(0.1) * (np.sin(np.radians(40.6)) - np.sin(np.radians(40.5)))
    )
    expected = area * 1e-6 * 16.04 * 365.25 * 86400 / 1e9
    for row in rows:
        assert row["prior_total_Gg_per_yr"] == pytest.approx(expected, rel=2e-3)
    assert {round(row["prior_total_Gg_per_yr"], 9) for row in rows} == {
        round(rows[0]["prior_total_Gg_per_yr"], 9)
    }


def test_r2_columns_are_the_helper_s(summing):
    post = solved_two_months()
    row = report.run_metrics(InversionConfig(), post)
    fit = report.fit_metrics(post)
    for state in ("prior", "posterior"):
        for name in ("conc_rmse", "conc_mean_bias", "enh_r2", "enh_corr2"):
            assert row[f"{state}_{name}"] == pytest.approx(fit.loc[state, name])
    assert "R2" not in row


def test_the_sweep_and_the_printed_report_give_the_same_bias(config, capsys):
    from slv.inversion import sweep

    post, _ = fit_problem_solved(truth_scale=0.5)  # the model is above the obs

    row = sweep.collect_metrics(post, config)
    report.summarize(config, post)

    printed = capsys.readouterr().out
    for state, label in (("prior", "Prior):    "), ("posterior", "Posterior):")):
        bias = row[f"{state}_conc_mean_bias"]
        assert bias > 0
        assert f"(%s {bias:.4f}" % label in printed


def test_run_metrics_names_every_metric_in_the_sweep_table_s_order(config):
    post, _ = fit_problem_solved(truth_scale=0.5)
    metrics = report.run_metrics(config, post)
    assert list(metrics) == [*report.METRIC_NAMES, "warning"]
    assert metrics["n_obs"] == len(post.problem.obs)


# --------------------------------------------------------------------------- mobile obs


@pytest.fixture
def trax(monkeypatch):
    """A tower and 40 TRAX receptors, three obs each, solved; its config; Agg figures."""
    plt.close("all")
    times = pd.date_range("2020-01-05 20:00", periods=3, freq="D")
    locations = ["wbb"] + [f"-111.9_40.7_{i}" for i in range(40)]
    index = pd.MultiIndex.from_product(
        [locations, times], names=["obs_location", "obs_time"]
    )
    cells = pd.MultiIndex.from_product(
        [pd.to_datetime(["2020-01-01"]), [40.5], [-112.0, -111.9]],
        names=["time", "lat", "lon"],
    )
    x0 = Vector.from_series(pd.Series([0.1, 0.2], index=cells), block="flux")
    obs = Vector.from_series(
        pd.Series(2.0 + np.arange(len(index)) % 7 * 0.1, index=index),
        block="concentration",
    )
    background = Vector.from_series(pd.Series(1.9, index=index), block="concentration")
    H = np.random.default_rng(0).random((len(index), 2))
    problem = Problem(
        prior=x0,
        prior_cov=Independent().with_std(0.5),
        obs=obs,
        obs_cov=Independent().with_std(1.0),
        forward=Operator(H, obs.space, x0.space),
        offset=background,
    )
    for name in (
        "plot_fluxes",
        "plot_total_fluxes_over_time",
        "plot_fluxes_by_timestep",
    ):
        monkeypatch.setattr(report.viz, name, lambda *a, **k: None)
    monkeypatch.setattr(report, "domain_totals", lambda *a, **k: (None, None))
    monkeypatch.setattr(report.plt, "show", lambda: None)
    config = InversionConfig(sites=["wbb", "trx01"], flux_freq="MS")
    yield config, fips.solve(problem), problem
    plt.close("all")


def test_plot_results_draws_one_figure_per_site(trax):
    config, post, problem = trax
    report.plot_results(config, post, problem)
    # plot_obs: one per site; the residual and the background-and-bias plots: one each
    assert len(plt.get_fignums()) == 2 + 2
    residuals = next(
        f.axes[0]
        for f in map(plt.figure, plt.get_fignums())
        if f.axes[0].get_title().startswith("Concentration Residuals")
    )
    assert len(residuals.get_legend().get_texts()) == 2
    assert sorted(t.get_text() for t in residuals.get_legend().get_texts()) == [
        "trx01",
        "wbb",
    ]


def test_plot_results_does_not_change_the_posteriors_obs(trax):
    config, post, problem = trax
    before = post.problem.obs.index.copy()
    report.plot_results(config, post, problem)
    assert post.problem.obs.index.equals(before)
    assert "wbb" in before.get_level_values("obs_location")
    assert before.get_level_values("obs_location").nunique() == 41


def test_plot_diagnostics_has_one_desroziers_row_per_site(trax):
    config, post, problem = trax
    report.plot_diagnostics(config, post, problem)
    by_site_ax, box_ax, _ = plt.figure(plt.get_fignums()[-1]).axes
    assert len(by_site_ax.get_xticks()) == 2  # two sites, not 41 receptors
    assert len(by_site_ax.patches) == 4  # a specified and a diagnosed bar each
    assert len(box_ax.get_xticks()) == 2


def test_desroziers_groupby_takes_a_series_of_sites(trax):
    _, post, _ = trax
    index = post.problem.obs.index
    sites = pd.Series(
        np.where(index.get_level_values("obs_location") == "wbb", "wbb", "trx01"),
        index=index,
        name="obs_location",
    )
    out = report.desroziers_diagnostic(post, groupby=sites)
    assert list(out.index) == ["trx01", "wbb"]


def test_default_tiles_are_cached_satellite_tiles(tmp_path, monkeypatch):
    monkeypatch.setitem(cartopy.config, "cache_dir", tmp_path / "cartopy_cache")
    tiler = report._default_tiler()
    assert isinstance(tiler, GoogleTiles)
    assert tiler.style == "satellite"
    assert tiler.cache_path == tmp_path / "cartopy_cache"
