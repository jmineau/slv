"""Tests for slv.inversion.viz on synthetic inputs (Agg backend, no map tiles)."""

import matplotlib

matplotlib.use("Agg")

from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from cartopy.mpl.geoaxes import GeoAxes
from fips import Covariance, Space, Vector
from lair.geo import PC

from slv.basemap import POINT_SOURCE_COLORS
from slv.inversion import viz

SITE_CONFIG = pd.DataFrame(
    {
        "type": ["stationary", "stationary", "mobile"],
        "latitude": [40.76, 40.60, 40.70],
        "longitude": [-111.85, -111.90, -111.95],
    },
    index=pd.Index(["wbb", "hdp", "trx01"], name="stid"),
)
TIMES = pd.date_range("2020-01-01", periods=3, freq="MS")
EXTENT = (-112.1, -111.7, 40.4, 40.9)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def tiler(monkeypatch):
    """A stand-in tile source: its CRS only; add_image is recorded, never fetched."""
    calls = []
    monkeypatch.setattr(GeoAxes, "add_image", lambda self, *a, **k: calls.append(a))
    return SimpleNamespace(crs=PC, calls=calls)


def flux_field(values=None):
    lat = [40.525, 40.575]
    lon = [-111.975, -111.925]
    data = np.ones((len(TIMES), 2, 2)) if values is None else values
    return xr.DataArray(
        data,
        coords={"time": TIMES, "lat": lat, "lon": lon},
        dims=("time", "lat", "lon"),
    )


def obs_series(values_by_site, times):
    index = pd.MultiIndex.from_product(
        [list(values_by_site), pd.DatetimeIndex(times)],
        names=["obs_location", "obs_time"],
    )
    return pd.Series(np.concatenate(list(values_by_site.values())), index=index)


# --------------------------------------------------------------------------- maps


def test_plot_grid_draws_cells_sites_and_point_sources(tiler):
    grid = flux_field().isel(time=0, drop=True) * 0
    fig, ax = viz.plot_grid(
        grid, EXTENT, tiler, 10, sites=["wbb", "trx01"], site_config=SITE_CONFIG
    )
    assert tiler.calls == [(tiler, 10)]
    legend_text = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend_text[0] == "Site"
    assert {"Landfill", "Refinery"} <= set(legend_text)


def test_plot_inventory_maps_the_time_mean(tiler):
    values = np.stack([np.full((2, 2), v) for v in (1.0, 2.0, 6.0)])
    fig, ax = viz.plot_inventory(flux_field(values), EXTENT, tiler, 10)
    mesh = ax.collections[0]
    np.testing.assert_allclose(mesh.get_array().compressed(), 3.0)
    assert fig.axes[-1].get_ylabel() == "CH$_4$ Flux [umol/m$^2$/s]"


def test_shade_removed_cells_hatches_only_removed():
    fig, ax = plt.subplots(subplot_kw={"projection": PC})
    all_cells = {(40.525, -111.975), (40.525, -111.925), (40.575, -111.975)}
    viz.shade_removed_cells(ax, {(40.525, -111.975)}, all_cells, 0.05, 0.05)
    corners = sorted(p.get_xy() for p in ax.patches)
    # lower-left corners of the two removed cells
    np.testing.assert_allclose(corners, [(-112.0, 40.55), (-111.95, 40.5)])
    assert all(p.get_hatch() == "///" for p in ax.patches)


def test_coverage_maps_shade_the_removed_cells(tiler):
    all_cells = {(40.525, -111.975), (40.525, -111.925)}
    fig, ax = viz.plot_flux_with_coverage(
        flux_field(),
        {(40.525, -111.975)},
        all_cells,
        0.05,
        0.05,
        EXTENT,
        tiler,
        10,
        title="Prior",
    )
    assert ax.get_title() == "Prior"
    assert len(ax.patches) == 1


def flux_vector(field):
    return Vector.from_series(field.to_series(), block="flux")


def flux_post(prior=None, estimate=None):
    """Enough of a Posterior for the flux maps: the prior and the estimate."""
    prior = flux_field() if prior is None else prior
    estimate = flux_field() * 2 if estimate is None else estimate
    return SimpleNamespace(
        problem=SimpleNamespace(prior=flux_vector(prior)),
        estimate=flux_vector(estimate),
    )


def test_plot_fluxes_by_timestep_one_panel_per_time(tiler):
    facet = viz.plot_fluxes_by_timestep(flux_post(), EXTENT, tiler, 10, add_sites=False)
    assert facet.axs.size >= len(TIMES)
    assert len([ax for ax in facet.axs.flat if ax.get_title()]) == len(TIMES)
    assert len(tiler.calls) == len(facet.axs.flat)


def test_plot_flux_maps_prior_posterior_and_difference(tiler):
    fig, axes = viz.plot_flux_maps(flux_post(), tiler=tiler, tiler_zoom=10)
    assert [ax.get_title() for ax in axes] == [
        "Prior",
        "Posterior",
        "Posterior - Prior",
    ]
    assert len(tiler.calls) == 3
    fig, axes = viz.plot_flux_maps(flux_post(), time="std")
    assert len(axes) == 2


def test_plot_fluxes_adds_sites_and_point_sources_to_each_panel(tiler, monkeypatch):
    fig, axes = plt.subplots(1, 2, subplot_kw={"projection": PC})
    monkeypatch.setattr(viz, "plot_flux_maps", lambda post, **k: (fig, list(axes)))
    viz.plot_fluxes(flux_post(), tiler, 10, sites=["wbb"], site_config=SITE_CONFIG)
    for ax in axes:
        assert len(ax.collections) == 1 + len(
            POINT_SOURCE_COLORS
        )  # the site, each kind


# --------------------------------------------------------------------------- series


def test_plot_concentrations_one_line_per_location():
    obs = obs_series({"wbb": [2.0, 2.1], "hdp": [2.2, 2.3]}, TIMES[:2])
    fig, ax = viz.plot_concentrations(obs)
    assert sorted(line.get_label() for line in ax.get_lines()) == ["hdp", "wbb"]
    assert ax.get_ylabel() == "CH$_4$ [ppm]"


def test_plot_total_fluxes_over_time_labels_units():
    prior = pd.Series([1.0, 2.0, 3.0], index=TIMES, name="prior")
    post = pd.Series([1.5, 2.5, 3.5], index=TIMES, name="posterior")
    fig, ax = viz.plot_total_fluxes_over_time(prior, post, units="Gg per MS interval")
    assert [line.get_label() for line in ax.get_lines()] == ["prior", "posterior"]
    assert ax.get_ylabel() == "Total CH$_4$ emissions [Gg per MS interval]"
    fig, ax = viz.plot_total_fluxes_over_time(prior)
    assert ax.get_ylabel() == "Total CH$_4$ emissions"


def test_plot_removed_contribution_two_panels():
    background = obs_series({"wbb": [2.0, 2.1, 2.2]}, TIMES)
    removed = background * 0.01
    fig, axes = viz.plot_removed_contribution(removed, background)
    np.testing.assert_allclose(axes[0].get_lines()[0].get_ydata(), [2.0, 2.1, 2.2])
    np.testing.assert_allclose(
        axes[1].get_lines()[0].get_ydata(), [0.020, 0.021, 0.022]
    )


def _covariance(n, correlated, std=0.1):
    """A covariance of n obs, each with this std: fully correlated or independent."""
    space = Space({"concentration": pd.RangeIndex(n, name="i")})
    if correlated:
        return Covariance(np.full((n, n), std**2), space)
    return Covariance.diagonal(std**2, space)


@pytest.mark.parametrize("n", [100, 400])
def test_plot_mdm_components_bars_are_the_rms_std(n):
    comps = {"white": _covariance(n, False), "red": _covariance(n, True)}
    fig, ax = viz.plot_mdm_components(comps)
    # the same 0.1 ppm std, however many obs and however correlated
    np.testing.assert_allclose([bar.get_height() for bar in ax.patches], [0.1, 0.1])
    assert [t.get_text() for t in ax.get_xticklabels()] == ["white", "red"]


def test_plot_mdm_components_bars_are_the_rms_of_unequal_stds():
    space = Space({"concentration": pd.RangeIndex(2, name="i")})
    fig, ax = viz.plot_mdm_components({"x": Covariance.diagonal([9.0, 16.0], space)})
    np.testing.assert_allclose(ax.patches[0].get_height(), np.sqrt(12.5))


def test_plot_desroziers_three_panels():
    by_site = pd.DataFrame(
        {"diagnosed": [2.0, 1.0], "specified": [1.0, 2.0], "ratio": [2.0, 0.5]},
        index=pd.Index(["wbb", "hdp"], name="obs_location"),
    )
    per_obs = pd.DataFrame(
        {"ratio": [1.0, 3.0, 0.5, 0.5]},
        index=obs_series({"wbb": [0, 0], "hdp": [0, 0]}, TIMES[:2]).index,
    )
    fig, (ax1, ax2, ax3) = viz.plot_desroziers(by_site, per_obs, per_obs)
    heights = [bar.get_height() for bar in ax1.patches]
    assert heights == [1.0, 2.0, 2.0, 1.0]  # specified (wbb, hdp), then diagnosed
    assert len(ax2.patches) == 2  # one box per site
    sites = [ln.get_label() for ln in ax3.get_lines() if ln.get_label()[0] != "_"]
    assert sites == ["hdp", "wbb"]


def test_plot_desroziers_shows_site_names_on_first_two_panels():
    by_site = pd.DataFrame(
        {"diagnosed": [2.0, 1.0], "specified": [1.0, 2.0], "ratio": [2.0, 0.5]},
        index=pd.Index(["wbb", "hdp"], name="obs_location"),
    )
    per_obs = pd.DataFrame(
        {"ratio": [1.0, 3.0, 0.5, 0.5]},
        index=obs_series({"wbb": [0, 0], "hdp": [0, 0]}, TIMES[:2]).index,
    )
    fig, (ax1, ax2, _) = viz.plot_desroziers(by_site, per_obs, per_obs)
    fig.canvas.draw()  # autofmt_xdate hides labels only once the figure is drawn
    for ax in (ax1, ax2):
        shown = [t for t in ax.get_xticklabels() if t.get_text()]
        assert [t.get_text() for t in shown] == ["wbb", "hdp"]
        assert all(t.get_visible() for t in shown)


def test_plot_residuals_breaks_the_smoothed_line_at_gaps():
    times = pd.DatetimeIndex(
        ["2020-01-01", "2020-01-02", "2020-01-03", "2020-02-01", "2020-02-02"]
    )
    obs = obs_series({"wbb": np.full(5, 2.0)}, times)
    post = obs + np.array([0.1, 0.2, 0.3, -0.1, -0.2])
    solved = SimpleNamespace(
        problem=SimpleNamespace(obs=Vector.from_series(obs, block="concentration")),
        modeled_obs=Vector.from_series(post, block="concentration"),
    )
    fig, ax = viz.plot_residuals(solved, rolling_window=1, show_raw=False)
    (line,) = [ln for ln in ax.get_lines() if ln.get_label() == "wbb"]
    y = np.asarray(line.get_ydata(), dtype=float)
    np.testing.assert_allclose(y[:3], [0.1, 0.2, 0.3])
    assert np.isnan(y[3])  # first point after a 29-day gap is blanked
    np.testing.assert_allclose(y[4], -0.2)


def _post(bias=False, same_background=True):
    """Enough of a Posterior for plot_background_and_bias."""
    obs_index = obs_series({"wbb": [0, 0], "hdp": [0, 0]}, TIMES[:2]).index
    bg = pd.Series([2.0, 2.1, 2.0, 2.1 if same_background else 2.3], index=obs_index)
    flux = pd.Series(0.0, index=pd.Index(TIMES, name="time"))
    prior, estimate = {"flux": flux}, {"flux": flux}
    if bias:
        bias_index = pd.Index(TIMES[:2], name="obs_time")
        prior["bias"] = pd.Series([0.0, 0.0], index=bias_index)
        estimate["bias"] = pd.Series([0.1, -0.1], index=bias_index)
    problem = SimpleNamespace(
        prior=Vector.from_blocks(prior),
        offset=Vector.from_series(bg, block="concentration"),
    )
    return SimpleNamespace(problem=problem, estimate=Vector.from_blocks(estimate))


def test_background_shared_by_all_sites_is_one_line():
    fig, axes = viz.plot_background_and_bias(_post())
    assert len(axes) == 1
    assert [ln.get_label() for ln in axes[0].get_lines()] == [
        "Regional Background (all sites)"
    ]


def test_site_backgrounds_are_one_line_each():
    fig, axes = viz.plot_background_and_bias(_post(same_background=False))
    assert sorted(ln.get_label() for ln in axes[0].get_lines()) == ["hdp", "wbb"]


def test_bias_panel_shows_prior_and_posterior():
    fig, axes = viz.plot_background_and_bias(_post(bias=True))
    assert len(axes) == 2
    lines = {ln.get_label(): ln for ln in axes[1].get_lines()}
    np.testing.assert_allclose(lines["Posterior"].get_ydata(), [0.1, -0.1])
    np.testing.assert_allclose(lines["Prior"].get_ydata(), [0.0, 0.0])


def test_by_site_relabels_the_locations_and_leaves_the_input_alone():
    series = obs_series(
        {"wbb": [1, 2], "-111.9_40.7_0": [3, 4], "-111.9_40.7_1": [5, 6]}, TIMES[:2]
    )
    site_of = {"wbb": "wbb", "-111.9_40.7_0": "trx01", "-111.9_40.7_1": "trx01"}
    out = viz.by_site(series, site_of)
    assert (
        list(out.index.get_level_values("obs_location")) == ["wbb"] * 2 + ["trx01"] * 4
    )
    assert list(out.index.get_level_values("obs_time")) == list(
        series.index.get_level_values("obs_time")
    )
    assert series.index.get_level_values("obs_location").nunique() == 3
    assert viz.by_site(series, None) is series
