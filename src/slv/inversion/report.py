"""
Domain totals, the fit metrics, the printed summary, Desroziers diagnostics and the plots of an SLV inversion.

Each function takes the solved :class:`~fips.Posterior` (``post``) and, where the whole
state is needed, the :class:`~fips.Problem` :func:`~slv.inversion.pipelines.build_problem`
gave (``problem``): with the coverage filter on, ``post.problem`` holds only the kept
cells.
"""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cartopy.io.img_tiles import GoogleTiles
from fips import Posterior, Problem, Vector
from lair import inventories

from slv.basemap import cached_tiler
from slv.inversion import viz
from slv.inversion.config import InversionConfig
from slv.inversion.data import obs_sites


def fluxes_as_inventory(
    config: InversionConfig, fluxes: pd.Series
) -> inventories.Inventory:
    """
    Converts a flux vector to an inventory format for easier analysis.

    Parameters
    ----------
    config : InversionConfig
        The inversion; its ``flux_freq`` gives the inventory's time step.
    fluxes : pd.Series
        Flux in umol/m2/s, indexed by ``time``, ``lat`` and ``lon``.
    """
    ds = fluxes.to_xarray().to_dataset()

    from slv.inversion.config import FLUX_FREQ_TIME_STEPS

    time_step = FLUX_FREQ_TIME_STEPS[config.flux_freq]

    return inventories.Inventory(
        ds, pollutant="CH4", src_units="umol/m2/s", time_step=time_step
    )


def total_units(config: InversionConfig) -> str:
    """
    Unit of :func:`calculate_total_flux`: it integrates each flux interval over its
    cells and its duration, so the mass part of ``output_units`` per interval.

    Parameters
    ----------
    config : InversionConfig
        The inversion; its ``output_units`` and ``flux_freq`` are read.
    """
    units = config.output_units or "umol/m2/s"
    return f"{units.split('/')[0]} per flux interval ({config.flux_freq})"


def calculate_total_flux(
    config: InversionConfig, fluxes: pd.Series, units=None
) -> pd.Series:
    """
    Domain-total emission per flux interval.

    The flux field is integrated over its cells' areas and each interval's duration
    (lair ``absolute_emissions``), so the result is a mass per interval, e.g. Gg per
    ``MS`` interval for ``units="Gg/m2/s"``.

    Parameters
    ----------
    config : InversionConfig
        The inversion (its ``flux_freq``).
    fluxes : pd.Series
        Flux in umol/m2/s indexed by (time, lat, lon); its ``name`` must be set.
    units : str, optional
        Convert to these flux units before integrating (e.g. ``"Gg/m2/s"``).

    Returns
    -------
    pd.Series
        Total per flux time.
    """
    inventory = fluxes_as_inventory(config, fluxes)
    if units:
        inventory = inventory.convert_units(units)
    return inventory.absolute_emissions[fluxes.name].sum(dim=("lat", "lon")).to_series()


def desroziers_diagnostic(
    post: Posterior,
    groupby: str | pd.Series | list[str | pd.Series] | None = "obs_location",
    freq: str | None = None,
) -> pd.DataFrame:
    """
    Compare Desroziers-diagnosed vs specified observation error variances.

    Parameters
    ----------
    post : Posterior
        The solved inversion.
    groupby : str, Series, list, or None
        What to aggregate by: index level(s), or a Series with the obs' index (as
        :meth:`pandas.DataFrame.groupby` takes it, for example each obs' site).
        The default, the ``obs_location`` level, is one group per site for a tower
        but one per receptor for mobile obs. Use None for per-observation values.
    freq : str, optional
        Temporal resampling frequency (e.g. 'MS', 'QS', 'YS').
        Groups obs_time into bins at this frequency in addition to
        any levels in ``groupby``.

    Returns
    -------
    pd.DataFrame
        Columns: diagnosed, specified (the obs error variances the solve used, so
        divided by ``gamma``), ratio (diagnosed / specified).
    """
    groupers: list = []
    if groupby is not None:
        groupers.extend([groupby] if isinstance(groupby, str | pd.Series) else groupby)
    if freq is not None:
        groupers.append(pd.Grouper(level="obs_time", freq=freq))
    if not groupers:
        return post.desroziers()
    # one observation block, so fips's ``block`` level says nothing
    return post.desroziers(by=groupers).droplevel("block")


def domain_totals(
    config: InversionConfig, post: Posterior, problem: Problem, units: str | None = None
) -> tuple[pd.Series, pd.Series]:
    """
    Prior and posterior domain totals over every cell of ``problem``, in ``units``
    (``config.output_units`` by default).

    With the coverage filter on, the cells left out of ``post.problem`` are at their
    prior in the posterior.

    Parameters
    ----------
    config : InversionConfig
        The config of the solve.
    post : fips.Posterior
        The solved problem.
    problem : fips.Problem
        The problem whose cells are totaled.
    units : str, optional
        Flux units to convert to before integrating; default ``config.output_units``.

    Returns
    -------
    prior, posterior : pd.Series
        The totals per flux interval.
    """
    estimate = post.estimate.combine_first(problem.prior)
    prior = problem.prior.to_series("flux").rename("prior")
    posterior = estimate.to_series("flux").rename("posterior")
    return (
        calculate_total_flux(config, prior, units=units or config.output_units),
        calculate_total_flux(config, posterior, units=units or config.output_units),
    )


def _obs_and_background(problem: Problem) -> tuple[pd.Series, pd.Series | float]:
    """The observed concentration of ``problem`` and its background (0 if it has none)."""
    obs = problem.obs.to_series("concentration")
    if problem.offset is None:
        return obs, 0.0
    return obs, problem.offset.to_series("concentration")


def fit_metrics(post: Posterior) -> pd.DataFrame:
    r"""
    The fit of the prior and the posterior to the observations, one row each.

    The one place the sweep table (:func:`run_metrics`) and
    the printed report (:func:`summarize`) take their fit numbers from, so the two
    always agree. The modeled concentration is :math:`H x + c`, with :math:`c` the
    background (the problem's offset), and the residual is the modeled minus the
    observed concentration. Let :math:`z` be the observed concentration and
    :math:`e = z - c` the observed enhancement.

    Parameters
    ----------
    post :
        The solved :class:`~fips.Posterior`; ``post.problem`` supplies the
        observations, the background and the prior.

    Returns
    -------
    pandas.DataFrame
        Index ``prior`` and ``posterior``; columns, in the units of the observations
        except the two R²:

        ``conc_rmse``
            The root mean square of the residual.
        ``conc_mean_bias``
            The mean of the residual, **model minus observed**: positive when the
            model is above the observations.
        ``enh_r2``
            The R² of the enhancement variance,
            :math:`1 - \sum (e - m)^2 / \sum (e - \bar{e})^2`, with :math:`m` the
            modeled enhancement :math:`H x`. It penalizes a bias or a wrong scale
            (a model twice too large everywhere scores far below 1), and is negative
            when the model fits worse than the mean enhancement.
        ``enh_corr2``
            The squared correlation of :math:`e` and :math:`m`. It ignores a bias
            and a scale (a model twice too large everywhere scores 1). For the
            posterior it is fips's :attr:`~fips.Posterior.r2`.

        Both R² are taken on the enhancement, not on the concentration: the
        background follows the observations from day to day, so an R² of the
        concentration scores the background's fit, not the state's. Both are
        ``nan`` when the observed enhancement is constant.

    See Also
    --------
    summarize : Prints these numbers.
    run_metrics : Puts them, with the totals, in the sweep table.

    Examples
    --------
    A model that is 1 above the observations everywhere has a mean bias of +1, and
    an enhancement R² below its squared correlation of 1:

    >>> import fips
    >>> import numpy as np
    >>> import pandas as pd
    >>> from slv.inversion.report import fit_metrics
    >>> index = pd.MultiIndex.from_product(
    ...     [["wbb"], pd.date_range("2020-01-01", periods=4)],
    ...     names=["obs_location", "obs_time"],
    ... )
    >>> x0 = fips.Vector.from_series(
    ...     pd.Series([1.0], index=pd.Index([0], name="cell")), block="flux"
    ... )
    >>> obs = fips.Vector.from_series(
    ...     pd.Series([1.0, 2.0, 3.0, 4.0], index=index), block="concentration"
    ... )
    >>> H = np.array([[1.0], [2.0], [3.0], [4.0]])
    >>> problem = fips.Problem(
    ...     prior=x0,
    ...     prior_cov=fips.Independent().with_std(0.1),
    ...     obs=obs,
    ...     obs_cov=fips.Independent().with_std(1.0),
    ...     forward=fips.Operator(H, obs.space, x0.space),
    ...     offset=1.0,  # the model is H x + 1: 1 above these observations
    ... )
    >>> post = fips.solve(problem)
    >>> fit_metrics(post).loc["prior", ["conc_mean_bias", "enh_corr2"]].round(
    ...     2
    ... ).tolist()
    [1.0, 1.0]
    """
    problem = post.problem
    obs, background = _obs_and_background(problem)
    enhancement = obs - background
    ss_tot = float(((enhancement - enhancement.mean()) ** 2).sum())

    modeled = {
        "prior": problem.predict(problem.prior),
        "posterior": post.modeled_obs,
    }
    rows = {}
    for state, vector in modeled.items():
        model = vector.to_series("concentration")
        residual = model - obs
        ss_res = float((residual**2).sum())
        rows[state] = {
            "conc_rmse": float(np.sqrt((residual**2).mean())),
            "conc_mean_bias": float(residual.mean()),
            "enh_r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "enh_corr2": float(enhancement.corr(model - background) ** 2),
        }
    return pd.DataFrame.from_dict(rows, orient="index")


#: The numbers :func:`run_metrics` gives, in the order of the sweep table's columns.
METRIC_NAMES = (
    "reduced_chi2",
    "chi2_distance",
    "DOFS",
    "uncertainty_reduction",
    "prior_total_Gg_per_yr",
    "posterior_total_Gg_per_yr",
    "flux_change_pct",
    "prior_conc_rmse",
    "posterior_conc_rmse",
    "prior_conc_mean_bias",
    "posterior_conc_mean_bias",
    "prior_enh_r2",
    "posterior_enh_r2",
    "prior_enh_corr2",
    "posterior_enh_corr2",
    "n_obs",
    "n_state",
)


def run_metrics(
    config: InversionConfig, post: Posterior, problem: Problem | None = None
) -> dict[str, Any]:
    """
    Every number a solved inversion reports, as one flat dict: the sweep table's metrics.

    The primary target metric is ``reduced_chi2``, ideally close to 1.0, which
    indicates the error covariances are well-specified; ``chi2_distance`` is its
    distance from 1. ``DOFS`` and ``uncertainty_reduction`` are fips's.

    The ``prior_*`` and ``posterior_*`` fit numbers are the rows of
    :func:`fit_metrics`, the numbers :func:`summarize` prints: the root mean square
    (``*_conc_rmse``) and the mean (``*_conc_mean_bias``, **model minus observed**,
    positive when the model is above the observations) of the residual between the
    modeled concentration (``H x + background``) and the observed one, in the units
    of the observations; and two R² of the enhancement (observed concentration minus
    background): ``*_enh_r2``, the enhancement-variance R² ``1 - SS_res/SS_tot``, and
    ``*_enh_corr2``, the squared correlation, which ignores a
    bias or a scale.

    Parameters
    ----------
    config :
        :class:`~slv.inversion.config.InversionConfig` used for this run.
    post :
        The posterior the pipeline returned (:func:`~slv.inversion.pipelines.run`).
    problem :
        The whole problem the pipeline was given (``post.problem`` by default). The
        domain totals (``prior_total_Gg_per_yr``, ``posterior_total_Gg_per_yr``,
        ``flux_change_pct``) cover every cell of it, as :func:`summarize` does: with
        the coverage filter on (``config.jacobian_coverage_percentile``), the cells
        left out of the solve count at their prior. The totals are rates in Gg per
        year (the mass emitted from ``tstart`` to ``tend`` over that period in years
        of 365.25 days), so runs with another ``flux_freq`` or ``output_units``
        compare. The fit numbers and ``n_state`` are of the problem that was solved,
        ``post.problem``.

    Returns
    -------
    dict
        The :data:`METRIC_NAMES`, and ``warning``. A metric that could not be
        computed is ``None`` and the reason is in ``warning`` (``None`` when every
        metric was computed).
    """
    whole = post.problem if problem is None else problem
    problem = post.problem
    warnings = []

    metrics: dict[str, Any] = dict.fromkeys(METRIC_NAMES)
    metrics |= {
        "reduced_chi2": float(post.reduced_chi2),
        "chi2_distance": abs(float(post.reduced_chi2) - 1.0),
        "DOFS": float(post.dofs),
        "uncertainty_reduction": float(post.uncertainty_reduction),
    }

    # Domain-integrated flux totals over every cell, the left-out ones at their prior:
    # one fixed unit, mass per year, so that no setting changes what the number means
    try:
        total_prior, total_posterior = domain_totals(
            config, post, whole, units="Gg/m2/s"
        )
        tstart, tend = config.flux_window
        years = (tend - tstart) / pd.Timedelta(days=365.25)
        prior_total = float(total_prior.sum() / years)
        posterior_total = float(total_posterior.sum() / years)
        metrics["prior_total_Gg_per_yr"] = prior_total
        metrics["posterior_total_Gg_per_yr"] = posterior_total
        if prior_total != 0:
            metrics["flux_change_pct"] = (
                (posterior_total - prior_total) / prior_total * 100
            )
    except Exception as exc:
        warnings.append(f"flux totals failed: {exc!r}")

    # Fit to the observed concentrations, from the one helper the printed report uses
    try:
        fit = fit_metrics(post)
        for state in fit.index:
            for name, value in fit.loc[state].items():
                metrics[f"{state}_{name}"] = float(value)
        metrics["n_obs"] = int(len(problem.obs))
        metrics["n_state"] = len(problem.prior)  # flux and bias states, as DOFS counts
    except Exception as exc:
        warnings.append(f"concentration fit failed: {exc!r}")

    metrics["warning"] = "; ".join(warnings) or None
    return metrics


def _trend(series: pd.Series):
    """The linear fit of a series indexed by time against the time in years."""
    from scipy import stats

    t = pd.DatetimeIndex(series.index)
    return stats.linregress(t.year + (t.day_of_year - 1) / 365.25, series.values)


def _print_fit(post: Posterior) -> None:
    """The fit of the solve, its fluxes and the modeled concentrations, printed."""
    problem = post.problem
    obs, background = _obs_and_background(problem)
    enhancement = obs - background
    prior_flux = problem.prior.to_series("flux")
    post_flux = post.estimate.to_series("flux")

    # --- Atmospheric metrics ---
    mean_enhancement = np.mean(enhancement)
    fit = fit_metrics(post)
    prior_fit, post_fit = fit.loc["prior"], fit.loc["posterior"]

    # --- Flux and Bayesian metrics ---
    n = len(prior_flux)
    n_state = len(problem.prior)  # the flux cells and any bias states: what DOFS counts
    m = len(obs)
    dofs = post.dofs
    n_negative = int((post_flux < 0).sum())
    prior_by_time = prior_flux.groupby(level="time").mean()
    post_by_time = post_flux.groupby(level="time").mean()
    change_pct = ((post_by_time / prior_by_time) - 1) * 100

    print("==================================================")
    print("          FLUX INVERSION SUMMARY REPORT           ")
    print("==================================================")
    print(f"State Vector Size (n):       {n_state}")
    print(f"Observation Vector Size (m): {m}")
    print(
        f"Degrees of Freedom (DOFS):   {dofs:.2f} ({(dofs / n_state) * 100:.1f}% of state)"
    )
    print(f"Reduced Chi-Square:          {post.reduced_chi2:.3f}")
    print(f"Uncertainty Reduction:       {post.uncertainty_reduction * 100:.1f}%")
    print("--------------------------------------------------")
    print("FLUX ESTIMATES (per grid cell):")
    print(f"  Mean Prior Flux:     {prior_flux.mean():.4f}")
    print(f"  Mean Posterior Flux: {post_flux.mean():.4f}")
    print(f"  Negative Cells:     {n_negative} / {n} ({n_negative / n * 100:.1f}%)")
    print("--------------------------------------------------")
    print("ATMOSPHERIC CONCENTRATIONS (Model vs Obs):")
    print(f"  Mean Obs Enhancement: {mean_enhancement:.4f}")
    print(f"  RMSE (Prior):         {prior_fit.conc_rmse:.4f}")
    print(f"  RMSE (Posterior):     {post_fit.conc_rmse:.4f}")
    print(f"  Mean Bias, model - obs (Prior):     {prior_fit.conc_mean_bias:.4f}")
    print(f"  Mean Bias, model - obs (Posterior): {post_fit.conc_mean_bias:.4f}")
    print(f"  Enhancement R^2, 1 - SS_res/SS_tot (Prior):     {prior_fit.enh_r2:.3f}")
    print(f"  Enhancement R^2, 1 - SS_res/SS_tot (Posterior): {post_fit.enh_r2:.3f}")
    print(
        f"  Enhancement corr^2 (Prior):                     {prior_fit.enh_corr2:.3f}"
    )
    print(f"  Enhancement corr^2 (Posterior):                 {post_fit.enh_corr2:.3f}")
    print("--------------------------------------------------")
    print("MEAN FLUX BY TIMESTEP:")
    timestep_df = pd.DataFrame(
        {"prior": prior_by_time, "posterior": post_by_time, "change_%": change_pct}
    )
    print(timestep_df.to_string(float_format="%.4f"))
    if len(post_by_time) > 2:
        slope, _, r_value, p_value, _ = _trend(post_by_time)
        print("--------------------------------------------------")
        print("POSTERIOR FLUX TREND:")
        print(
            f"  Slope:   {slope:+.4f} /yr\n"
            f"  R^2:     {r_value**2:.3f}\n"
            f"  p-value: {p_value:.3g}"
        )
    print("==================================================")


def summarize(
    config: InversionConfig, post: Posterior, problem: Problem | None = None
) -> None:
    """
    Print the fit of the solve, then prior and posterior domain totals.

    The fit against the observed concentrations (RMSE, mean bias as model minus
    observed, and the two R² of the enhancement) is :func:`fit_metrics`, the same
    numbers the sweep table holds.

    Totals are per flux interval (:func:`calculate_total_flux`) in
    ``config.output_units``, over every cell of ``problem`` (``post.problem`` by
    default): with the coverage filter on, the cells left out of the solve are at their
    prior, so both totals cover the full domain. With more than two intervals a linear
    trend of the posterior is printed.

    Parameters
    ----------
    config : InversionConfig
        The config of the solve.
    post : fips.Posterior
        The solved problem.
    problem : fips.Problem, optional
        The problem whose cells are totaled; default ``post.problem``.
    """
    problem = post.problem if problem is None else problem
    _print_fit(post)
    total_prior, total_post = domain_totals(config, post, problem)
    units = total_units(config)

    print("--------------------------------------------------")
    print(f"DOMAIN TOTAL EMISSIONS [{units}]:")
    summary = pd.DataFrame(
        {
            "prior": total_prior,
            "posterior": total_post,
            "change_%": ((total_post / total_prior) - 1) * 100,
        }
    )
    print(summary.to_string(float_format="%.2f"))
    print(f"  Mean Prior:     {total_prior.mean():.2f}")
    print(f"  Mean Posterior: {total_post.mean():.2f}")
    print(
        f"  Mean Change:    {((total_post.mean() / total_prior.mean()) - 1) * 100:+.1f}%"
    )

    if len(total_post) > 2:
        slope, _, r_value, p_value, _ = _trend(total_post)
        print(
            f"  Trend:          {slope:+.2f} [{units}]/yr (R^2={r_value**2:.3f}, p={p_value:.3g})"
        )
    print("==================================================")


def _cells(vector: Vector) -> set:
    """The (lat, lon) cells of a vector's ``flux`` block."""
    flux = vector.space.select("flux")
    return set(
        zip(flux.get_level_values("lat"), flux.get_level_values("lon"), strict=True)
    )


def _default_tiler() -> GoogleTiles:
    """
    Satellite tiles cached on disk: the maps' tiles when no ``tiler`` is given.

    Built by :func:`slv.basemap.cached_tiler`, so that parallel tests, or sweep jobs
    on one node that each draw their first map, do not fail in a race for cartopy's
    cache folder.
    """
    return cached_tiler(GoogleTiles, style="satellite")


def plot_inputs(
    config: InversionConfig,
    problem: Problem,
    solved: Problem,
    tiler=None,
    zoom: int = 10,
) -> None:
    """
    Plot the grid and sites, the obs time series and the prior fluxes.

    ``solved`` is the problem the solve gets: ``problem`` itself, or, with the coverage
    filter on, its restriction to the covered cells (the others are shaded). ``tiler``
    is a cartopy tile source for the maps (satellite tiles by default) and ``zoom`` its
    zoom level.

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    problem : Problem
        The inversion problem.
    solved : Problem
        The problem the solve gets.
    tiler : cartopy tile source, optional
        Background tiles for the maps; satellite tiles by default.
    zoom : int
        The tiles' zoom level.
    """
    tiler = _default_tiler() if tiler is None else tiler
    viz.plot_grid(
        config.grid,
        extent=config.map_extent,
        tiler=tiler,
        zoom=zoom,
        sites=config.sites,
        site_config=config.site_config,
    )
    viz.plot_concentrations(problem.obs.to_series("concentration"))

    prior = problem.prior.to_series("flux").rename("prior").to_xarray()
    if len(solved.prior) < len(problem.prior):
        viz.plot_flux_with_coverage(
            prior,
            _cells(solved.prior),
            _cells(problem.prior),
            dx=config.dx,
            dy=config.dy,
            extent=config.map_extent,
            tiler=tiler,
            zoom=zoom,
            title="Prior Flux (shaded = unconstrained)",
            cmap="Reds",
        )
    else:
        viz.plot_inventory(prior, extent=config.map_extent, tiler=tiler, zoom=zoom)
    plt.show()


def _site_of(config: InversionConfig, post: Posterior) -> dict:
    """The site of each ``obs_location`` label of ``post``'s obs, for the plots."""
    locations = post.problem.obs.index.get_level_values("obs_location").unique()
    return dict(zip(locations, obs_sites(config, locations), strict=True))


def plot_results(
    config: InversionConfig,
    post: Posterior,
    problem: Problem,
    tiler=None,
    zoom: int = 10,
) -> None:
    """
    Plot the posterior fluxes, the full-domain posterior (with the coverage filter on),
    domain totals over time, modelled vs observed concentrations, residuals, and
    background and bias. ``tiler`` and ``zoom`` are the maps' tiles, as in
    :func:`plot_inputs`.

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    post : Posterior
        The solved inversion.
    problem : Problem
        The full-domain problem, before the coverage filter.
    tiler : cartopy tile source, optional
        Background tiles for the maps; satellite tiles by default.
    zoom : int
        The tiles' zoom level.
    """
    tiler = _default_tiler() if tiler is None else tiler
    viz.plot_fluxes(
        post,
        tiler=tiler,
        zoom=zoom,
        add_sites=True,
        sites=config.sites,
        site_config=config.site_config,
    )

    if len(post.problem.prior) < len(problem.prior):
        estimate = post.estimate.combine_first(problem.prior)
        viz.plot_flux_with_coverage(
            estimate.to_series("flux").rename("posterior").to_xarray(),
            _cells(post.problem.prior),
            _cells(problem.prior),
            dx=config.dx,
            dy=config.dy,
            extent=config.map_extent,
            tiler=tiler,
            zoom=zoom,
            title="Reconstructed Posterior (shaded = unconstrained)",
            cmap="coolwarm",
            sites=config.sites,
            site_config=config.site_config,
        )

    total_prior, total_posterior = domain_totals(config, post, problem)
    viz.plot_total_fluxes_over_time(
        total_prior, total_posterior, units=total_units(config)
    )
    site_of = _site_of(config, post)
    viz.plot_obs(post, site_of=site_of)
    viz.plot_residuals(post, site_of=site_of)
    viz.plot_background_and_bias(post, site_of=site_of)
    plt.show()


def plot_diagnostics(
    config: InversionConfig,
    post: Posterior,
    problem: Problem,
    tiler=None,
    zoom: int = 10,
) -> None:
    """
    Plot fluxes per time step, the Desroziers diagnostics and, with the coverage
    filter on, the left-out cells' contribution to the obs. ``tiler`` and ``zoom`` are
    the maps' tiles, as in :func:`plot_inputs`.

    Parameters
    ----------
    config : InversionConfig
        The inversion.
    post : Posterior
        The solved inversion.
    problem : Problem
        The full-domain problem, before the coverage filter.
    tiler : cartopy tile source, optional
        Background tiles for the maps; satellite tiles by default.
    zoom : int
        The tiles' zoom level.
    """
    tiler = _default_tiler() if tiler is None else tiler
    viz.plot_fluxes_by_timestep(
        post,
        extent=config.map_extent,
        tiler=tiler,
        zoom=zoom,
        add_sites=True,
        sites=config.sites,
        site_config=config.site_config,
    )
    site_of = _site_of(config, post)
    index = post.problem.obs.index
    sites = pd.Series(
        index.get_level_values("obs_location").map(site_of),
        index=index,
        name="obs_location",
    )
    viz.plot_desroziers(
        by_site=desroziers_diagnostic(post, groupby=sites),
        per_obs=viz.by_site(desroziers_diagnostic(post, groupby=None), site_of),
        timeseries=desroziers_diagnostic(post, groupby=sites, freq=config.flux_freq),
    )

    solved = post.problem
    filtered = len(solved.prior) < len(problem.prior)
    if filtered and solved.offset is not None and problem.offset is not None:
        offset = solved.offset.to_series("concentration")
        removed = offset - problem.offset.to_series("concentration")
        viz.plot_removed_contribution(removed, offset)
    plt.show()
