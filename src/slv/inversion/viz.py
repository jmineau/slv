"""
Plots of an SLV inversion: the domain, inputs, fluxes, domain totals and error
diagnostics. The plots of a solved inversion take its :class:`~fips.Posterior`.
"""

from collections.abc import Hashable, Mapping
from typing import TypeVar

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cartopy.mpl.geoaxes import GeoAxes
from fips import Covariance, Posterior
from lair.geo import PC, extent2bbox
from lair.ticks import add_latlon_ticks

from slv.basemap import SaltLake


def _mark(ax, add_sites, sites, site_config):
    """Draw the point sources and the sites on a map axes; returns its :class:`SaltLake`."""
    m = SaltLake(extent2bbox(ax.get_extent(PC)), ax=ax)
    if add_sites and sites is not None and site_config is not None:
        m.add_sites(sites, site_config, label="Site")
    m.add_point_sources()
    return m


def _map_axes(tiler):
    """A new figure with one map axes in the tiler's projection."""
    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={"projection": tiler.crs})
    assert isinstance(ax, GeoAxes)  # the projection makes it one
    return fig, ax


def plot_grid(
    grid,
    extent,
    tiler,
    zoom,
    add_sites=True,
    sites=None,
    site_config=None,
):
    """
    Map the state grid's cells over tiles, with the sites and CH4 point sources.
    Returns ``(fig, ax)``.

    Parameters
    ----------
    grid : xr.DataArray
        The state grid.
    extent : tuple
        Map extent ``(west, east, south, north)`` in degrees.
    tiler : cartopy tile source
        Background tiles.
    zoom : int
        The tiles' zoom level.
    add_sites : bool
        Mark ``sites`` on the map.
    sites : list of str, optional
        The sites to mark.
    site_config : pd.DataFrame, optional
        The site table, indexed by site.
    """
    fig, ax = _map_axes(tiler)

    ax.set_extent(extent, crs=PC)
    ax.add_image(tiler, zoom)

    grid.plot(
        ax=ax,
        transform=PC,
        add_colorbar=False,
        fc="None",
        ec="black",
        linewidth=1.5,
        zorder=1,
    )

    m = _mark(ax, add_sites, sites, site_config)

    add_latlon_ticks(ax, extent, x_rotation=45)

    # Clean up axis and title labels
    ax.set_title("SLV Inversion Domain and Sites", fontsize=14, fontweight="bold")
    ax.set(xlabel=None, ylabel=None)

    m.add_legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    fig.tight_layout(rect=(0, 0, 0.85, 1))
    return fig, ax


def plot_concentrations(obs):
    """
    Time series of the obs (a Series indexed by ``obs_location`` and ``obs_time``),
    one line per location. Returns ``(fig, ax)``.

    Parameters
    ----------
    obs : pd.Series
        The obs, indexed by ``(obs_location, obs_time)``.
    """
    fig, ax = plt.subplots()

    obs.unstack(level="obs_location").plot(ax=ax, alpha=0.7)

    ax.set(
        title="Valid CH$_4$ Observations",
        xlabel="Time [UTC]",
        ylabel="CH$_4$ [ppm]",
    )
    fig.autofmt_xdate()

    return fig, ax


def plot_inventory(
    inventory,
    extent,
    tiler,
    zoom,
):
    """
    Map the time-mean of a flux field (umol/m2/s, with a ``time`` dim) over tiles.
    Returns ``(fig, ax)``.

    Parameters
    ----------
    inventory : xr.DataArray
        Flux in umol/m2/s with a ``time`` dimension.
    extent : tuple
        Map extent ``(west, east, south, north)`` in degrees.
    tiler : cartopy tile source
        Background tiles.
    zoom : int
        The tiles' zoom level.
    """
    fig, ax = _map_axes(tiler)

    ax.set_extent(extent, crs=PC)
    ax.add_image(tiler, zoom)

    inventory.mean(dim="time").plot(
        ax=ax,
        transform=PC,
        add_colorbar=True,
        cmap="Reds",
        alpha=0.55,
        cbar_kwargs={"label": "CH$_4$ Flux [umol/m$^2$/s]"},
    )

    add_latlon_ticks(ax, extent, x_rotation=45)

    ax.set(title="Prior Flux Inventory (mean over time)")

    return fig, ax


def shade_removed_cells(ax, retained_cells, all_cells, dx, dy):
    """
    Shade removed (unconstrained) cells with cross-hatching.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The map axes.
    retained_cells : set of tuple
        ``(lat, lon)`` cell centers in the state.
    all_cells : set of tuple
        ``(lat, lon)`` cell centers of the whole domain.
    dx, dy : float
        Cell size in degrees.
    """
    from matplotlib.patches import Rectangle

    removed_cells = all_cells - retained_cells
    for lat, lon in removed_cells:
        rect = Rectangle(
            (lon - dx / 2, lat - dy / 2),
            dx,
            dy,
            linewidth=0.5,
            edgecolor="black",
            facecolor="none",
            hatch="///",
            transform=PC,
        )
        ax.add_patch(rect)
    return ax


def plot_flux_with_coverage(
    flux_xr,
    retained_cells,
    all_cells,
    dx,
    dy,
    extent,
    tiler,
    zoom,
    title,
    cmap="Reds",
    add_sites=True,
    sites=None,
    site_config=None,
):
    """
    Map the time-mean of a flux field with the cells outside the state shaded.

    ``title`` names the field, ``cmap`` colors it; the cells in ``all_cells`` but not
    in ``retained_cells`` are hatched (:func:`shade_removed_cells`). ``report`` draws
    the full prior (``"Reds"``) and the posterior filled in with the prior where the
    state was filtered (``"coolwarm"``).

    Parameters
    ----------
    flux_xr : xr.DataArray
        Flux in umol/m2/s with a ``time`` dimension.
    retained_cells : set of tuple
        ``(lat, lon)`` cell centers in the state.
    all_cells : set of tuple
        ``(lat, lon)`` cell centers of the whole domain.
    dx, dy : float
        Cell size in degrees.
    extent : tuple
        Map extent ``(west, east, south, north)`` in degrees.
    tiler : cartopy tile source
        Background tiles.
    zoom : int
        The tiles' zoom level.
    title : str
        The map's title.
    cmap : str
        Colormap of the flux.
    add_sites : bool
        Mark ``sites`` on the map.
    sites : list of str, optional
        The sites to mark.
    site_config : pd.DataFrame, optional
        The site table, indexed by site.
    """
    fig, ax = _map_axes(tiler)

    ax.set_extent(extent, crs=PC)
    ax.add_image(tiler, zoom)

    flux_xr.mean(dim="time").plot(
        ax=ax,
        transform=PC,
        add_colorbar=True,
        cmap=cmap,
        alpha=0.55,
        cbar_kwargs={"label": "CH$_4$ Flux [umol/m$^2$/s]"},
    )

    shade_removed_cells(ax, retained_cells, all_cells, dx, dy)

    _mark(ax, add_sites, sites, site_config)

    add_latlon_ticks(ax, extent, x_rotation=45)
    ax.set(title=title)

    return fig, ax


def plot_flux_maps(post: Posterior, tiler=None, tiler_zoom=10, time="mean", **kwargs):
    """
    Map the prior and posterior fluxes and their difference, one panel each.

    The fluxes are reduced over time by ``time``: ``"mean"`` or ``"std"`` over the flux
    times (no difference panel for ``"std"``), the position of one time (an int), or a
    time's label. The prior and posterior share one color scale.

    Parameters
    ----------
    post : Posterior
        The solved inversion (its state's ``flux`` block, by ``time``, ``lat``, ``lon``).
    tiler : cartopy tile source, optional
        Background tiles for every panel.
    tiler_zoom : int, default 10
        The tiles' zoom level.
    time : {"mean", "std"}, int or label, default "mean"
        How the flux times are reduced or which one is shown.
    **kwargs
        Passed to xarray's plotting (``cmap``, ``alpha``, ...).

    Returns
    -------
    fig : matplotlib.figure.Figure
        The figure.
    axes : numpy.ndarray
        Its panels: prior, posterior (and their difference).
    """

    def at_time(data):
        if time == "mean":
            return data.mean(dim="time")
        if time == "std":
            return data.std(dim="time")
        if isinstance(time, int):
            return data.isel(time=time)
        return data.sel(time=time)

    prior = at_time(post.problem.prior.to_series("flux").to_xarray())
    posterior = at_time(post.estimate.to_series("flux").to_xarray())

    subplot_kw = {}
    if tiler is not None:
        subplot_kw["projection"] = tiler.crs
    ncols = 3 if time != "std" else 2
    fig, axes = plt.subplots(ncols=ncols, sharey=True, subplot_kw=subplot_kw)
    if tiler is not None:
        # Expand the extent by half a cell so the edge cells are not clipped
        xs, ys = posterior["lon"], posterior["lat"]
        dx = float(xs.diff("lon").median()) if len(xs) > 1 else 0
        dy = float(ys.diff("lat").median()) if len(ys) > 1 else 0
        extent = [
            float(xs.min()) - dx / 2,
            float(xs.max()) + dx / 2,
            float(ys.min()) - dy / 2,
            float(ys.max()) + dy / 2,
        ]
        for ax in axes:
            ax.set_extent(extent, crs=PC)
            ax.add_image(tiler, tiler_zoom)
        kwargs["transform"] = PC

    vmin = min(prior.min(), posterior.min())
    vmax = max(prior.max(), posterior.max())
    alpha = kwargs.pop("alpha", 0.55)
    cmap = kwargs.pop("cmap", "RdBu_r" if vmin < 0 else "Reds")
    center = 0 if vmin < 0 else None
    shared = dict(
        x="lon",
        y="lat",
        vmin=None if vmin < 0 else vmin,
        vmax=vmax,
        cmap=cmap,
        alpha=alpha,
        center=center,
    )

    # The colorbar goes under the panels it covers
    fig.subplots_adjust(bottom=0.15)
    ax_prior, ax_post = axes[0], axes[1]
    width = ax_post.get_position().x1 - ax_prior.get_position().x0
    cbar_ax = fig.add_axes(
        (ax_prior.get_position().x0, ax_prior.get_position().y0 - 0.1, width, 0.05)
    )
    prior.plot(
        ax=ax_prior,
        cbar_ax=cbar_ax,
        cbar_kwargs={"orientation": "horizontal", "label": "flux"},
        **shared,
        **kwargs,
    )
    posterior.plot(ax=ax_post, add_colorbar=False, **shared, **kwargs)
    fig.suptitle("flux", fontsize=16, y=ax_prior.get_position().y1 + 0.13)
    fig.text(
        0.5,
        ax_prior.get_position().y1 + 0.05,
        f"time = {time}",
        ha="center",
        va="bottom",
        fontsize=10,
    )
    ax_prior.set(title="Prior", xlabel=None, ylabel=None)
    ax_post.set(title="Posterior", xlabel=None, ylabel=None)

    if time != "std":
        ax_res = axes[-1]
        cbar_res = fig.add_axes(
            (
                ax_res.get_position().x0,
                ax_res.get_position().y0 - 0.1,
                ax_res.get_position().width,
                0.05,
            )
        )
        (posterior - prior).plot(
            ax=ax_res,
            x="lon",
            y="lat",
            cmap="PiYG",
            alpha=alpha,
            center=0,
            cbar_ax=cbar_res,
            cbar_kwargs={"orientation": "horizontal", "label": "Posterior - Prior"},
            **kwargs,
        )
        ax_res.set(title="Posterior - Prior", xlabel=None, ylabel=None)
    return fig, axes


def plot_fluxes(
    post: Posterior,
    tiler,
    zoom,
    add_sites=True,
    sites=None,
    site_config=None,
):
    """
    The prior / posterior flux maps (:func:`plot_flux_maps`), with sites and point
    sources added to every panel.

    Parameters
    ----------
    post : Posterior
        The solved inversion.
    tiler : cartopy tile source
        Background tiles.
    zoom : int
        The tiles' zoom level.
    add_sites : bool
        Mark ``sites`` on every panel.
    sites : list of str, optional
        The sites to mark.
    site_config : pd.DataFrame, optional
        The site table, indexed by site.
    """
    fig, axes = plot_flux_maps(post, tiler=tiler, tiler_zoom=zoom)

    for ax in axes:
        _mark(ax, add_sites, sites, site_config)


def plot_fluxes_by_timestep(
    post: Posterior,
    extent,
    tiler,
    zoom,
    add_sites=True,
    sites=None,
    site_config=None,
):
    """
    One posterior flux map per flux time (8 per row), with sites and point sources.
    Returns the xarray ``FacetGrid``.

    Parameters
    ----------
    post : Posterior
        The solved inversion.
    extent : tuple
        Map extent ``(west, east, south, north)`` in degrees.
    tiler : cartopy tile source
        Background tiles.
    zoom : int
        The tiles' zoom level.
    add_sites : bool
        Mark ``sites`` on every panel.
    sites : list of str, optional
        The sites to mark.
    site_config : pd.DataFrame, optional
        The site table, indexed by site.
    """
    facet = (
        post.estimate.to_series("flux")
        .to_xarray()
        .astype(float)
        .plot(
            col="time",
            col_wrap=8,
            subplot_kws={"projection": tiler.crs},
            transform=PC,
            alpha=0.6,
            cmap="coolwarm",
        )
    )
    for ax in facet.axs.flatten():
        ax.set_extent(extent, crs=PC)
        ax.add_image(tiler, zoom)
        _mark(ax, add_sites, sites, site_config)

    return facet


def plot_removed_contribution(removed_contribution, background):
    """
    Plot the concentration contribution from unconstrained cells vs background.

    Parameters
    ----------
    removed_contribution : pd.Series
        The concentration the unconstrained cells add to each obs [ppm].
    background : pd.Series
        The background of each obs [ppm], indexed by ``(obs_location, obs_time)``.
    """
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    times = background.index.get_level_values("obs_time")

    axes[0].plot(times, background.values, color="C0")
    axes[0].set(ylabel="Background [ppm]", title="Background Concentration")

    axes[1].plot(times, removed_contribution.values, color="C1")
    axes[1].set(
        ylabel="Contribution [ppm]",
        title="Unconstrained Cells' Contribution",
        xlabel="Time [UTC]",
    )

    fig.suptitle("Constant Term Components", fontsize=14, fontweight="bold")
    fig.tight_layout()

    return fig, axes


def plot_total_fluxes_over_time(*total_fluxes: pd.Series, units: str | None = None):
    """
    Domain-total emissions over time; ``units`` labels the y axis (e.g. "Gg per MS
    interval", as from :func:`~slv.inversion.report.calculate_total_flux`).

    Parameters
    ----------
    *total_fluxes : pd.Series
        One domain-total series per line, labeled by its ``name``.
    units : str, optional
        The y axis unit.
    """
    fig, ax = plt.subplots()

    for flux in total_fluxes:
        flux.plot(ax=ax, label=flux.name)

    ax.set(
        title="Total Emissions for Inversion Domain",
        xlabel="Time [UTC]",
        ylabel=f"Total CH$_4$ emissions [{units}]"
        if units
        else "Total CH$_4$ emissions",
    )
    fig.autofmt_xdate()

    ax.legend()

    return fig, ax


def plot_mdm_components(components: dict[str, Covariance]):
    """
    Plot the typical error std of each MDM error component, in ppm.

    Parameters
    ----------
    components : dict of str to fips.Covariance
        The component covariances, on the same obs, by name.

    Notes
    -----
    A component's bar is the root mean square of its std over the obs
    (``sqrt(mean(variances))``), read from the covariance's diagonal. It does not
    change with the number of obs or with the correlation between them.
    """
    names = list(components)
    total_errors = [np.sqrt(S.variances.values.mean()) for S in components.values()]

    # Create bar plot
    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.bar(names, total_errors, alpha=0.7, edgecolor="black", linewidth=1.5)

    # Color bars with a gradient
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(names)))
    for bar, color in zip(bars, colors, strict=False):
        bar.set_color(color)

    ax.set_ylabel("RMS error std [ppm]", fontsize=12)
    ax.set_xlabel("MDM Error Component", fontsize=12)
    ax.set_title("Model-Data Mismatch Error Components", fontsize=14, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")

    # Rotate x-axis labels if needed
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")

    plt.tight_layout()

    return fig, ax


_Frame = TypeVar("_Frame", pd.Series, pd.DataFrame)


def by_site(obj: _Frame, site_of: Mapping | None) -> _Frame:
    """
    ``obj`` with its ``obs_location`` index level replaced by each location's site.

    A mobile obs is keyed by its receptor's location id, so plotting by ``obs_location``
    draws one line or bar per receptor; this relabels to one per site. ``obj`` is not
    changed.

    Parameters
    ----------
    obj : pd.Series or pd.DataFrame
        Indexed by a MultiIndex with an ``obs_location`` level.
    site_of : mapping or None
        The site of each ``obs_location`` label (as
        :func:`~slv.inversion.data.obs_sites` gives it). None leaves ``obj`` as is.

    Returns
    -------
    pd.Series or pd.DataFrame
        A copy of ``obj`` with the new labels.
    """
    if site_of is None:
        return obj
    index = obj.index
    sites = index.get_level_values("obs_location").map(site_of)
    arrays = [
        sites if name == "obs_location" else index.get_level_values(i)
        for i, name in enumerate(index.names)
    ]
    return obj.set_axis(pd.MultiIndex.from_arrays(arrays, names=index.names))


def plot_desroziers(
    by_site: pd.DataFrame, per_obs: pd.DataFrame, timeseries: pd.DataFrame
):
    """
    Plot Desroziers diagnostic: variance comparison, box-whisker, and timeseries.

    Parameters
    ----------
    by_site : pd.DataFrame
        Site-aggregated Desroziers diagnostic (default groupby) with
        'diagnosed', 'specified', and 'ratio' columns.
    per_obs : pd.DataFrame
        Per-observation Desroziers diagnostic (groupby=None) with
        'diagnosed', 'specified', and 'ratio' columns. Index should have
        'obs_location' and 'obs_time' levels.
    timeseries : pd.DataFrame
        Temporally-aggregated Desroziers diagnostic with 'ratio' column.
        Index should have 'obs_location' and 'obs_time' levels.
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 13))

    # --- Panel 1: side-by-side variance bars by site ---
    x = np.arange(len(by_site))
    width = 0.35
    labels = [str(idx) for idx in by_site.index]

    ax1.bar(
        x - width / 2,
        by_site["specified"],
        width,
        label="Specified (MDM)",
        color="steelblue",
        edgecolor="black",
        linewidth=0.8,
    )
    ax1.bar(
        x + width / 2,
        by_site["diagnosed"],
        width,
        label="Diagnosed (Desroziers)",
        color="coral",
        edgecolor="black",
        linewidth=0.8,
    )
    ax1.set_ylabel("Mean Variance [ppm$^2$]")
    ax1.set_title(
        "Desroziers Diagnostic: Specified vs Diagnosed Error", fontweight="bold"
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis="y")

    # --- Panel 2: box-whisker of ratio by site ---
    plot_data = per_obs.reset_index()
    upper = plot_data["ratio"].quantile(0.95)
    by_location = list(plot_data.groupby("obs_location", sort=False)["ratio"])
    boxes = ax2.boxplot(
        [ratio.dropna() for _, ratio in by_location],
        showfliers=False,
        patch_artist=True,
        medianprops={"color": "black"},
    )
    for i, box in enumerate(boxes["boxes"]):
        box.set_facecolor(plt.get_cmap("Set2")(i))  # an integer picks the i-th color
    ax2.set_xticks(
        range(1, len(by_location) + 1), [str(site) for site, _ in by_location]
    )
    ax2.set_ylim(top=max(upper * 1.1, 1.5))
    ax2.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax2.set_ylabel("Ratio (Diagnosed / Specified)")
    ax2.set_xlabel("")
    ax2.set_title("Desroziers Ratio Distribution by Site", fontweight="bold")
    ax2.grid(True, alpha=0.3, axis="y")

    # --- Panel 3: ratio timeseries per site ---
    ts = timeseries.reset_index()
    for site, group in ts.groupby("obs_location"):
        ax3.plot(
            group["obs_time"], group["ratio"], marker="o", markersize=3, label=site
        )
    ax3.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax3.set_ylabel("Ratio (Diagnosed / Specified)")
    ax3.set_xlabel("Time [UTC]")
    ax3.set_title("Desroziers Ratio Over Time", fontweight="bold")
    ax3.legend(title="Site")
    ax3.grid(True, alpha=0.3)
    # Rotate only the time axis: autofmt_xdate hides the site names on panels 1 and 2
    ax3.tick_params(axis="x", labelrotation=30)
    plt.setp(ax3.get_xticklabels(), ha="right")

    plt.tight_layout()

    return fig, (ax1, ax2, ax3)


# The shortest step between two obs times that the obs and residual plots shade as no data.
_GAP = pd.Timedelta("7D")


def _rolling_mean_with_gaps(data, window):
    """
    The centered rolling mean of a frame or series sorted by time, and its gaps.

    A gap is a step between two times longer than ``_GAP``; the mean is NaN from
    the middle of each gap to its end, which breaks a line drawn from it. Returns the mean
    and the ``(start, end)`` of each gap.
    """
    times = data.index
    gap_ends = times[times.to_series().diff() > _GAP]
    gaps = [(times[times < end][-1], end) for end in gap_ends]
    smoothed = data.rolling(window=window, center=True, min_periods=1).mean()
    for start, end in gaps:
        smoothed.loc[start + (end - start) / 2 : end] = np.nan
    return smoothed, gaps


def _set_percentile_ylim(ax, values) -> None:
    """y-limits from the 1st and 99th percentiles, so outliers do not flatten the rest."""
    values = np.asarray(values, dtype=float).ravel()
    values = values[~np.isnan(values)]
    if len(values) > 0:
        p01, p99 = np.percentile(values, [1, 99])
        margin = (p99 - p01) * 0.1
        ax.set_ylim(p01 - margin, p99 + margin)


def plot_obs(
    post: Posterior,
    location: Hashable | list | None = None,
    site_of: Mapping | None = None,
    rolling_window: str | int = "30D",
    show_raw: bool = True,
) -> np.ndarray:
    """
    Plot the obs against what the prior and the posterior model, one figure per location.

    Three series over time: the observed concentrations, the posterior's modeled ones
    (``post.modeled_obs``) and the prior's (``problem.predict(problem.prior)``), each as
    points and as a rolling mean. A gap in a location's times longer than a week
    is shaded, and the rolling means break there.

    Parameters
    ----------
    post : Posterior
        The solved inversion.
    location : label or list of labels, optional
        The location (or locations) to plot. By default, every location.
    site_of : mapping, optional
        The site of each ``obs_location`` label (see :func:`~slv.inversion.viz.by_site`);
        with it the locations are sites, one figure per site instead of one per
        receptor.
    rolling_window : str or int, default '30D'
        The window of the rolling means, as ``DataFrame.rolling`` takes it.
    show_raw : bool, default True
        Whether to draw the points behind the rolling means.

    Returns
    -------
    numpy.ndarray
        The axes, one per location.
    """
    from matplotlib.artist import Artist
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    problem = post.problem
    data = pd.concat(
        [
            problem.obs.to_series("concentration").rename("observed"),
            post.modeled_obs.to_series("concentration").rename("posterior"),
            problem.predict(problem.prior).to_series("concentration").rename("prior"),
        ],
        axis=1,
    )
    data = by_site(data, site_of)
    if location is None:
        locations = list(data.index.get_level_values("obs_location").unique())
    elif isinstance(location, list):
        locations = location
    else:
        locations = [location]

    colors = ["black", "red", "blue"]
    axes = []
    for loc in locations:
        df = data.xs(loc, level="obs_location").sort_index()
        df.columns.name = None
        fig, ax = plt.subplots()
        if show_raw:
            df.plot(
                ax=ax,
                style=".",
                alpha=0.3,
                markersize=4,
                color=colors,
                markeredgecolor="None",
                legend=False,
            )

        smoothed, gaps = _rolling_mean_with_gaps(df, rolling_window)
        smoothed.plot(ax=ax, linewidth=1.5, color=colors, legend=False)
        for gap_start, gap_end in gaps:
            ax.axvspan(gap_start, gap_end, color="grey", alpha=0.15)

        # The legend shows the rolling means only
        handles: list[Artist] = [
            Line2D([], [], color=c, linewidth=1.5, label=label)
            for c, label in zip(colors, df.columns, strict=False)
        ]
        if gaps:
            handles.append(Patch(facecolor="grey", alpha=0.15, label="no data"))
        ax.legend(handles=handles)

        _set_percentile_ylim(ax, df.to_numpy())

        ax.set(
            title=f"concentration at {loc}", ylabel="concentration", xlabel="Time [UTC]"
        )
        fig.autofmt_xdate()
        axes.append(ax)
    return np.array(axes)


def plot_residuals(
    post: Posterior,
    rolling_window="30D",
    show_raw=True,
    site_of=None,
):
    """
    Plot posterior - observed concentration residuals for all sites.

    Parameters
    ----------
    post : Posterior
        The solved inversion.
    rolling_window : str or int, default '30D'
        Rolling window for smoothed lines.
    show_raw : bool, default True
        Whether to show raw residual points behind the smoothed lines.
    site_of : mapping, optional
        The site of each ``obs_location`` label (see :func:`by_site`); one line per site
        instead of one per label.
    """
    obs = by_site(post.problem.obs.to_series("concentration"), site_of)
    posterior = by_site(post.modeled_obs.to_series("concentration"), site_of)
    residuals = (posterior - obs).dropna()

    locations = residuals.index.get_level_values("obs_location").unique()

    fig, ax = plt.subplots()

    for location in locations:
        loc_resid = residuals.loc[
            location
        ].sort_index()  # a site's receptors share times
        # The next color of the axes' cycle: matplotlib has no public call for it.
        # pyrefly: ignore[missing-attribute]
        color = ax._get_lines.get_next_color()

        if show_raw:
            ax.scatter(
                loc_resid.index,
                loc_resid.values,
                s=4,
                alpha=0.15,
                color=color,
            )

        smoothed, _ = _rolling_mean_with_gaps(loc_resid, rolling_window)

        ax.plot(
            smoothed.index,
            smoothed.values,
            linewidth=1.5,
            color=color,
            label=location,
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.legend()

    _set_percentile_ylim(ax, residuals.to_numpy())

    ax.set(
        title="Concentration Residuals (posterior $-$ observed)",
        ylabel="Residual [ppm]",
        xlabel="Time [UTC]",
    )
    fig.autofmt_xdate()

    return fig, ax


def plot_background_and_bias(post: Posterior, site_of: Mapping | None = None):
    """
    Plot background concentration and bias corrections.

    Parameters
    ----------
    post : Posterior
        The solved inversion: its problem's offset (the background) and, with a bias
        block in the state, the prior and posterior bias.
    site_of : mapping, optional
        The site of each ``obs_location`` label (see :func:`by_site`); one background
        line per site instead of one per label. The bias is already labeled by site.

    Notes
    -----
    - If bias exists, creates two subplots: background and bias
    - If no bias, only plots background
    - Background: automatically detects if all sites share the same regional
      background (plots single line) or have site-specific backgrounds (plots
      separate lines)
    - Bias is shown as prior (initial) and posterior (estimated) values
    - For grouped bias (site/site_group), each group gets its own line
    """
    problem = post.problem
    has_bias = "bias" in problem.prior.space

    # Set up subplots
    n_plots = 2 if has_bias else 1
    fig, axes = plt.subplots(n_plots, 1, figsize=(12, 4 * n_plots))
    if n_plots == 1:
        axes = [axes]

    # Plot background
    if problem.offset is not None:
        bg_data = by_site(problem.offset.to_series("concentration"), site_of)
        if site_of is not None:
            # a site's receptors share times: one value per site and time
            bg_data = bg_data.groupby(level=bg_data.index.names).mean()

        # Get unique sites
        if isinstance(bg_data.index, pd.MultiIndex):
            sites = bg_data.index.get_level_values("obs_location").unique()

            # Check if all sites have identical background values
            site_series = {
                site: bg_data.xs(site, level="obs_location") for site in sites
            }

            # Compare all site series to the first one
            first_site = list(site_series.keys())[0]
            first_series = site_series[first_site]
            all_identical = all(
                site_series[site].equals(first_series) for site in sites
            )

            if all_identical:
                # All sites share the same background - plot just one line
                axes[0].plot(
                    first_series.index,
                    first_series.values,
                    color="blue",
                    linewidth=2,
                    label="Regional Background (all sites)",
                )
            else:
                # Sites have different backgrounds - plot each separately
                for site in sites:
                    site_data = site_series[site]
                    axes[0].plot(
                        site_data.index,
                        site_data.values,
                        label=site,
                        alpha=0.7,
                        linewidth=1.5,
                    )
        else:
            axes[0].plot(
                bg_data.index,
                bg_data.values,
                color="blue",
                linewidth=2,
                label="Regional Background",
            )

        axes[0].set_ylabel("Background [ppm]", fontsize=12)
        axes[0].set_xlabel("Time [UTC]", fontsize=12)
        axes[0].set_title("Background Concentration", fontsize=14, fontweight="bold")
        axes[0].legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        axes[0].grid(True, alpha=0.3)

    # Plot bias if it exists
    if has_bias:
        prior_bias = problem.prior.to_series("bias")
        posterior_bias = post.estimate.to_series("bias")

        # Check if bias has grouping (MultiIndex)
        if isinstance(prior_bias.index, pd.MultiIndex):
            # Grouped bias (site or site_group)
            group_level = prior_bias.index.names[
                1
            ]  # Should be 'obs_location' or 'site_group'
            # The level's name, which is a string here (the stubs say any Hashable).
            # pyrefly: ignore[bad-argument-type]
            groups = prior_bias.index.get_level_values(group_level).unique()

            # Get the default color cycle
            colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

            for i, group in enumerate(groups):
                prior_group = prior_bias.xs(group, level=group_level)
                posterior_group = posterior_bias.xs(group, level=group_level)

                # Use same color for prior and posterior of this group
                color = colors[i % len(colors)]

                # Plot prior as dashed, posterior as solid
                axes[1].plot(
                    prior_group.index,
                    prior_group.values,
                    "--",
                    label=f"{group} (prior)",
                    color=color,
                    alpha=0.6,
                    linewidth=1.5,
                )
                axes[1].plot(
                    posterior_group.index,
                    posterior_group.values,
                    "-",
                    label=f"{group} (posterior)",
                    color=color,
                    linewidth=2,
                )
        else:
            # Time-only bias
            axes[1].plot(
                prior_bias.index,
                prior_bias.values,
                "--",
                label="Prior",
                color="gray",
                alpha=0.6,
                linewidth=1.5,
            )
            axes[1].plot(
                posterior_bias.index,
                posterior_bias.values,
                "-",
                label="Posterior",
                color="red",
                linewidth=2,
            )

        axes[1].axhline(y=0, color="black", linestyle=":", linewidth=1, alpha=0.5)
        axes[1].set_ylabel("Bias [ppm]", fontsize=12)
        axes[1].set_xlabel("Time [UTC]", fontsize=12)
        axes[1].set_title("Bias Correction", fontsize=14, fontweight="bold")
        axes[1].legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig, axes
