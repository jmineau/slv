"""
Plots of an SLV inversion: the domain, inputs, fluxes, domain totals and error
diagnostics. The plots of a solved inversion take its :class:`~fips.Posterior`.
"""

from collections.abc import Hashable, Mapping
from typing import Any, TypeVar

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from fips import Covariance, Posterior
from lair.geo import PC, add_latlon_ticks
from matplotlib.markers import MarkerStyle

from slv.emissions.point_sources import plot_point_sources


def plot_sites(ax, sites, site_config, color="black"):
    """
    Mark ``sites`` on a map axes: circles for stationary, triangles for mobile
    (``site_config["type"]``). Returns one legend handle and label per kind.
    """
    # Plot all mobile and stationary sites, but only return one handle/label for each type
    mobile_marker = "^"
    stationary_marker = "o"
    mobile_sites = []
    stationary_sites = []
    for site in sites:
        is_mobile = False
        if "type" in site_config.columns:
            is_mobile = site_config.at[site, "type"].lower() == "mobile"
        elif "mobile" in site.lower():
            is_mobile = True
        if is_mobile:
            mobile_sites.append(site)
        else:
            stationary_sites.append(site)
    handles = []
    labels = []
    # Plot stationary sites
    if stationary_sites:
        h_stat = ax.scatter(
            site_config.loc[stationary_sites, "longitude"],
            site_config.loc[stationary_sites, "latitude"],
            transform=PC,
            label="Stationary Site",
            c=color,
            marker=stationary_marker,
            s=100,
            edgecolor="white",
            linewidth=1.5,
            zorder=10,
        )
        handles.append(h_stat)
        labels.append("Stationary Site")
    # Plot mobile sites
    if mobile_sites:
        h_mob = ax.scatter(
            site_config.loc[mobile_sites, "longitude"],
            site_config.loc[mobile_sites, "latitude"],
            transform=PC,
            label="Mobile Site",
            c=color,
            marker=mobile_marker,
            s=120,
            edgecolor="white",
            linewidth=1.5,
            zorder=10,
        )
        handles.append(h_mob)
        labels.append("Mobile Site")
    return handles, labels


def plot_grid(
    grid,
    extent,
    tiler,
    zoom,
    add_sites=True,
    sites=None,
    site_config=None,
    site_color="black",
    add_point_sources=None,
    subplot_kwargs: dict[str, Any] | None = None,
):
    """
    Map the state grid's cells over tiles, with the sites and CH4 point sources.

    ``add_point_sources`` maps point-source kind to colour (default: every kind, in the
    Okabe-Ito palette); a falsy value leaves them off. Returns ``(fig, ax)``.
    """
    if add_point_sources is None:
        # Okabe-Ito colorblind-friendly palette
        add_point_sources = {
            "landfill": "#E69F00",  # orange
            "refinery": "#56B4E9",  # sky blue
            "powerplant": "#009E73",  # teal green
            "industrial": "#F0E442",  # yellow
            "wastewater": "#0072B2",  # blue
            "unknown": "#D55E00",  # vermillion
        }
    if subplot_kwargs is None:
        subplot_kwargs = {"figsize": (6, 6)}

    fig, ax = plt.subplots(subplot_kw={"projection": tiler.crs}, **subplot_kwargs)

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

    # --- Plot point sources and collect legend handles ---
    ps_handles = []
    ps_labels = []
    if add_point_sources:
        from slv.emissions.point_sources import markers as ps_markers

        for ps_type, color in add_point_sources.items():
            # Plot one dummy for legend; line markers ("+", "1") have no edge
            marker = ps_markers.get(ps_type, "o")
            h = ax.scatter(
                [],
                [],
                c=color,
                marker=marker,
                s=80,
                label=ps_type.title(),
                edgecolor="k" if MarkerStyle(marker).is_filled() else None,
                linewidth=0.8,
            )
            ps_handles.append(h)
            ps_labels.append(ps_type.title())
            plot_point_sources(ax=ax, kind=ps_type, color=color)

    # --- Plot sites and collect handles ---
    site_handles, site_labels = [], []
    if add_sites and sites is not None and site_config is not None:
        site_handles, site_labels = plot_sites(
            ax, sites=sites, site_config=site_config, color=site_color
        )

    add_latlon_ticks(ax, extent, x_rotation=45)

    # Clean up axis and title labels
    ax.set_title("SLV Inversion Domain and Sites", fontsize=14, fontweight="bold")
    ax.set(xlabel=None, ylabel=None)

    # --- Build visually grouped legend ---
    import matplotlib.patches as mpatches

    grouped_handles = []
    grouped_labels = []
    # Section header: Sites
    if site_handles:
        sites_header = mpatches.Patch(facecolor="none", edgecolor="none", label="Sites")
        grouped_handles.append(sites_header)
        grouped_labels.append("Sites")
        grouped_handles.extend(site_handles)
        grouped_labels.extend(site_labels)
    # Section header: Point Sources
    if ps_handles:
        ps_header = mpatches.Patch(
            facecolor="none", edgecolor="none", label="Point Sources"
        )
        grouped_handles.append(ps_header)
        grouped_labels.append("Point Sources")
        grouped_handles.extend(ps_handles)
        grouped_labels.extend(ps_labels)

    # Use fontweight for section headers
    def _legend_text_props(label):
        if label in ("Sites", "Point Sources"):
            return {"weight": "bold"}
        return {}

    leg = ax.legend(
        grouped_handles,
        grouped_labels,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        fontsize=9,
        frameon=True,
        fancybox=True,
        borderpad=0.8,
        handletextpad=0.8,
        borderaxespad=0.8,
        labelspacing=0.8,
        prop={"weight": "normal"},
    )
    # Bold section headers
    for text in leg.get_texts():
        if text.get_text() in ("Sites", "Point Sources"):
            text.set_fontweight("bold")
    fig.tight_layout(rect=(0, 0, 0.85, 1))
    return fig, ax


def plot_concentrations(obs):
    """
    Time series of the obs (a Series indexed by ``obs_location`` and ``obs_time``),
    one line per location. Returns ``(fig, ax)``.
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
    subplot_kwargs: dict[str, Any] | None = None,
):
    """
    Map the time-mean of a flux field (umol/m2/s, with a ``time`` dim) over tiles.
    Returns ``(fig, ax)``.
    """
    if subplot_kwargs is None:
        subplot_kwargs = {"figsize": (6, 6)}
    fig, ax = plt.subplots(subplot_kw={"projection": tiler.crs}, **subplot_kwargs)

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
    """Shade removed (unconstrained) cells with cross-hatching."""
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
    site_color="black",
    add_point_sources=None,
    subplot_kwargs: dict[str, Any] | None = None,
):
    """
    Map the time-mean of a flux field with the cells outside the state shaded.

    ``title`` names the field, ``cmap`` colors it; the cells in ``all_cells`` but not
    in ``retained_cells`` are hatched (:func:`shade_removed_cells`). ``report`` draws
    the full prior (``"Reds"``) and the posterior filled in with the prior where the
    state was filtered (``"coolwarm"``).
    """
    if subplot_kwargs is None:
        subplot_kwargs = {"figsize": (6, 6)}
    fig, ax = plt.subplots(subplot_kw={"projection": tiler.crs}, **subplot_kwargs)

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

    if add_point_sources is None:
        add_point_sources = {"landfill": "yellow", "refinery": "cyan"}
    if add_point_sources:
        for ps_type, color in add_point_sources.items():
            plot_point_sources(ax=ax, kind=ps_type, color=color)
    if add_sites and sites is not None and site_config is not None:
        plot_sites(ax, sites=sites, site_config=site_config, color=site_color)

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
        ax_res.set(title="Residual", xlabel=None, ylabel=None)
    return fig, axes


def plot_fluxes(
    post: Posterior,
    tiler,
    zoom,
    add_sites=True,
    sites=None,
    site_config=None,
    site_color="black",
    add_point_sources=None,
):
    """
    The prior / posterior flux maps (:func:`plot_flux_maps`), with sites and point
    sources (default: landfills and refineries) added to every panel.
    """
    fig, axes = plot_flux_maps(post, tiler=tiler, tiler_zoom=zoom)

    if add_point_sources is None:
        add_point_sources = {
            "landfill": "yellow",
            "refinery": "cyan",
        }

    for ax in axes:
        if add_point_sources:
            for ps_type, color in add_point_sources.items():
                plot_point_sources(ax=ax, kind=ps_type, color=color)
        if add_sites and sites is not None and site_config is not None:
            plot_sites(ax, sites=sites, site_config=site_config, color=site_color)


def plot_fluxes_by_timestep(
    post: Posterior,
    extent,
    tiler,
    zoom,
    add_sites=True,
    sites=None,
    site_config=None,
    site_color="black",
    add_point_sources=None,
):
    """
    One posterior flux map per flux time (8 per row). Returns the xarray
    ``FacetGrid``.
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
        if add_point_sources:
            for ps_type, color in add_point_sources.items():
                plot_point_sources(ax=ax, kind=ps_type, color=color)
        if add_sites and sites is not None and site_config is not None:
            plot_sites(ax, sites=sites, site_config=site_config, color=site_color)

    return facet


def plot_removed_contribution(removed_contribution, background):
    """Plot the concentration contribution from unconstrained cells vs background."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    times = background.index.get_level_values("obs_time")

    axes[0].plot(times, background.values, color="C0")
    axes[0].set(ylabel="Background [ppm]", title="Background Concentration")

    axes[1].plot(times, removed_contribution.values, color="C1")
    axes[1].set(
        ylabel="Contribution [ppm]",
        title="Unconstrained Cells' Contribution",
        xlabel="Time",
    )

    fig.suptitle("Constant Term Components", fontsize=14, fontweight="bold")
    fig.tight_layout()

    return fig, axes


def plot_total_fluxes_over_time(*total_fluxes: pd.Series, units: str | None = None):
    """
    Domain-total emissions over time; ``units`` labels the y axis (e.g. "Gg per MS
    interval", as from :func:`~slv.inversion.report.calculate_total_flux`).
    """
    fig, ax = plt.subplots()

    for flux in total_fluxes:
        flux.plot(ax=ax, label=flux.name)

    ax.set(
        title="Total Emissions for Inversion Domain",
        xlabel="Time",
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
        :func:`~slv.inversion.pipelines.obs_sites` gives it). None leaves ``obj`` as is.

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
    import seaborn as sns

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
    sns.boxplot(
        data=plot_data,
        x="obs_location",
        y="ratio",
        ax=ax2,
        showfliers=False,
        hue="obs_location",
        palette="Set2",
        legend=False,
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
    ax3.set_xlabel("Time")
    ax3.set_title("Desroziers Ratio Over Time", fontweight="bold")
    ax3.legend(title="Site")
    ax3.grid(True, alpha=0.3)
    fig.autofmt_xdate()

    plt.tight_layout()

    return fig, (ax1, ax2, ax3)


def plot_obs(
    post: Posterior,
    location: Hashable | list | None = None,
    location_level: str = "obs_location",
    site_of: Mapping | None = None,
    rolling_window: str | int = "30D",
    gap_threshold: str = "7D",
    show_raw: bool = True,
) -> np.ndarray:
    """
    Plot the obs against what the prior and the posterior model, one figure per location.

    Three series over time: the observed concentrations, the posterior's modeled ones
    (``post.modeled_obs``) and the prior's (``problem.predict(problem.prior)``), each as
    points and as a rolling mean. A gap in a location's times longer than
    ``gap_threshold`` is shaded, and the rolling means break there.

    Parameters
    ----------
    post : Posterior
        The solved inversion.
    location : label or list of labels, optional
        The location (or locations) to plot. By default, every location.
    location_level : str, default 'obs_location'
        The level of the obs' labels that holds the locations.
    site_of : mapping, optional
        The site of each ``obs_location`` label (see :func:`~slv.inversion.viz.by_site`);
        with it the locations are sites, one figure per site instead of one per
        receptor. Needs ``location_level`` ``'obs_location'``.
    rolling_window : str or int, default '30D'
        The window of the rolling means, as ``DataFrame.rolling`` takes it.
    gap_threshold : str, default '7D'
        The shortest gap between two times that is shaded as missing data.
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
        locations = list(data.index.get_level_values(location_level).unique())
    elif isinstance(location, list):
        locations = location
    else:
        locations = [location]

    colors = ["black", "red", "blue"]
    gap = pd.Timedelta(gap_threshold)
    axes = []
    for loc in locations:
        df = data.xs(loc, level=location_level).sort_index()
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

        # The gaps in the times; the rolling means are NaN from the middle of each gap
        # to its end, which breaks the lines
        times = df.index
        gap_ends = times[times.to_series().diff() > gap]
        smoothed = df.rolling(window=rolling_window, center=True, min_periods=1).mean()
        for gap_end in gap_ends:
            gap_start = times[times < gap_end][-1]
            smoothed.loc[gap_start + (gap_end - gap_start) / 2 : gap_end] = np.nan
        smoothed.plot(ax=ax, linewidth=1.5, color=colors, legend=False)
        for gap_end in gap_ends:
            gap_start = times[times < gap_end][-1]
            ax.axvspan(gap_start, gap_end, color="grey", alpha=0.15)

        # The legend shows the rolling means only
        handles: list[Artist] = [
            Line2D([], [], color=c, linewidth=1.5, label=label)
            for c, label in zip(colors, df.columns, strict=False)
        ]
        if len(gap_ends) > 0:
            handles.append(Patch(facecolor="grey", alpha=0.15, label="no data"))
        ax.legend(handles=handles)

        # y-limits from the 1st and 99th percentiles, so outliers do not flatten the rest
        values = df.to_numpy().ravel()
        values = values[~np.isnan(values)]
        if len(values) > 0:
            p01, p99 = np.percentile(values, [1, 99])
            margin = (p99 - p01) * 0.1
            ax.set_ylim(p01 - margin, p99 + margin)

        ax.set(title=f"concentration at {loc}", ylabel="concentration", xlabel="time")
        fig.autofmt_xdate()
        axes.append(ax)
    return np.array(axes)


def plot_residuals(
    post: Posterior,
    rolling_window="30D",
    gap_threshold="7D",
    show_raw=True,
    location_dim="obs_location",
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
    gap_threshold : str, default '7D'
        Minimum gap duration to highlight as missing data.
    show_raw : bool, default True
        Whether to show raw residual points behind the smoothed lines.
    location_dim : str, default 'obs_location'
        Name of the location dimension in the data.
    site_of : mapping, optional
        The site of each ``obs_location`` label (see :func:`by_site`); one line per site
        instead of one per label.
    """
    obs = by_site(post.problem.obs.to_series("concentration"), site_of)
    posterior = by_site(post.modeled_obs.to_series("concentration"), site_of)
    residuals = (posterior - obs).dropna()

    locations = residuals.index.get_level_values(location_dim).unique()
    gap_td = pd.Timedelta(gap_threshold)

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

        # Detect gaps
        times = loc_resid.index.sort_values()
        diffs = times.to_series().diff()
        gap_starts = times[diffs > gap_td]

        # Smoothed line with gaps broken
        smoothed = loc_resid.rolling(
            window=rolling_window, center=True, min_periods=1
        ).mean()
        for gap_start in gap_starts:
            gap_begin = times[times < gap_start][-1]
            mid = gap_begin + (gap_start - gap_begin) / 2
            smoothed.loc[mid:gap_start] = np.nan

        ax.plot(
            smoothed.index,
            smoothed.values,
            linewidth=1.5,
            color=color,
            label=location,
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.legend()

    # Percentile-based y-limits
    all_vals = residuals.to_numpy(dtype=float)
    all_vals = all_vals[~np.isnan(all_vals)]
    if len(all_vals) > 0:
        p01, p99 = np.percentile(all_vals, [1, 99])
        margin = (p99 - p01) * 0.1
        ax.set_ylim(p01 - margin, p99 + margin)

    ax.set(
        title="Concentration Residuals (posterior $-$ observed)",
        ylabel="Residual [ppm]",
        xlabel="Time",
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
        axes[0].set_xlabel("Time", fontsize=12)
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
        axes[1].set_xlabel("Time", fontsize=12)
        axes[1].set_title("Bias Correction", fontsize=14, fontweight="bold")
        axes[1].legend(bbox_to_anchor=(1.05, 1), loc="upper left")
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig, axes
