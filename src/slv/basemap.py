"""
Salt Lake Valley basemaps.

:class:`SaltLake` makes a cartopy map of the valley and layers features onto it. Every
``add_*`` method returns the map, so calls chain::

    from slv.basemap import SaltLake

    m = (
        SaltLake(tiles="terrain")
        .add_population()
        .add_trax(lines="RG")
        .add_sites(["wbb", "ldf", "hdp"], labels={"wbb": "UOU"})
        .add_mesowest()
        .add_legend()
        .add_locator_map()
        .add_north_arrow()
    )
    m.fig.savefig("slv.png", dpi=300)

The ``load_*`` functions read the layers' data (group data via ``$SLV_SPATIAL_DIR``, slv
user data via ``$SLV_USER_DATA_DIR``) and return lon/lat GeoDataFrames. Their ``bbox`` is
(W, S, E, N) in degrees whatever CRS the file is in; the ``add_*``
methods only plot, so any of them also takes data you pass in.
"""

import os
from typing import Any, TypeVar

import cartopy.crs as ccrs
import cartopy.io.img_tiles as cimgt
import geopandas as gpd
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from cartopy.mpl.geoaxes import GeoAxes
from lair.geo import add_locator_map, bbox2extent
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from shapely import box

from slv import get_data_dir
from slv.domain import MAP_BBOX
from slv.emissions.point_sources import load_point_sources
from slv.meteorology.mesowest import load_station_metadata

PC = ccrs.PlateCarree()

_Tiler = TypeVar("_Tiler", bound=cimgt.GoogleWTS)

#: Colour of each TRAX line, keyed by its ``line`` letter in UTA_TRAX.geojson.
TRAX_COLORS = {"R": "red", "G": "green", "B": "blue", "S": "gray"}

#: Matplotlib marker and color (Okabe-Ito, colorblind-friendly) of each point-source
#: kind, keyed by its ``category`` in the packaged point sources. The CNG and LPG
#: filling stations are in the table but not on the default map.
POINT_SOURCES = {
    "landfill": ("s", "#E69F00"),  # orange
    "refinery": ("^", "#56B4E9"),  # sky blue
    "powerplant": ("D", "#009E73"),  # teal green
    "industrial": ("X", "#F0E442"),  # yellow
    "wastewater": ("+", "#0072B2"),  # blue
    "unknown": ("p", "#D55E00"),  # vermillion
    "cng": ("2", "gray"),  # tri-up
    "lpg": ("1", "black"),  # tri-down, the pair of CNG's tri-up
}

#: Stadia Maps credit, required wherever its tiles are shown.
STADIA_ATTRIBUTION = (
    "© Stadia Maps © Stamen Design © OpenMapTiles © OpenStreetMap contributors"
)


# ----- data -----


def load_population(bbox=MAP_BBOX) -> gpd.GeoDataFrame:
    """
    Block-group population and density (people km⁻², over land area).

    ACS 2022 5-year population (``$SLV_USER_DATA_DIR/census/raw/acs5_2022_utah_bg.csv``)
    joined on GEOID to the 2022 cartographic block groups
    (``$SLV_SPATIAL_DIR/census/block_groups/utah``). Block groups with no land area get a
    NaN density.

    Parameters
    ----------
    bbox : tuple of float
        ``(west, south, east, north)`` of the block groups to read, in degrees.
    """
    shp = (
        get_data_dir("SLV_SPATIAL_DIR")
        / "census/block_groups/utah/cb_2022_49_bg_500k.shp"
    )
    csv = get_data_dir("SLV_USER_DATA_DIR") / "census/raw/acs5_2022_utah_bg.csv"
    bg = gpd.read_file(shp, bbox=gpd.GeoSeries([box(*bbox)], crs="EPSG:4326"))
    pop = pd.read_csv(csv, dtype={"GEOID": str})
    bg = bg.merge(pop[["GEOID", "population"]], on="GEOID", how="left")
    land_km2 = bg["ALAND"].where(bg["ALAND"] > 0) / 1e6
    bg["density_km2"] = bg["population"] / land_km2
    return bg.to_crs("EPSG:4326")


def cached_tiler(tiles: type[_Tiler], **kwargs) -> _Tiler:
    """
    A cartopy tiler that caches its tiles on disk, safe to build in several processes
    at the same moment.

    The tiler is ``tiles(cache=True, **kwargs)``. cartopy checks that the tiler's cache
    folder is missing and then makes it with a plain ``mkdir``. When another process
    makes the folder between the check and the ``mkdir`` (parallel tests, or jobs on
    one node that each draw their first map), the tiler raises ``FileExistsError``.
    The folder exists by then, so a second attempt finds it and makes nothing.

    Parameters
    ----------
    tiles : type
        The tiler class, e.g. ``cartopy.io.img_tiles.GoogleTiles``.
    **kwargs
        Passed to ``tiles``, e.g. ``style="satellite"``.

    Returns
    -------
    cartopy.io.img_tiles.GoogleWTS
        The tiler, an instance of ``tiles``.

    Examples
    --------
    >>> from cartopy.io.img_tiles import GoogleTiles
    >>> tiler = cached_tiler(GoogleTiles, style="satellite")
    """
    try:
        return tiles(cache=True, **kwargs)
    except FileExistsError:
        return tiles(cache=True, **kwargs)


def stadia_tiles(style="stamen_terrain") -> cimgt.StadiaMapsTiles:
    """
    A Stadia Maps tiler (``$STADIA_API_KEY``), cached on disk by cartopy.

    Fetched from tiles.stadiamaps.com when the map is drawn. Their terms ask for
    :data:`STADIA_ATTRIBUTION` on the map, which :class:`SaltLake` adds by default.

    Parameters
    ----------
    style : str
        The Stadia Maps style.

    Returns
    -------
    cartopy.io.img_tiles.StadiaMapsTiles
    """
    key = os.environ.get("STADIA_API_KEY")
    if not key:
        raise ValueError("Set $STADIA_API_KEY to use Stadia Maps tiles.")
    return cached_tiler(cimgt.StadiaMapsTiles, apikey=key, style=style)


# ----- legend -----


class _StackedLines:
    """Legend handle for several lines drawn as one entry (e.g. the TRAX lines)."""

    def __init__(self, colors, linewidth):
        self.colors = list(colors)
        self.linewidth = linewidth


class _StackedLinesHandler(HandlerBase):
    """Draws a :class:`_StackedLines` handle as horizontal lines stacked top to bottom."""

    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        n = len(orig_handle.colors)
        ys = np.linspace(height, 0, n + 2)[1:-1] - ydescent
        return [
            Line2D(
                [-xdescent, width - xdescent],
                [y, y],
                color=color,
                linewidth=orig_handle.linewidth,
                transform=trans,
            )
            for color, y in zip(orig_handle.colors, ys, strict=True)
        ]


def _thousands(x, pos=None):
    return "0" if x == 0 else f"{x / 1000:g}k"


# ----- map -----


class SaltLake:
    """
    A cartopy map of the Salt Lake Valley.

    Parameters
    ----------
    bbox : tuple
        (W, S, E, N) of the map in degrees; defaults to ``slv.domain.MAP_BBOX``.
    ax : cartopy GeoAxes, optional
        Draw on this map axis (e.g. a subplot) instead of a new figure.
    tiles : "terrain", cartopy tiler or None
        Background tiles; "terrain" is Stadia's ``stamen_terrain``
        (:func:`stadia_tiles`). A new figure then uses the tiler's projection.
    zoom : int
        Tile zoom level.
    figsize : tuple
        Size of a new figure.
    attribution : bool
        Credit the tile source in the corner of the map.
    """

    def __init__(
        self,
        bbox=MAP_BBOX,
        ax=None,
        tiles=None,
        zoom=11,
        figsize=(6, 7),
        attribution=True,
    ):
        tiler = stadia_tiles() if tiles == "terrain" else tiles
        if ax is None:
            projection = tiler.crs if tiler is not None else PC
            fig, ax = plt.subplots(
                figsize=figsize, subplot_kw={"projection": projection}
            )
        if not isinstance(ax, GeoAxes):  # set_extent below needs one; say so up front
            raise TypeError(f"ax must be a cartopy GeoAxes, not {type(ax).__name__}")
        self.ax = ax
        self.bbox = tuple(bbox)
        self.extent = bbox2extent(list(bbox))
        self._legend: list[tuple[object, str]] = []

        ax.set_extent(self.extent, crs=PC)
        if tiler is not None:
            ax.add_image(tiler, zoom, zorder=0)
            if attribution and isinstance(tiler, cimgt.StadiaMapsTiles):
                ax.text(
                    0.995,
                    0.003,
                    STADIA_ATTRIBUTION,
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=4,
                    zorder=9,
                    path_effects=[pe.withStroke(linewidth=1.5, foreground="white")],
                )

    @property
    def fig(self):
        """The figure holding the map."""
        return self.ax.figure

    def __repr__(self):
        labels = [label for _, label in self._legend]
        return f"SaltLake(bbox={self.bbox}, legend={labels})"

    def _add_to_legend(self, handle, label):
        if label:
            self._legend.append((handle, label))

    # ----- layers -----

    def add_population(
        self,
        population=None,
        cmap="pink_r",
        vmax=4000,
        min_density=100,
        alpha=0.6,
        colorbar=True,
    ):
        """
        Block-group population density (people km⁻²) with a colorbar panel.

        Parameters
        ----------
        population : GeoDataFrame, optional
            Block groups with their density; default :func:`load_population`.
        cmap : str
            The matplotlib colormap.
        vmax : float
            The density at the top of the color scale [people km⁻²].
        min_density : float
            Block groups below it are left unshaded [people km⁻²].
        alpha : float
            The fill's opacity.
        colorbar : bool
            Draw the colorbar panel.

        Returns
        -------
        SaltLake
            This map, so calls chain.
        """
        gdf = load_population(self.bbox) if population is None else population
        gdf = gdf[gdf["density_km2"] >= min_density]
        gdf.plot(
            ax=self.ax,
            column="density_km2",
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            alpha=alpha,
            edgecolor="none",
            transform=PC,
            zorder=1,
        )
        if colorbar:
            mappable = ScalarMappable(norm=Normalize(0, vmax), cmap=plt.get_cmap(cmap))
            self._colorbar_panel(mappable, "Population km$^{-2}$")
        return self

    def _colorbar_panel(self, mappable, label, bounds=(0.01, 0.01, 0.22, 0.4)):
        """A white panel in the lower-left corner holding a vertical colorbar."""
        panel = self.ax.inset_axes(bounds, zorder=6)
        panel.set_xticks([])
        panel.set_yticks([])
        cax = panel.inset_axes((0.12, 0.05, 0.16, 0.9))
        cbar = self.fig.colorbar(mappable, cax=cax, format=FuncFormatter(_thousands))
        cbar.set_label(label)
        return cbar

    def add_trax(self, lines="RG", trax=None, colors=None, linewidth=5, label="TRAX"):
        """
        TRAX lines by their letters (R, G, B, S), in UTA's line colours.

        Parameters
        ----------
        lines : str
            The letters of the lines to draw.
        trax : GeoDataFrame, optional
            The lines; default :func:`slv.measurements.mobile.network.load_trax_lines`.
        colors : dict, optional
            Line letter to color, over UTA's colors.
        linewidth : float
            The line width [points].
        label : str
            The legend entry.

        Returns
        -------
        SaltLake
            This map, so calls chain.
        """
        if trax is None:
            from slv.measurements.mobile.network import load_trax_lines

            trax = load_trax_lines()
        colors = TRAX_COLORS | (colors or {})
        used = []
        for letter in lines:
            line = trax[trax["line"] == letter]
            if line.empty:
                raise ValueError(f"No TRAX line {letter!r}; have {list(trax['line'])}")
            line.plot(
                ax=self.ax,
                color=colors[letter],
                linewidth=linewidth,
                transform=PC,
                zorder=3,
                capstyle="round",
            )
            used.append(colors[letter])
        self._add_to_legend(_StackedLines(used, linewidth * 0.8), label)
        return self

    def add_points(
        self, points, marker="o", size=60, color="black", label=None, **kwargs
    ):
        """
        Point markers from a GeoDataFrame or a frame with longitude / latitude columns.

        Parameters
        ----------
        points : GeoDataFrame or pd.DataFrame
            Points, or rows with ``longitude`` and ``latitude``.
        marker : str
            The matplotlib marker.
        size : float
            The marker area [points²].
        color : str
            The marker color.
        label : str, optional
            The legend entry.
        **kwargs
            Passed to ``Axes.scatter``.

        Returns
        -------
        SaltLake
            This map, so calls chain.
        """
        if isinstance(points, gpd.GeoDataFrame):
            lon, lat = points.geometry.x, points.geometry.y
        else:
            lon, lat = points["longitude"], points["latitude"]
        self.ax.scatter(
            lon,
            lat,
            s=size,
            marker=marker,
            color=color,
            transform=PC,
            zorder=5,
            **kwargs,
        )
        handle = Line2D(
            [], [], linestyle="none", marker=marker, color=color, markersize=size**0.5
        )
        self._add_to_legend(handle, label)
        return self

    def add_sites(
        self,
        sites,
        site_config=None,
        labels=False,
        label_offset=(10, 10),
        size=250,
        label="stationary",
        color="black",
    ):
        """
        Measurement sites (``site_config`` rows) as open circles.

        A site with no fixed position (a mobile one, whose latitude and longitude are
        NaN in ``site_config``) is not drawn.

        ``labels=True`` writes each site's ID in capitals beside it; a dict maps IDs to
        the text to write instead (e.g. ``{"wbb": "UOU"}``). ``label_offset`` is in
        points from the site, one (x, y) for all or a dict of them by site.

        Parameters
        ----------
        sites : str or list of str
            The site IDs, in any case, like :func:`slv.measurements.load_concentrations`.
        site_config : pd.DataFrame, optional
            The site table; default :func:`slv.measurements.load_site_config`.
        labels : bool or dict
            Write each site's ID, or the text a dict maps it to.
        label_offset : tuple of float or dict
            Where the text goes, in points from the site.
        size : float
            The marker area [points²].
        label : str
            The legend entry.
        color : str
            The circle color.

        Returns
        -------
        SaltLake
            This map, so calls chain.
        """
        if site_config is None:
            from slv.measurements.sites import load_site_config

            site_config = load_site_config()
        sites = [s.lower() for s in ([sites] if isinstance(sites, str) else sites)]
        missing = [s for s in sites if s not in site_config.index]
        if missing:
            raise ValueError(f"Unknown sites {missing}")
        rows = site_config.loc[sites]
        rows = rows[["longitude", "latitude"]].astype(float).dropna()
        self.ax.scatter(
            rows["longitude"],
            rows["latitude"],
            s=size,
            facecolors="none",
            edgecolors=color,
            linewidths=3,
            transform=PC,
            zorder=5,
        )
        handle = Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markerfacecolor="none",
            markeredgecolor=color,
            markeredgewidth=3,
            markersize=size**0.5,
        )
        self._add_to_legend(handle, label)
        if labels:
            names = labels if isinstance(labels, dict) else {}
            offsets = label_offset if isinstance(label_offset, dict) else {}
            for site, (lon, lat) in rows.iterrows():
                self.ax.annotate(
                    names.get(site, str(site).upper()),
                    (lon, lat),
                    xycoords=PC._as_mpl_transform(self.ax),
                    xytext=offsets.get(site, (10, 10) if offsets else label_offset),
                    textcoords="offset points",
                    fontsize=14,
                    fontweight="bold",
                    zorder=7,
                    path_effects=[pe.withStroke(linewidth=3, foreground="white")],
                )
        return self

    def add_point_sources(self, kinds=None, size=80):
        """
        CH4 point sources (:func:`slv.emissions.load_point_sources`), one marker shape
        and legend entry per kind.

        ``kinds`` lists the kinds to draw; it defaults to every kind in
        :data:`POINT_SOURCES` except the CNG and LPG filling stations, which are off
        (as on every inversion flux map): ``kinds=list(POINT_SOURCES)`` draws them.

        Parameters
        ----------
        kinds : list of str, optional
            The kinds to draw, keys of :data:`POINT_SOURCES`.
        size : float
            The marker area [points²].

        Returns
        -------
        SaltLake
            This map, so calls chain.
        """
        if kinds is None:
            kinds = [k for k in POINT_SOURCES if k not in ("cng", "lpg")]
        unknown = [k for k in kinds if k not in POINT_SOURCES]
        if unknown:
            raise ValueError(
                f"Unknown point-source kinds {unknown}; use {list(POINT_SOURCES)}"
            )
        points = load_point_sources()
        for kind in kinds:
            marker, color = POINT_SOURCES[kind]
            self.add_points(
                points[points["category"] == kind],
                marker=marker,
                size=size,
                color=color,
                label=kind.title(),
            )
        return self

    def add_mesowest(self, stations=None, label="MesoWest", **kwargs):
        """
        MesoWest stations as crosses; ``stations`` defaults to the stations slv has
        hourly data for (:func:`slv.meteorology.mesowest.load_station_metadata`).

        Parameters
        ----------
        stations : pd.DataFrame, optional
            Rows with ``longitude`` and ``latitude``.
        label : str
            The legend entry.
        **kwargs
            Passed to :meth:`add_points`.

        Returns
        -------
        SaltLake
            This map, so calls chain.
        """
        gdf = load_station_metadata() if stations is None else stations
        style = {"marker": "x", "size": 60, "linewidths": 2}
        return self.add_points(gdf, label=label, **(style | kwargs))

    # ----- furniture -----

    def add_legend(self, loc="upper left", **kwargs):
        """
        A legend of the layers added so far, in the order they were added.

        Parameters
        ----------
        loc : str
            Where the legend goes, as matplotlib's ``loc``.
        **kwargs
            Passed to ``Axes.legend``.

        Returns
        -------
        SaltLake
            This map, so calls chain.
        """
        handles = [h for h, _ in self._legend]
        labels = [label for _, label in self._legend]
        # Keyword arguments of mixed types. Left to inference, the dict's values are one
        # union, and matplotlib 3.11's stubs check that whole union against `loc`.
        style: dict[str, Any] = {
            "loc": loc,
            "handlelength": 2.5,
            "handleheight": 2,
            "labelspacing": 0.6,
            "handler_map": {_StackedLines: _StackedLinesHandler()},
        }
        # `_StackedLines` is no Artist: `handler_map` draws it, which the stubs' `handles`
        # type does not allow for.
        # pyrefly: ignore[bad-argument-type]
        legend = self.ax.legend(handles, labels, **(style | kwargs))
        legend.set_zorder(8)
        return self

    def add_locator_map(self, **kwargs):
        """
        A locator map of the western US with the map's area marked.

        A thin call of ``lair.geo.add_locator_map`` with this map's axes and extent;
        it takes that function's other arguments by keyword and has its defaults. The
        locator map is an inset of the map's axes (``bounds`` are fractions of them), in the
        upper right corner by default, and shows Natural Earth land, ocean and states
        (cached after the first download). The map's area is outlined; ``fill=True`` fills it.

        Parameters
        ----------
        **kwargs
            ``locator_extent``, ``bounds``, ``locator_crs``, ``color``, ``linewidth``,
            ``zorder``, ``scale`` (Natural Earth ``"10m"``, ``"50m"`` or ``"110m"``) and
            ``fill``, as described for ``lair.geo.add_locator_map``.

        Returns
        -------
        SaltLake
            The map, so calls chain; the locator map's axes are ``self.locator_map``.

        Examples
        --------
        The valley as a filled red box on a coarser, smaller map:

        >>> m = SaltLake().add_locator_map(fill=True, scale="110m")
        """
        self.locator_map = add_locator_map(self.ax, self.extent, PC, **kwargs)
        return self

    def add_north_arrow(self, xy=(0.95, 0.07), fontsize=16):
        """
        A north arrow (▲ N) in axes coordinates.

        Parameters
        ----------
        xy : tuple of float
            Where the arrow goes, in axes coordinates.
        fontsize : float
            The text size.

        Returns
        -------
        SaltLake
            This map, so calls chain.
        """
        x, y = xy
        self.ax.text(
            x,
            y,
            "▲\nN",
            transform=self.ax.transAxes,
            fontsize=fontsize,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=8,
            path_effects=[pe.withStroke(linewidth=3, foreground="white")],
        )
        return self
