"""
The TRAX network and its yards: line geometry, staged points, storage polygons,
shed footprints, and the route-buffer filter used by the GPS merge.

Group-data source: ``UTA_TRAX.geojson`` (the lines) under
``$LINGROUP_DATA_DIR/spatial/transportation/light_rail``. Packaged here: the yard
polygons ``jrrsc.geojson`` and ``mrsc.geojson`` (:data:`storage_locations`) and the
shed footprints ``trax_depots.geojson`` (both data-derived except JRRSC's yard, which
is hand-drawn). Staged points along the lines are cached
under ``$SLV_USER_DATA_DIR/trax``.
"""

from __future__ import annotations

from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

import geopandas as gpd
import pandas as pd
from lair.geo import points_along_line
from shapely import MultiLineString, Point

from slv import get_data_dir
from slv._files import replacing


def group_dir() -> Path:
    """``$LINGROUP_DATA_DIR``, the lin-group data library."""
    return Path(get_data_dir("LINGROUP_DATA_DIR"))


def __getattr__(name: str) -> Path:
    # USER_DIR resolves when first used, not at import, so the package imports without
    # the CHPC data roots set (CI, docs builds); scripts that
    # `from slv.measurements.mobile.network import USER_DIR` keep working.
    if name == "USER_DIR":
        return get_data_dir("SLV_USER_DATA_DIR")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


#: UTM zone 12 N, the metric CRS used for distances and buffers.
UTM12 = "EPSG:32612"

#: Storage yards where the trains sleep, name -> packaged geojson (one polygon each).
#: JRRSC: Jordan River Rail Service Center (trx01/trx02; hand-drawn, copied from the
#: group spatial dir). MRSC: Midvale Rail Service Center (trx03, the old-train yard;
#: hull of trx03 parked positions, 2025 — see :mod:`.location`).
storage_locations = {
    "JRRSC": files("slv.measurements.mobile").joinpath("jrrsc.geojson"),
    "MRSC": files("slv.measurements.mobile").joinpath("mrsc.geojson"),
}


def get_geodf(
    obj: str | Path | gpd.GeoDataFrame | Traversable | bool | None,
) -> gpd.GeoDataFrame | None:
    """
    Resolve a geometry argument: a GeoDataFrame, a path or packaged file to read, or
    ``False`` / ``None`` for no geometry (returns ``None``). ``True`` raises.

    Parameters
    ----------
    obj : str, pathlib.Path, gpd.GeoDataFrame, bool or None
        The geometry: a GeoDataFrame, a path or a packaged file (anything with ``open``) to
        read, or ``False`` or ``None`` for none. ``True`` raises ``ValueError``.
    """
    if isinstance(obj, gpd.GeoDataFrame):
        return obj
    elif isinstance(obj, (str, Path)):
        return gpd.read_file(obj)
    elif obj is False or obj is None:
        return None
    elif hasattr(obj, "open"):  # importlib.resources Traversable (packaged file)
        with obj.open("r") as f:
            return gpd.read_file(f)
    elif obj is True:
        raise ValueError(
            "Boolean value True is not a valid geodataframe input. Please provide a file path, GeoDataFrame, or set to False/None."
        )
    else:
        raise ValueError(f"Unsupported type for geodataframe: {type(obj)}")


def load_trax_lines(meters=False) -> gpd.GeoDataFrame:
    """
    The TRAX lines (``UTA_TRAX.geojson`` under ``$LINGROUP_DATA_DIR``), one row per
    line with its letter in ``line``. ``meters=True`` returns them in UTM 12N.

    Parameters
    ----------
    meters : bool
        Return UTM 12N coordinates instead of lon/lat.
    """
    lines = gpd.read_file(
        group_dir() / "spatial/transportation/light_rail/UTA_TRAX.geojson"
    )
    if meters:
        # Convert to UTM zone 12 for meter units
        lines = lines.to_crs(UTM12)
    return lines


def load_trax_points(
    spacing=2000, meters=False, resolution_factor=None
) -> gpd.GeoDataFrame:
    """
    Points every ``spacing`` m along the TRAX lines, with the lines they serve.

    Cached at ``$SLV_USER_DATA_DIR/trax/points_{spacing}m.geojson`` (``..._rf{factor}``
    when ``resolution_factor`` is given, so each setting has its own file); built from
    :func:`load_trax_lines` on first use. Shared track yields one set of points, and
    ``lines`` holds the sorted letters of every line within ``spacing / 2``
    (e.g. ``"BGR"``). Coordinates are whole metres in UTM 12N with ``meters=True``,
    else lon/lat rounded to 5 decimals.

    Parameters
    ----------
    spacing : int
        Distance between the points [m].
    meters : bool
        Return UTM 12N coordinates instead of lon/lat.
    resolution_factor : int, optional
        Passed to :func:`lair.geo.points_along_line`; each value has its own cache file.
    """
    rf = "" if resolution_factor is None else f"_rf{resolution_factor}"
    points_geojson = (
        get_data_dir("SLV_USER_DATA_DIR") / f"trax/points_{spacing}m{rf}.geojson"
    )

    if points_geojson.exists():
        print(f"Loading cached TRAX points from {points_geojson}")
        points_df = gpd.read_file(points_geojson)
    else:
        print(f"Generating TRAX points with {spacing}m spacing...")
        # Generate points along TRAX lines at specified spacing
        lines = load_trax_lines(meters=True)
        points = points_along_line(
            MultiLineString(list(lines.geometry)),
            spacing=spacing,
            resolution_factor=resolution_factor,
        )
        # Round UTM coordinates to whole meters
        points = [Point(round(p.x), round(p.y)) for p in points]
        points_df = gpd.GeoDataFrame(geometry=points, crs=UTM12)

        # Determine which TRAX lines pass through each buffered point
        buffered = points_df.copy()
        buffered.geometry = points_df.buffer(spacing / 2)
        joined = gpd.sjoin(
            buffered, lines[["line", "geometry"]], how="left", predicate="intersects"
        )
        points_df["lines"] = joined.groupby(joined.index)["line"].apply(
            lambda x: "".join(sorted(x))
        )
        points_geojson.parent.mkdir(parents=True, exist_ok=True)
        with replacing(points_geojson) as tmp:
            points_df.to_file(tmp, driver="GeoJSON", index=False)

    if meters:
        return points_df
    else:
        points_df = points_df.to_crs("EPSG:4326")
        points_df.geometry = gpd.points_from_xy(
            # Round lat/lon to 5 decimal places (~1 meter) to avoid excessive precision in GeoJSON
            points_df.geometry.x.round(5),
            points_df.geometry.y.round(5),
        )
        return points_df


def filter_near_routes(
    gps: gpd.GeoDataFrame, routes: gpd.GeoDataFrame, buffer: float
) -> gpd.GeoDataFrame:
    """
    Keep GPS points within ``buffer`` (in ``routes``' CRS units) of any route.

    The per-line buffers are dissolved into one geometry first: where lines share
    track (the red/blue/green downtown trunk) a point falls inside several buffers and
    a plain ``sjoin`` duplicated it — the old builder more than doubled rows there.

    Parameters
    ----------
    gps : gpd.GeoDataFrame
        The GPS points.
    routes : gpd.GeoDataFrame
        The route lines.
    buffer : float
        The distance a point may be from a route, in the units of ``routes``' CRS.
    """
    routes_buff = gpd.GeoDataFrame(
        geometry=[routes.buffer(buffer).union_all()], crs=routes.crs
    )
    # The stubs do not take a CRS that is None, which a GeoDataFrame without one has;
    # `gps` has one.
    # pyrefly: ignore[bad-argument-type]
    routes_buff = routes_buff.to_crs(gps.crs)
    return gpd.sjoin(gps, routes_buff, how="inner", predicate="within").drop(
        columns=["index_right"]
    )


def load_depot_footprint(meters: bool = False) -> gpd.GeoDataFrame:
    """
    Packaged shed footprints at the service centers (``trax_depots.geojson``).

    One feature per yard (``name``: JRRSC, MRSC). Data-derived: the 5–95 % box of the
    per-minute median positions of degraded fixes (trx01 at JRRSC, trx03 at MRSC,
    Jan–Aug 2025), padded 15 m. Roughly 120 × 180 m and 220 × 230 m.

    Parameters
    ----------
    meters : bool
        Return UTM 12N coordinates instead of lon/lat.
    """
    with (
        files("slv.measurements.mobile").joinpath("trax_depots.geojson").open("r") as f
    ):
        gdf = gpd.read_file(f)
    return gdf.to_crs(UTM12) if meters else gdf


def load_storage_polygons(meters: bool = False) -> gpd.GeoDataFrame:
    """
    All storage yards in :data:`storage_locations`, one row each with a ``name``.

    Parameters
    ----------
    meters : bool
        Return UTM 12N coordinates instead of lon/lat.
    """
    rows = []
    for name, src in storage_locations.items():
        polygons = get_geodf(src)
        assert polygons is not None  # `src` is a packaged file, not "no geometry"
        g = polygons.to_crs(UTM12)
        rows.append(
            gpd.GeoDataFrame(
                {"name": [name]}, geometry=[g.geometry.union_all()], crs=UTM12
            )
        )
    # pandas' stubs type the concatenation of GeoDataFrames as a DataFrame.
    # pyrefly: ignore[bad-assignment]
    gdf: gpd.GeoDataFrame = pd.concat(rows, ignore_index=True)
    return gdf if meters else gdf.to_crs("EPSG:4326")
