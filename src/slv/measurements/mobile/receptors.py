"""
STILT receptors for the TRAX record: one multipoint release per 2-km segment crossing.

An inversion of TRAX obs samples the TRAX CH4 at the staged 2-km network points
(:func:`~slv.measurements.mobile.network.load_trax_points`). Each staged point owns a
*segment*: the 50-m network points nearest to it. Both point sets are generated the same
way, ``lair.geo.points_along_line`` on the UTA line network (:func:`~.load_trax_points`), so
shared track is one row of points (:func:`load_trax_network_points`); a crossing on one
line releases only from that line's points of the segment (:func:`release_points`).
Every time the train crosses a segment
(:func:`find_segment_crossings`) it gets one PYSTILT ``MultiPointRelease`` that releases
particles from all of the segment's 50-m points at the median crossing time
(:func:`build_trax_releases`). PYSTILT spreads ``numpar`` evenly over the release points
and writes their mean footprint, so the 50-m footprints come out already aggregated to
the 2-km point. The CH4 value that pairs with a receptor is the mean over the same 50-m
points during the crossing (i.e. the transect-matrix row averaged over the segment).

Segment membership is fixed by geometry alone: it does not depend on the inlet lag or on
which periods pass calibration QC, so receptors can be built (and run) before those
decisions are final; QC later selects which crossings enter the inversion. Crossings are
found from the GPS fixes of :func:`~.load_trax_fixes` with ``location="outdoor"`` (the
outdoor rows of ``obs.parquet``), so periods with no LGR data get no receptors.

**Dwells.** Half the record is not a traverse at all: the train sits outdoors at a line
terminus between runs or parked on a yard track, which is 39 % of the CH4 rows at the yards
plus 31 % of the crossing time at the termini. Sitting still at a known outdoor position is
a stationary measurement, so :func:`find_dwells` picks those periods out (the train stays
within ``radius`` for at least ``min_duration``) and :func:`build_dwell_releases` turns each
hour of one into a single :class:`~stilt.PointRelease` at the dwell's median position.
Indoor shed air is excluded upstream by loading fixes with ``location="outdoor"``.

Both builders release **when the air was sampled** -- a crossing at its median fix time, a
dwell hour at the median fix time inside that hour -- rather than on the hour, and both
accept an ``hours`` window (local time) so a project can start with the afternoon and add
the rest later without rebuilding what it already has.
"""

from __future__ import annotations

from collections.abc import Sequence

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from lair.clock import to_naive_utc
from pyproj import Transformer
from scipy.spatial import KDTree

from slv import get_data_dir
from slv._files import replacing
from slv._time import local_time
from slv.domain import UTC_OFFSET
from slv.measurements.mobile.gps import sort_by_time
from slv.measurements.mobile.network import (
    UTM12,
    load_trax_lines,
    load_trax_points,
)

#: Letters of the TRAX lines as :func:`~.load_trax_points` tags them (bit i of a line mask).
LINE_LETTERS = "RGBS"
#: Column order of a PYSTILT releases CSV (``group`` groups rows into one receptor).
RELEASE_COLUMNS = [
    "group",
    "time",
    "longitude",
    "latitude",
    "altitude",
    "altitude_ref",
]
_DWELL_COLUMNS = [
    "dwell",
    "t_start",
    "t_end",
    "longitude",
    "latitude",
    "n_minutes",
    "n_fix",
    "spread_m",
]

_TO_UTM = Transformer.from_crs("EPSG:4326", UTM12, always_xy=True)
_TO_LONLAT = Transformer.from_crs(UTM12, "EPSG:4326", always_xy=True)


def _in_utm12(points: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    ``points`` in :data:`~slv.measurements.mobile.network.UTM12` (metres), as the KDTree
    searches and the lon/lat transform below need; unchanged if it already is.

    A frame with no CRS is refused: its coordinates could be either, and a wrong guess
    gives no error, only no matches or receptors near the equator.
    """
    if points.crs is None:
        raise ValueError(
            "points has no CRS: set one (points.set_crs('EPSG:4326') for lon/lat, "
            f"{UTM12!r} for meters) or get the points from load_trax_network_points()."
        )
    return points if points.crs == UTM12 else points.to_crs(UTM12)


def load_trax_network_points(
    spacing: int = 50,
    meters: bool = False,
    rebuild: bool = False,
) -> gpd.GeoDataFrame:
    """
    The 50-m network points with their 2-km segment membership.

    Both point sets come from :func:`~.load_trax_points` (``lair.geo.points_along_line`` on
    the UTA line network, so shared track is one row of points and every pair is at least
    ``spacing`` apart; each point is tagged with the letters of the lines within
    ``spacing/2`` of it). Columns: ``point`` (stable integer id), ``lines`` (e.g. ``"BGR"``
    on the downtown trunk), ``segment`` (index of the nearest staged 2-km point),
    ``segment_dist_m``, and ``s_R``/``s_G``/``s_B``/``s_S`` — distance along each line the
    point sits on (metres from that line's start, NaN off it), which is what makes
    "how much of the segment did this crossing cover" measurable along the track instead
    of as a straight line (:func:`find_segment_crossings`). Cached as ``$SLV_USER_DATA_DIR/trax/points_<spacing>m_network.geojson``
    (UTM 12 N); returned in lon/lat unless ``meters=True``. Generating the 50-m points the
    first time takes ~1 h (pure-Python graph walk over a 5-m graph of the network; 1,397
    points, 2026-09-17) — do it on a compute node; afterwards ``load_trax_points`` reads its
    own cache in seconds.

    Parameters
    ----------
    spacing : int
        Distance between the network points [m].
    meters : bool
        Return UTM 12 N coordinates instead of lon/lat.
    rebuild : bool
        Build the points and overwrite the cache even when it exists.

    Returns
    -------
    GeoDataFrame
    """
    cache = (
        get_data_dir("SLV_USER_DATA_DIR")
        / "trax"
        / f"points_{spacing}m_network.geojson"
    )
    if cache.exists() and not rebuild:
        pts = gpd.read_file(cache)
    else:
        fine = load_trax_points(spacing, meters=True)
        segs = load_trax_points(2000, meters=True)
        xy = np.c_[fine.geometry.x, fine.geometry.y]
        d, seg = KDTree(np.c_[segs.geometry.x, segs.geometry.y]).query(xy)
        pts = gpd.GeoDataFrame(
            {
                "point": np.arange(len(fine)),
                "lines": fine["lines"].fillna("").astype(str).values,
                "segment": seg.astype(int),
                "segment_dist_m": np.round(d, 1),
            },
            geometry=fine.geometry.values,
            crs=fine.crs,
        )
        for letter, geom in _line_geometries().items():
            on = pts["lines"].str.contains(letter).to_numpy()
            along = np.full(len(pts), np.nan)
            if on.any():
                along[on] = shapely.line_locate_point(geom, pts.geometry.values[on])
            pts[f"s_{letter}"] = np.round(along, 1)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with replacing(cache) as tmp:
            pts.to_file(tmp, driver="GeoJSON", index=False)
    pts = pts.to_crs(UTM12) if pts.crs != UTM12 else pts
    return pts if meters else pts.to_crs("EPSG:4326")


def _line_geometries() -> dict[str, shapely.Geometry]:
    """UTA route geometry per line letter, in :data:`UTM12` (metres)."""
    lines = load_trax_lines().to_crs(UTM12)
    return dict(zip(lines["line"].astype(str).str.upper(), lines.geometry, strict=True))


def _posix_seconds(times) -> np.ndarray:
    t = to_naive_utc(times)
    return t.values.astype("datetime64[s]").astype("int64")


def find_segment_crossings(
    fixes: pd.DataFrame,
    points: gpd.GeoDataFrame | None = None,
    max_gap: str | pd.Timedelta = "10min",
    max_point_dist: float = 60.0,
    dwells: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Split the GPS record into crossings of the 2-km segments.

    Each fix is snapped to the nearest 50-m network point (dropped if farther than
    ``max_point_dist`` m) and inherits its segment; a crossing is a run of consecutive
    fixes on one segment with no gap longer than ``max_gap``. One row per crossing:

    ``crossing``, ``segment``, ``lines`` (letters common to every point hit — the line the
    train was on, in ``LINE_LETTERS`` order; ``"RGB"`` when only shared trunk points were
    hit), ``t_start``, ``t_end``,
    ``t_median``, ``n_fix``, ``n_points`` (distinct 50-m points hit), ``n_segment_points``
    (points the segment has on that line), ``span_m``, ``segment_extent_m`` and
    ``coverage``.

    ``span_m`` is measured **along the route** (the ``s_<line>`` coordinate of the points
    hit, from :func:`load_trax_network_points`), not as a straight line from the first fix:
    on a bent segment a full traverse can be 2.6 km of rail but only 1.8 km of chord, so a
    chord would make the same coverage look different on straight and bent segments.
    ``segment_extent_m`` is the along-route length of the release geometry
    (:func:`release_points`) and ``coverage = span_m / segment_extent_m`` is the fraction of
    it the train actually drove.

    ``points`` may be in any CRS (``load_trax_network_points()`` gives lon/lat,
    ``meters=True`` gives UTM 12 N); one with no CRS raises ``ValueError``. The default is
    ``load_trax_network_points(meters=True)``.

    Parameters
    ----------
    fixes : pd.DataFrame
        GPS fixes with ``Time_UTC``, ``Longitude_deg`` and ``Latitude_deg``
        (:func:`~.load_trax_fixes`).
    points : GeoDataFrame, optional
        The network points.
    max_gap : str or Timedelta
        A crossing ends at a longer gap between fixes.
    max_point_dist : float
        Snap radius to a network point [m].
    dwells : pd.DataFrame, optional
        :func:`find_dwells`: the fixes inside a dwell, ``t_start <= Time_UTC < t_end``,
        are left out, so a parked train is a dwell receptor and not also a pass.

    Returns
    -------
    pd.DataFrame
        One row per crossing.
    """
    points = load_trax_network_points(meters=True) if points is None else points
    points = _in_utm12(points)
    letters = [c for c in LINE_LETTERS if f"s_{c}" in points.columns]
    if not letters:
        raise ValueError(
            "points must carry along-route coordinates (s_R/s_G/...); rebuild them with "
            "load_trax_network_points(rebuild=True)."
        )
    fixes = sort_by_time(fixes)
    if dwells is not None and len(dwells):
        # find_dwells' dwells are disjoint and in time order: the last one starting at or
        # before a fix is the only one it can be inside
        t = to_naive_utc(fixes["Time_UTC"]).values.astype("datetime64[ns]")
        start = dwells["t_start"].to_numpy().astype("datetime64[ns]")
        end = dwells["t_end"].to_numpy().astype("datetime64[ns]")
        i = np.searchsorted(start, t, side="right") - 1
        fixes = fixes[~((i >= 0) & (t < end[np.maximum(i, 0)]))]
    x, y = _TO_UTM.transform(fixes.Longitude_deg.values, fixes.Latitude_deg.values)
    d, ip = KDTree(np.c_[points.geometry.x, points.geometry.y]).query(np.c_[x, y])
    ok = d <= max_point_dist
    ip = ip[ok]
    ts = _posix_seconds(fixes.Time_UTC.values[ok])
    seg = points["segment"].values[ip]
    pt = points["point"].values[ip]
    point_masks = _line_masks(points["lines"].values)
    mask = point_masks[ip]
    gap_s = pd.Timedelta(max_gap).total_seconds()
    new = np.ones(len(ts), bool)
    new[1:] = (np.diff(ts) > gap_s) | (np.diff(seg) != 0)
    starts = np.flatnonzero(new)
    # lines common to every point hit in a crossing: bitwise AND over each run of fixes
    common = np.bitwise_and.reduceat(mask, starts) if len(ts) else np.zeros(0, np.int64)

    # along-route coordinate of every fix, on the line its crossing was on
    S = points[[f"s_{c}" for c in letters]].to_numpy(float)
    bits = np.array([1 << LINE_LETTERS.index(c) for c in letters])

    def _col(m: int) -> int:
        """Index into ``letters`` of the first line in bit mask ``m`` (-1 if none)."""
        hit = np.flatnonzero(np.bitwise_and(int(m), bits))
        return int(hit[0]) if len(hit) else -1

    first_mask = mask[starts]
    # a crossing whose points share no line (disjoint arms) falls back to its first point
    cross_col = np.array(
        [
            c if (c := _col(int(m))) >= 0 else _col(f)
            for m, f in zip(common, first_mask, strict=True)
        ],
        dtype=int,
    )
    sizes = np.diff(np.r_[starts, len(ts)])
    s_fix = S[ip, np.repeat(cross_col, sizes)] if len(ts) else np.zeros(0)

    df = pd.DataFrame(
        {
            "crossing": np.cumsum(new) - 1,
            "segment": seg,
            "t": ts,
            "point": pt,
            "s": s_fix,
        }
    )
    g = df.groupby("crossing", sort=True)
    out = pd.DataFrame(
        {
            "segment": g.segment.first().astype(int),
            "lines": [_mask_to_lines(int(m)) for m in common],
            "t_start": pd.to_datetime(g.t.min(), unit="s"),
            "t_end": pd.to_datetime(g.t.max(), unit="s"),
            "t_median": pd.to_datetime(g.t.median().round().astype("int64"), unit="s"),
            "n_fix": g.size(),
            "n_points": g.point.nunique(),
            "span_m": (g.s.max() - g.s.min()).round(1),
        }
    )
    out["lines"] = out["lines"].astype(str)  # an empty list would come out float64
    # release-geometry extent, once per (segment, lines) pair
    extent, n_rel = {}, {}
    for segment, lines in (
        out[["segment", "lines"]].drop_duplicates().itertuples(index=False)
    ):
        rel = points.loc[release_points(points, int(segment), str(lines))]
        col = _col(int(_line_masks([lines])[0]))
        vals = (
            rel[f"s_{letters[col]}"].to_numpy(float) if col >= 0 else np.array([np.nan])
        )
        vals = vals[~np.isnan(vals)]
        extent[(segment, lines)] = (
            round(float(vals.max() - vals.min()), 1) if len(vals) else np.nan
        )
        n_rel[(segment, lines)] = len(rel)
    key = list(zip(out.segment, out.lines, strict=True))
    out["segment_extent_m"] = [extent[k] for k in key]
    out["n_segment_points"] = np.array([n_rel[k] for k in key], dtype=np.int64)
    out["coverage"] = (out.span_m / out.segment_extent_m).round(3)
    return out.reset_index()


def _line_masks(lines) -> np.ndarray:
    """Bit mask per point from its ``lines`` letters (R=1, G=2, B=4, S=8)."""
    bits = {c: 1 << i for i, c in enumerate(LINE_LETTERS)}
    return np.array(
        [sum(bits[c] for c in str(s) if c in bits) for s in lines], dtype=np.int64
    )


def _mask_to_lines(mask: int) -> str:
    return "".join(c for i, c in enumerate(LINE_LETTERS) if mask & (1 << i))


def release_points(points: gpd.GeoDataFrame, segment: int, lines: str) -> pd.Index:
    """
    Index of the segment's points on every line in ``lines`` (all of them if ``lines`` is empty).

    At a junction a staged 2-km point collects the arms of several lines (downtown,
    segment 21 has 92 points on three arms); a train on one line only samples that line's
    arms, so a receptor releases from the segment points whose ``lines`` contain every
    letter the crossing's fixes had in common — the shared trunk plus that line's arm.

    Parameters
    ----------
    points : gpd.GeoDataFrame
        The network points, with ``segment`` and ``lines``.
    segment : int
        The segment the crossing is on.
    lines : str
        The line letters the crossing's fixes had in common.
    """
    sel = points["segment"].values == segment
    for c in lines:
        # The stubs type `.values` as any array, so they refuse the in-place `&=`. Keep
        # `.values`: `to_numpy()` gives a read-only array under copy-on-write.
        # pyrefly: ignore[unsupported-operation]
        sel &= points["lines"].str.contains(c).values
    return points.index[sel]


def _minute_positions(fixes: pd.DataFrame) -> pd.DataFrame:
    """
    Median projected position per minute: index ``minute``, columns ``x``, ``y``, ``n``.

    Dwells are found at 1-minute resolution rather than per fix -- 46 M fixes is too many
    for a run-detection loop and a dwell lasts tens of minutes, so nothing is lost.
    """
    x, y = _TO_UTM.transform(fixes.Longitude_deg.values, fixes.Latitude_deg.values)
    t = to_naive_utc(fixes.Time_UTC)
    m = pd.DataFrame({"minute": t.dt.floor("min"), "x": x, "y": y})
    out = m.groupby("minute").agg(x=("x", "median"), y=("y", "median"), n=("x", "size"))
    return out.sort_index()


def find_dwells(
    fixes: pd.DataFrame,
    radius: float = 150.0,
    min_duration: str | pd.Timedelta = "20min",
    max_gap: str | pd.Timedelta = "10min",
) -> pd.DataFrame:
    """
    Periods where the train stayed put: parked on a yard track or waiting at a terminus.

    Walks the per-minute positions and opens a dwell at each minute, extending it while the
    train stays within ``radius`` of the first minute of the run and no gap exceeds
    ``max_gap``. Runs lasting at least ``min_duration`` are returned, one row each:
    ``dwell``, ``t_start``, ``t_end``, ``longitude``, ``latitude`` (median over the dwell),
    ``n_minutes``, ``n_fix``, ``spread_m`` (largest distance from the median position).

    Pass fixes loaded with ``location="outdoor"`` so yard-parked minutes are present and
    indoor shed air is not.

    Parameters
    ----------
    fixes : pd.DataFrame
        GPS fixes with ``Time_UTC``, ``Longitude_deg`` and ``Latitude_deg``.
    radius : float
        How far [m] the train may move from the first minute of a dwell.
    min_duration : str or Timedelta
        The shortest dwell kept.
    max_gap : str or Timedelta
        A dwell ends at a longer gap between minutes.

    Returns
    -------
    pd.DataFrame
        One row per dwell.
    """
    mins = _minute_positions(fixes)
    if mins.empty:
        return pd.DataFrame(columns=_DWELL_COLUMNS)
    idx = mins.index.to_numpy()
    x, y, n = mins.x.to_numpy(), mins.y.to_numpy(), mins.n.to_numpy()
    gap_min = pd.Timedelta(max_gap) / pd.Timedelta("1min")
    min_min = pd.Timedelta(min_duration) / pd.Timedelta("1min")
    step = np.diff(idx) / np.timedelta64(1, "m")

    runs, i, N = [], 0, len(idx)
    while i < N:
        j = i
        while (
            j + 1 < N
            and step[j] <= gap_min
            and np.hypot(x[j + 1] - x[i], y[j + 1] - y[i]) <= radius
        ):
            j += 1
        if (idx[j] - idx[i]) / np.timedelta64(1, "m") + 1 >= min_min:
            runs.append((i, j))
            i = j + 1
        else:
            i += 1

    rows = []
    for k, (a, b) in enumerate(runs):
        sl = slice(a, b + 1)
        mx, my = float(np.median(x[sl])), float(np.median(y[sl]))
        lon, lat = _TO_LONLAT.transform(mx, my)
        rows.append(
            {
                "dwell": k,
                "t_start": pd.Timestamp(idx[a]),
                "t_end": pd.Timestamp(idx[b]) + pd.Timedelta(minutes=1),
                "longitude": round(float(lon), 6),
                "latitude": round(float(lat), 6),
                "n_minutes": b - a + 1,
                "n_fix": int(n[sl].sum()),
                "spread_m": round(float(np.hypot(x[sl] - mx, y[sl] - my).max()), 1),
            }
        )
    return pd.DataFrame(rows, columns=_DWELL_COLUMNS)


def label_dwell_site(
    dwells: pd.DataFrame,
    points: gpd.GeoDataFrame | None = None,
    max_dist: float = 200.0,
    yard_buffer: float | None = None,
) -> pd.DataFrame:
    """
    Where each dwell is: ``yard_name`` (JRRSC / MRSC, from the packaged storage polygons)
    and ``segment`` (nearest 2-km segment, NaN beyond ``max_dist``).

    A dwell is in a yard within ``yard_buffer`` m of its polygon (default the location
    classifier's :data:`~slv.measurements.mobile.location.YARD_BUFFER`, so a train parked
    just outside the drawn edge is labelled the same way by both).

    Diagnostic only -- the receptor sits at the dwell's own median position. The yard label
    is the one that matters for screening: a rail service center is a maintenance yard, so
    those receptors carry hyper-local influence that a 0.01-degree footprint cannot resolve.
    Note the two labels overlap: the Jordan River yard runs alongside the Green line, so
    many of its parking spots are also within ``max_dist`` of a network point.

    ``points`` may be in any CRS (see :func:`find_segment_crossings`); one with no CRS
    raises ``ValueError``.

    Parameters
    ----------
    dwells : pd.DataFrame
        The dwells (:func:`find_dwells`), with ``latitude`` and ``longitude``.
    points : gpd.GeoDataFrame, optional
        The network points, with ``segment``; all of them by default.
    max_dist : float
        The farthest a dwell may be from a point to get its ``segment`` [m].
    yard_buffer : float, optional
        How far from a yard's polygon a dwell is still in it [m].
    """
    points = load_trax_network_points(meters=True) if points is None else points
    points = _in_utm12(points)
    out = pd.DataFrame(index=dwells.index)
    x, y = _TO_UTM.transform(dwells.longitude.values, dwells.latitude.values)
    d, ip = KDTree(np.c_[points.geometry.x, points.geometry.y]).query(np.c_[x, y])
    seg = points["segment"].to_numpy()[ip].astype(float)
    seg[d > max_dist] = np.nan
    out["segment"] = seg

    from slv.measurements.mobile.location import YARD_BUFFER
    from slv.measurements.mobile.network import load_storage_polygons

    buffer = YARD_BUFFER if yard_buffer is None else yard_buffer
    yards = load_storage_polygons(meters=True)
    pts = gpd.GeoSeries(gpd.points_from_xy(x, y), crs=UTM12)
    names = np.full(len(out), np.nan, dtype=object)
    best = np.full(len(out), np.inf)
    for name, geom in zip(yards["name"], yards.geometry, strict=True):
        d = pts.distance(geom).to_numpy()  # 0 inside
        hit = (d <= buffer) & (d < best)
        names[hit], best[hit] = name, d[hit]
    out["yard_name"] = names
    return out


def build_dwell_releases(
    fixes: pd.DataFrame,
    dwells: pd.DataFrame,
    freq: str = "1h",
    min_minutes: int = 30,
    altitude: float = 4.0,
    altitude_ref: str = "agl",
    hours: Sequence[int] | None = None,
    utc_offset: int = UTC_OFFSET,
) -> pd.DataFrame:
    """
    PYSTILT receptor table (:data:`~.RELEASE_COLUMNS`) for the dwell periods.

    One single-point receptor per ``freq`` bin of each dwell that holds at least
    ``min_minutes`` *distinct minutes* of data (counting minutes, not fixes, so the rule
    means the same thing in the 1-s and 10-s sampling eras), at the dwell's median position, released at the median fix time
    inside the bin (rounded to the minute). A parked train is a stationary site, so the bin
    is an hour by default, exactly as the towers are treated; the release time follows the
    data rather than the bin edge because the train may only be there for part of it.

    ``group`` is ``dwell_<dwell>_<YYYYMMDDHH of the bin>``, which
    :mod:`.release_obs` parses back into a one-hour sample window, so ``freq`` must be
    exactly an hour: a shorter bin would give two receptors one ``group``, and a longer
    one would release the footprint at the median of the whole bin while the obs
    averages only its first hour.

    ``hours`` restricts output to those local-time hours (see
    :func:`filter_release_hours`), e.g. ``range(12, 17)`` for the afternoon.

    Parameters
    ----------
    fixes : pd.DataFrame
        The GPS fixes the dwells were found in.
    dwells : pd.DataFrame
        :func:`find_dwells`.
    freq : str
        The bin of one receptor; must be an hour.
    min_minutes : int
        The fewest distinct minutes of data a bin needs.
    altitude : float
        The inlet height [m].
    altitude_ref : str
        What ``altitude`` is above: ``"agl"`` (ground) or ``"msl"`` (sea level).
    hours : list of int, optional
        Local-time hours to keep (:func:`filter_release_hours`); default all.
    utc_offset : int
        Hours from UTC of the local time ``hours`` are in (fixed, no DST).

    Returns
    -------
    pd.DataFrame
        The receptor table, :data:`~.RELEASE_COLUMNS`.
    """
    step = pd.date_range("2000-01-01", periods=2, freq=freq)
    if step[1] - step[0] != pd.Timedelta(hours=1):
        raise ValueError(
            f"freq={freq!r}: dwell receptors are hourly (the group names the hour, and "
            "release_obs averages the obs over that hour)."
        )
    if dwells.empty:
        return pd.DataFrame(columns=RELEASE_COLUMNS)
    t = to_naive_utc(fixes.Time_UTC)
    order = np.argsort(t.values)
    ts = t.values[order]

    frames = []
    for d in dwells.itertuples(index=False):
        # `itertuples` gives timestamps; the stubs do not know that.
        # pyrefly: ignore[no-matching-overload]
        lo, hi = np.searchsorted(ts, [np.datetime64(d.t_start), np.datetime64(d.t_end)])
        if hi <= lo:
            continue
        sub = pd.DatetimeIndex(ts[lo:hi])
        frame = pd.DataFrame(
            {"t": sub, "bin": sub.floor(freq), "minute": sub.floor("min")}
        )
        # minutes with data, not fixes: the record is 1-s before 2022 and 10-s after
        agg = frame.groupby("bin").agg(
            n=("minute", "nunique"), t_median=("t", "median")
        )
        agg = agg[agg.n >= min_minutes]
        if agg.empty:
            continue
        frames.append(
            agg.assign(dwell=d.dwell, longitude=d.longitude, latitude=d.latitude)
        )
    if not frames:
        return pd.DataFrame(columns=RELEASE_COLUMNS)

    rec = pd.concat(frames).reset_index(names="bin")
    time = pd.DatetimeIndex(rec.t_median).round("1min").tz_localize("UTC")
    rec["time"] = time
    rec = filter_release_hours(rec, hours, utc_offset)
    rec = rec.drop_duplicates(["longitude", "latitude", "time"]).reset_index(drop=True)
    rec["group"] = [
        f"dwell_{int(d)}_{b:%Y%m%d%H}" for d, b in zip(rec.dwell, rec.bin, strict=True)
    ]
    rec["altitude"] = float(altitude)
    rec["altitude_ref"] = altitude_ref
    return rec[RELEASE_COLUMNS]


def filter_release_hours(
    rec: pd.DataFrame, hours: Sequence[int] | None, utc_offset: int = UTC_OFFSET
) -> pd.DataFrame:
    """
    Keep rows whose ``time`` falls in those local-time hours (``None`` keeps all).

    ``utc_offset`` is a fixed offset, by default ``slv.domain.UTC_OFFSET`` (MST, no DST), so
    the window is the same standard-time hours all year; in summer the wall clock (MDT)
    reads one hour later.

    Parameters
    ----------
    rec : pd.DataFrame
        The releases, with a ``time`` column in UTC.
    hours : sequence of int, optional
        Local standard hours to keep, each 0 to 23.
    utc_offset : int
        Hours from UTC to local standard time.
    """
    if hours is None:
        return rec
    local = local_time(pd.DatetimeIndex(rec["time"]), utc_offset)
    return rec[local.hour.isin(list(hours))]


def build_trax_releases(
    crossings: pd.DataFrame,
    points: gpd.GeoDataFrame | None = None,
    min_coverage: float = 0.5,
    min_span_m: float = 0.0,
    max_duration: str | pd.Timedelta | None = "15min",
    altitude: float = 4.0,
    altitude_ref: str = "agl",
    time_round: str = "1min",
    hours: Sequence[int] | None = None,
    utc_offset: int = UTC_OFFSET,
) -> pd.DataFrame:
    """
    PYSTILT receptor table (:data:`~.RELEASE_COLUMNS`) from a crossings table.

    One ``group`` (= ``crossing``) per crossing that drove at least ``min_coverage`` of its
    release geometry along the route (and at least ``min_span_m`` of it in metres, if set),
    with one row per 50-m point of the segment on the crossing's line
    (:func:`release_points`; every such point, not only those with a fix, so a
    segment × line receptor geometry is always the same and its PYSTILT location id
    stable). ``time`` is the crossing's median fix time rounded to ``time_round`` (UTC);
    crossings of one segment and line that round to the same minute are kept once.
    ``altitude`` is the roof inlet height in m AGL.

    ``hours`` restricts output to those local-time hours (see
    :func:`filter_release_hours`). ``max_duration`` drops passes that are not traverses: at the five line termini the
    train dwells inside one segment between runs, so the pass can read 20 min or more and
    its median fix time is not the time it drove the track. ``None`` keeps them.

    ``points`` may be in any CRS (see :func:`find_segment_crossings`); one with no CRS
    raises ``ValueError``. Pass the same ``points`` the crossings were found with.

    Parameters
    ----------
    crossings : pd.DataFrame
        :func:`find_segment_crossings`.
    points : GeoDataFrame, optional
        The network points; default ``load_trax_network_points(meters=True)``.
    min_coverage : float
        The smallest fraction of the release geometry a crossing must drive.
    min_span_m : float
        The shortest along-route span a crossing must drive [m].
    max_duration : str, Timedelta or None
        Longer passes are dropped; ``None`` keeps them.
    altitude : float
        The inlet height [m].
    altitude_ref : str
        What ``altitude`` is above: ``"agl"`` (ground) or ``"msl"`` (sea level).
    time_round : str
        The release time is the median fix time rounded to this.
    hours : list of int, optional
        Local-time hours to keep (:func:`filter_release_hours`); default all.
    utc_offset : int
        Hours from UTC of the local time ``hours`` are in (fixed, no DST).

    Returns
    -------
    pd.DataFrame
        The receptor table, :data:`~.RELEASE_COLUMNS`.
    """
    points = load_trax_network_points(meters=True) if points is None else points
    points = _in_utm12(points)
    lon, lat = _TO_LONLAT.transform(points.geometry.x.values, points.geometry.y.values)
    pts = pd.DataFrame(
        {
            "segment": points["segment"].values,
            "point": points["point"].values,
            "longitude": np.round(lon, 6),
            "latitude": np.round(lat, 6),
        },
        index=points.index,
    )
    keep = (crossings.coverage >= min_coverage) & (crossings.span_m >= min_span_m)
    if max_duration is not None:
        dur = (crossings.t_end - crossings.t_start).dt.total_seconds()
        keep &= dur <= pd.Timedelta(max_duration).total_seconds()
    c = crossings.loc[keep, ["crossing", "segment", "lines", "t_median"]].copy()
    t = pd.DatetimeIndex(c.t_median)
    t = t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")
    c["time"] = t.round(time_round)
    c = filter_release_hours(c, hours, utc_offset)
    c = c.drop_duplicates(["segment", "lines", "time"])
    if c.empty:
        return pd.DataFrame(columns=RELEASE_COLUMNS)
    sets = [
        pts.loc[release_points(points, int(segment), str(lines))].assign(lines=lines)
        for segment, lines in c[["segment", "lines"]]
        .drop_duplicates()
        .itertuples(index=False)
    ]
    rel = pd.concat(sets, ignore_index=True) if sets else pts.iloc[:0].assign(lines="")
    rec = (
        c[["crossing", "segment", "lines", "time"]]
        .merge(rel, on=["segment", "lines"], how="inner")
        .sort_values(["crossing", "point"])
        .rename(columns={"crossing": "group"})
    )
    rec["altitude"] = float(altitude)
    rec["altitude_ref"] = altitude_ref
    return rec[RELEASE_COLUMNS].reset_index(drop=True)


__all__ = [
    "LINE_LETTERS",
    "RELEASE_COLUMNS",
    "build_dwell_releases",
    "build_trax_releases",
    "filter_release_hours",
    "find_dwells",
    "find_segment_crossings",
    "label_dwell_site",
    "load_trax_network_points",
    "release_points",
]
