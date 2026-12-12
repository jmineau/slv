"""
Where is the TRAX train, minute by minute: indoor (shed), yard, pass-by, route, stopped?

The TRAX trains sleep at a rail service center: trx01/trx02 at the Jordan River RSC
(JRRSC, where the green line runs right past the yard's north edge), trx03 at the
Midvale RSC (MRSC, the old-train yard beside the red/blue line). Sometimes a train is
parked outside on the yard tracks, sometimes inside the maintenance shed. The
pipeline's storage flag (GPS ``QAQC_Flag == 20``) and the slv loader's storage polygon
lump everything at a yard together. This module separates them from the GPS
behavior, at one-minute resolution, so that **outdoor** minutes can be kept even when
the train is not on the line and **indoor** minutes dropped:

* **depot** (indoor) — stationary at a yard and the GPS fix is degraded: the
  per-minute position scatter is meters (multipath under the roof, the "crazy" GPS).
  JRRSC site visits (which happen inside the shed) show 2.5–7 m scatter; parked outside
  it is < 0.3 m. The satellite count is not used: a failing receiver reports few
  satellites anywhere (by mid-2021 about 60 % of trx01's and trx02's route minutes had
  6 or fewer, until their GPS units were replaced that autumn). The scattered fixes'
  medians cluster inside the shed footprints
  (:func:`~.load_depot_footprint`, derived from 2025 data), but the multipath throws
  some of them tens to hundreds of meters out of the yard: a stationary minute within
  :data:`NEAR_YARD` m of a storage polygon with a scattered fix is ``depot`` too.
* **yard** (outdoor) — stationary (or creeping) with a clean fix inside a storage
  polygon (+ :data:`YARD_BUFFER`). Includes yard tracks within 50 m of the main line.
* **line** (outdoor) — moving on a track (within :data:`LINE_DISTANCE` m) within
  :data:`NEAR_YARD` m of a storage polygon: a pass-by, or arriving/leaving. Kept
  separate so pass-by data can be evaluated.
* **route** (outdoor) — moving on a track anywhere else (normal operation).
* **stopped** (outdoor) — stationary on a track away from the yards (a station
  stop, a layover).
* **unknown** — no usable GPS in the minute, or a position that cannot be trusted:
  more than :data:`OFF_TRACK` m from any TRAX track (GPS junk, or a siding missing
  from the line geojson), or within :data:`NEAR_YARD` m of a storage polygon but
  neither on a track nor inside the yard buffer, with a clean fix or moving.

A minute is **moving** when its median position moves: ``speed_est``, the displacement
between the minute medians one minute before and after over 120 s (over 60 s from the
minute itself when a neighbor has no fixes), is at least
:data:`MOVING_SPEED_EST`, and where the receiver gave a speed its maximum in the minute
is at least :data:`MOVING_SPEED` too. A speed alone is not enough: inside the sheds the
multipath gives a standing train speeds of 2–15 m/s while its median position stays put
(``speed_est`` a median 0.2 m/s), and as moving minutes they would be ``yard`` or
``line`` (outdoor).

``indoor`` in the output is True for ``depot``, False for the four outdoor states, and
NA for ``unknown``; ``yard_name`` says which service center the minute is at.

Supporting evidence that is *not* used by the classifier but is worth plotting:
inside the heated depot the roof temperature sits at 22–23 °C with low RH, ozone
goes to ~0, CO2 climbs; none of these are season-independent on their own. Battery
voltage (cr1000) separates *powered* from *train power off* (< :data:`POWER_OFF_V`),
not depot from yard, so it is returned as a separate ``powered`` flag.

Typical use::

    feat = location_features(gps, cr1000=logger)  # 1-min feature table
    states = classify_location(feat)  # per-minute state
    intervals = state_intervals(states)  # start/end/state table

``gps`` needs a datetime index and ``Latitude_deg``, ``Longitude_deg``;
``Speed_m_s`` and ``N_Sat`` are optional. Where only GPGGA was logged (lin-group GPS
Dec 2015 – 19 Jan 2018; horel pilot logger Nov 2014 – Nov 2018) the receiver gave no
speed: uataq estimates ``Speed_m_s`` from consecutive fixes there, and a minute with no
speed at all is moving on ``speed_est`` alone. Either the lin-group GPS
(``uataq.read_data('trx01', 'gps', level='qaqc')``) or the horel-group logger GPS
(:func:`~.read_horel_cr1000`) works; :func:`~.read_trax_gps` picks by era (lin GPS for the
pilot years, horel logger from 19 Nov 2018, which runs on its own battery and keeps
recording when train power is off). trx03 has no lin-group GPS; its horel record starts Nov 2019.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from uataq.filesystem import cpu_count

from slv.domain import GPS_BBOX
from slv.measurements.mobile.network import (
    UTM12,
    load_depot_footprint,
    load_storage_polygons,
    load_trax_lines,
)

#: Speed (m/s, per-minute maximum) a moving minute reaches, where a speed was recorded.
#: Not enough on its own: shed multipath gives standing trains 2–15 m/s.
MOVING_SPEED = 2.0
#: Position-derived speed (m/s) at or above which a minute is moving. It is the displacement
#: between the minute medians one minute before and after, over 120 s (one-sided over 60 s
#: beside a minute with no fixes). Standing shed
#: minutes with multipath speeds have a median of 0.2 m/s (99 % below 1.5); 98 % of
#: moving minutes more than 2 km from a yard are above it (all cars, 2018-11..2026-09).
MOVING_SPEED_EST = 1.5
#: Distance (m) from a TRAX track within which a moving train is "on the line".
LINE_DISTANCE = 50.0
#: Per-minute position std (m, max of x/y) above which the fix is degraded.
SCATTER_M = 1.0
#: Buffer (m) around the storage polygon, since scattered depot fixes leak past its edge.
YARD_BUFFER = 30.0
#: Radius (m) around the storage polygon inside which a minute outside the yard buffer
#: can be the shed's multipath ejecta rather than a real stop: ``depot`` when stationary
#: with a scattered fix, else ``unknown`` off the line.
NEAR_YARD = 300.0
#: Distance (m) from any TRAX track beyond which a minute is ``unknown`` (a train is
#: never that far off the mapped lines; catches GPS junk and unmapped sidings).
OFF_TRACK = 100.0
#: Logger battery voltage below which train power is off (charging level is ~13–14 V).
POWER_OFF_V = 12.5
#: Centered window (minutes) for the majority vote that removes single-minute flips.
SMOOTH_MIN = 15

STATES = ("depot", "yard", "line", "route", "stopped", "unknown")


def _prep_gps(gps: pd.DataFrame) -> gpd.GeoDataFrame:
    west, south, east, north = GPS_BBOX
    g = gps.dropna(subset=["Latitude_deg", "Longitude_deg"])
    g = g[g.Latitude_deg.between(south, north) & g.Longitude_deg.between(west, east)]
    pts = gpd.GeoSeries(
        gpd.points_from_xy(g.Longitude_deg, g.Latitude_deg), crs="EPSG:4326"
    ).to_crs(UTM12)
    return gpd.GeoDataFrame(g, geometry=pts.values, crs=UTM12)


def _distance(points: gpd.GeoSeries, geom, workers: int = 1) -> np.ndarray:
    """
    Distance (m) from each point to ``geom``, split over ``workers`` threads.

    The same numbers as ``points.distance(geom)``. shapely releases the GIL, so the
    threads share ``geom`` without copying it (a year of GPS fixes is 16 M points, and
    on one core the distances to the track took 148 s of a 510 s build).
    ``-1`` is every CPU the job was given.
    """
    workers = cpu_count() if workers == -1 else int(workers)
    # compute and cache the envelopes of geom's parts here, before threads share them
    shapely.bounds(geom)
    chunks = np.array_split(points.to_numpy(), 4 * workers)
    with ThreadPoolExecutor(workers) as pool:
        return np.concatenate(
            list(pool.map(lambda c: shapely.distance(c, geom), chunks))
        )


def location_features(
    gps: pd.DataFrame,
    cr1000: pd.DataFrame | None = None,
    storage_polygons: gpd.GeoDataFrame | None = None,
    workers: int = 1,
) -> pd.DataFrame:
    """
    Per-minute GPS features that the classifier needs (plus power, if available).

    Columns: ``n_gps``, ``x``/``y`` (UTM median), ``scatter`` (max of x/y std, m),
    ``speed`` (median m/s), ``speed_max``, ``speed_est`` (position-derived, see
    :data:`MOVING_SPEED_EST`), ``d_track`` (median distance to any TRAX track, m),
    ``d_yard`` (median distance to the nearest storage polygon, 0 inside),
    ``yard_name`` (that polygon's name where ``d_yard`` ≤ :data:`NEAR_YARD`),
    ``in_yard`` (fraction of fixes inside a polygon), ``in_depot`` (median position
    inside a :func:`~.load_depot_footprint` shed), ``nsat`` (median, if present; supporting
    evidence, not used by :func:`~.classify_location`), and
    from ``cr1000`` (when it has ``Battery_Voltage_V``): ``volt`` (median),
    ``volt_min``, and ``amb_T``, ``amb_RH`` when it has the roof T/RH columns.
    ``storage_polygons`` defaults to :func:`~.load_storage_polygons` (all yards); pass a
    frame with a ``name`` column to restrict or replace them. ``workers`` threads
    measure the distance of every fix to the track and to the yards (the slow part of
    a year of fixes; the result is the same for any number; ``-1`` is every CPU the
    job was given).

    Parameters
    ----------
    gps : pd.DataFrame
        GPS fixes indexed by time, with ``Latitude_deg`` and ``Longitude_deg``; ``Speed_m_s``
        and ``N_Sat`` are used when present.
    cr1000 : pd.DataFrame, optional
        The logger record, for the power and roof T/RH features.
    storage_polygons : gpd.GeoDataFrame, optional
        The yards, with a ``name`` column; all of them by default.
    workers : int
        Threads that measure the distances; ``-1`` is every CPU the job was given.
    """
    g = _prep_gps(gps)
    if "Speed_m_s" not in g.columns:
        g["Speed_m_s"] = np.nan
    yards = (
        load_storage_polygons(meters=True)
        if storage_polygons is None
        else storage_polygons.to_crs(UTM12)
    )
    yard_geom = yards.geometry.union_all()
    track_geom = load_trax_lines(meters=True).geometry.union_all()

    g["x"] = g.geometry.x
    g["y"] = g.geometry.y
    g["d_track"] = _distance(g.geometry, track_geom, workers)
    g["d_yard"] = _distance(g.geometry, yard_geom, workers)
    g["in_yard"] = g.geometry.within(yard_geom)

    r = g.drop(columns="geometry").resample("1min")
    f = pd.DataFrame(
        {
            "n_gps": r.size(),
            "x": r.x.median(),
            "y": r.y.median(),
            "scatter": pd.concat([r.x.std(), r.y.std()], axis=1).max(axis=1),
            "speed": r.Speed_m_s.median(),
            "speed_max": r.Speed_m_s.max(),
            "d_track": r.d_track.median(),
            "d_yard": r.d_yard.median(),
            "in_yard": r.in_yard.mean(),
        }
    )

    # position-derived speed for minutes/eras without a recorded speed:
    # displacement between the minute medians one minute before and after, over 120 s;
    # beside a minute with no fixes (or at the ends), the one-sided displacement over 60 s
    def _step(a: int, b: int, seconds: float) -> pd.Series:
        dx, dy = f.x.shift(a) - f.x.shift(b), f.y.shift(a) - f.y.shift(b)
        return (dx**2 + dy**2) ** 0.5 / seconds

    f["speed_est"] = _step(-1, 1, 120).fillna(_step(-1, 0, 60)).fillna(_step(0, 1, 60))
    if "N_Sat" in g.columns:
        f["nsat"] = r.N_Sat.median()

    med = gpd.GeoSeries(gpd.points_from_xy(f.x, f.y), crs=UTM12, index=f.index)
    depot = load_depot_footprint(meters=True).geometry.union_all()
    f["in_depot"] = med.within(depot) & f.x.notna()
    # which yard: nearest polygon, only within NEAR_YARD
    dists = pd.DataFrame(
        {
            name: med.distance(geom).values
            for name, geom in zip(yards["name"], yards.geometry, strict=True)
        },
        index=f.index,
    )
    nearest = dists.idxmin(axis=1)
    f["yard_name"] = nearest.where((dists.min(axis=1) <= NEAR_YARD) & f.x.notna())

    if cr1000 is not None and len(cr1000) and "Battery_Voltage_V" in cr1000.columns:
        c = cr1000.resample("1min")
        f["volt"] = c.Battery_Voltage_V.median()
        f["volt_min"] = c.Battery_Voltage_V.min()
        # roof T/RH only where the logger has the sensor (trx02 had none in Nov-Dec 2018)
        for col, name in (("Ambient_T_C", "amb_T"), ("Ambient_RH_pct", "amb_RH")):
            if col in cr1000.columns:
                f[name] = c[col].median()
    return f


def _smooth_bool(s: pd.Series, window: int) -> pd.Series:
    """Centered majority vote over ``window`` samples (NaN counts as 0)."""
    return s.astype(float).rolling(window, center=True, min_periods=1).mean() > 0.5


def classify_location(
    feat: pd.DataFrame,
    moving_speed: float = MOVING_SPEED,
    moving_speed_est: float = MOVING_SPEED_EST,
    line_distance: float = LINE_DISTANCE,
    scatter_m: float = SCATTER_M,
    yard_buffer: float = YARD_BUFFER,
    near_yard_m: float = NEAR_YARD,
    off_track_m: float = OFF_TRACK,
    smooth_min: int = SMOOTH_MIN,
    use_footprint: bool = False,
) -> pd.DataFrame:
    """
    Classify each row of :func:`~.location_features` into one of ``STATES``.

    Rules, per minute:

    1. no fixes → ``unknown``
    2. moving (``speed_est >= moving_speed_est`` and, where a speed was recorded,
       ``speed_max >= moving_speed``) on a track (``d_track < line_distance``):
       ``line`` if within ``near_yard_m`` of a storage polygon, else ``route``;
       moving off-track inside the yard buffer → ``yard``.
    3. stationary near the yard: degraded fix (``scatter > scatter_m``, majority-voted
       over ``smooth_min`` minutes) → ``depot``;
       with ``use_footprint`` a clean fix whose median sits inside the depot
       footprint is also ``depot``. Off by default: the yard loop runs through the
       padded footprint, so it mislabels clean yard nights (e.g. 2025-02-16).
       Otherwise ``yard``.
    4. stationary elsewhere → ``stopped``.
    5. overrides to ``unknown``: ``d_track > off_track_m`` (unless inside the yard
       buffer), or within ``near_yard_m`` of the storage polygon while neither on the
       line nor inside the yard buffer.
    6. ...except that a stationary minute within ``near_yard_m`` of the storage polygon,
       outside the buffer, with ``scatter > scatter_m`` is ``depot``, on the line or
       off it: the shed's multipath threw its median out of the yard.

    Parameters
    ----------
    feat : pd.DataFrame
        :func:`~.location_features`.
    moving_speed : float
        The recorded speed [m/s] a moving minute reaches (:data:`MOVING_SPEED`).
    moving_speed_est : float
        The position-derived speed [m/s] of a moving minute (:data:`MOVING_SPEED_EST`).
    line_distance : float
        The distance [m] from a track within which a moving train is on the line
        (:data:`LINE_DISTANCE`).
    scatter_m : float
        The position scatter [m] above which a fix is degraded (:data:`SCATTER_M`).
    yard_buffer : float
        The buffer [m] around the storage polygons (:data:`YARD_BUFFER`).
    near_yard_m : float
        The radius [m] around the storage polygons of rules 2, 5 and 6 (:data:`NEAR_YARD`).
    off_track_m : float
        The distance [m] from any track beyond which a minute is ``unknown``
        (:data:`OFF_TRACK`).
    smooth_min : int
        The window [minutes] of the degraded-fix vote (:data:`SMOOTH_MIN`).
    use_footprint : bool
        Also call a clean stationary fix inside the depot footprint ``depot`` (rule 3).

    Returns
    -------
    pd.DataFrame
        ``state`` (categorical), ``indoor`` (nullable boolean: depot → True, other
        located states → False, unknown → NA), ``yard_name`` (copied from ``feat`` if
        present), ``degraded`` (raw per-minute flag), ``degraded_smooth`` and, when
        battery voltage is present, ``powered`` (``volt_min >= POWER_OFF_V``).
    """
    out = pd.DataFrame(index=feat.index)
    has_fix = feat.n_gps.fillna(0) > 0
    # the position must move; where a speed was recorded it must be fast too
    # (under the shed roof multipath gives a standing train speeds of 2-15 m/s)
    moving = feat.speed_est >= moving_speed_est
    moving &= feat.speed_max.isna() | (feat.speed_max >= moving_speed)
    near_yard = feat.d_yard <= yard_buffer
    on_track = feat.d_track < line_distance
    by_yard = feat.d_yard <= near_yard_m

    degraded = (feat.scatter > scatter_m) & has_fix & ~moving
    out["degraded"] = degraded
    # vote only among stationary near-yard minutes so passes/gaps don't dilute it
    stat_yard = has_fix & ~moving & near_yard
    vote = degraded.where(stat_yard)
    out["degraded_smooth"] = (
        _smooth_bool(vote.ffill(limit=2).fillna(False), smooth_min) & stat_yard
    )

    depot = out.degraded_smooth.copy()
    if use_footprint and "in_depot" in feat.columns:
        depot |= stat_yard & feat.in_depot.fillna(False)

    state = pd.Series("unknown", index=feat.index, dtype=object)
    state[has_fix & moving & on_track & by_yard] = "line"
    state[has_fix & moving & on_track & ~by_yard] = "route"
    state[has_fix & moving & ~on_track & near_yard] = "yard"
    state[stat_yard] = "yard"
    state[depot] = "depot"
    state[has_fix & ~moving & ~near_yard] = "stopped"
    # positions that cannot be trusted: shed multipath ejecta around a yard, or off-track
    untrusted = (
        has_fix & ~near_yard & (by_yard & ~on_track | (feat.d_track > off_track_m))
    )
    state[untrusted] = "unknown"
    # ...except a standing minute with a scattered fix: the shed's multipath threw its
    # median out of the yard, so the train is in the shed
    ejecta = has_fix & ~moving & ~near_yard & by_yard & (feat.scatter > scatter_m)
    state[ejecta] = "depot"
    out["state"] = pd.Categorical(state, categories=STATES)
    indoor = pd.Series(pd.NA, index=feat.index, dtype="boolean")
    indoor[out.state == "depot"] = True
    indoor[out.state.isin(["yard", "line", "route", "stopped"])] = False
    out["indoor"] = indoor
    if "yard_name" in feat.columns:
        out["yard_name"] = feat.yard_name

    if "volt_min" in feat.columns:
        out["powered"] = feat.volt_min >= POWER_OFF_V
    return out


def state_intervals(
    states: pd.Series | pd.DataFrame, min_minutes: int = 0
) -> pd.DataFrame:
    """
    Run-length table of a per-minute state series: ``start``, ``end``, ``state``, ``minutes``.

    ``end`` is the last minute of the run (inclusive). Runs shorter than
    ``min_minutes`` are dropped (not merged) — useful to list depot stays only.

    Parameters
    ----------
    states : pd.Series or pd.DataFrame
        The per-minute state, or the table (:func:`~.classify_location`) whose ``state``
        column is used.
    min_minutes : int
        The shortest run kept.
    """
    s = states["state"] if isinstance(states, pd.DataFrame) else states
    s = s.astype(object)
    run = (s != s.shift()).cumsum()
    grp = s.groupby(run)
    iv = pd.DataFrame(
        {
            "start": grp.apply(lambda x: x.index[0]),
            "end": grp.apply(lambda x: x.index[-1]),
            "state": grp.first(),
            "minutes": grp.size(),
        }
    ).reset_index(drop=True)
    return iv[iv.minutes >= min_minutes].reset_index(drop=True)


def label_observations(
    obs: pd.DataFrame, states: pd.DataFrame, time_col: str = "Time_UTC"
) -> pd.Series:
    """
    Per-observation ``state`` from the per-minute table (time floored to the minute).

    Times outside the classified range come back as NaN.

    Parameters
    ----------
    obs : pd.DataFrame
        The observations; with no ``time_col`` column, the index is the time.
    states : pd.DataFrame
        The per-minute table from :func:`~.classify_location`.
    time_col : str
        The observations' time column.
    """
    t = (
        pd.to_datetime(obs[time_col])
        if time_col in obs.columns
        else pd.Series(obs.index)
    )
    minute = pd.DatetimeIndex(t).floor("min")
    return pd.Series(
        states["state"].reindex(minute).values, index=obs.index, name="state"
    )


#: Named sets of location states kept by :func:`~.obs.load_trax_obs`.
#: ``on_track`` reproduces the old route-buffer behaviour (minus shed multipath ejecta,
#: plus pass-bys at the yards); ``outdoor`` adds minutes parked outside in a yard;
#: ``all`` keeps everything, including indoor (shed) and unknown minutes.
ON_TRACK = ("route", "line", "stopped")
OUTDOOR = (*ON_TRACK, "yard")
LOCATION_SETS: dict[str, tuple[str, ...] | None] = {
    "on_track": ON_TRACK,
    "outdoor": OUTDOOR,
    "all": None,
}


def _location_states(
    location: str | tuple[str, ...] | None,
) -> tuple[str, ...] | None:
    """
    The ``state`` values a ``location`` argument keeps: ``None`` for all of them.

    Parameters
    ----------
    location : str, tuple of str or None
        A ``LOCATION_SETS`` name, the states to keep, or ``None`` for all.
    """
    if location is None:
        return None
    if isinstance(location, str):
        if location not in LOCATION_SETS:
            raise ValueError(
                f"Unknown location {location!r}; use one of {sorted(LOCATION_SETS)}, "
                "a tuple of states or None"
            )
        return LOCATION_SETS[location]
    return tuple(location)


def filter_location(
    df: pd.DataFrame, location: str | tuple[str, ...] | None = "on_track"
) -> pd.DataFrame:
    """
    Keep rows whose ``state`` is in ``location`` (a ``LOCATION_SETS`` name or a
    tuple of states). ``None``/``"all"`` keeps every row.

    Parameters
    ----------
    df : pd.DataFrame
        TRAX obs with a ``state`` column; a frame without one is returned as it is.
    location : str or tuple of str, optional
        A ``LOCATION_SETS`` name or the states to keep; ``None`` or ``"all"`` keeps every
        row.
    """
    states = _location_states(location)
    if states is None or "state" not in df.columns:
        return df
    return df[df["state"].isin(states)]


def label_trax_location(
    obs: pd.DataFrame,
    site: str = "trx01",
    time_range=None,
    states: pd.DataFrame | None = None,
    workers: int = 1,
) -> pd.DataFrame:
    """
    Add ``state``, ``indoor`` and ``yard_name`` to a georeferenced TRAX obs frame.

    Uses :mod:`slv.measurements.mobile.location`: per-minute states from the best GPS
    source for the era (``states`` may be passed in to reuse a classification).
    Observations are matched on ``Time_UTC`` floored to the minute; minutes without a
    classification come back ``unknown`` / NA. ``workers`` is the number of processes
    that read the GPS files (:func:`~slv.measurements.mobile.gps.read_trax_gps`) and of
    threads that measure the fixes' distance to the track and the yards
    (:func:`~slv.measurements.mobile.location.location_features`); the labels are the
    same for any number.

    Parameters
    ----------
    obs : pd.DataFrame
        TRAX obs with ``Time_UTC``.
    site : str
        The TRAX train, such as ``"trx01"``.
    time_range : tuple, optional
        ``(start, end)`` of the GPS to read; the span of ``obs`` to the whole days by
        default.
    states : pd.DataFrame, optional
        A per-minute classification to use instead of building one.
    workers : int
        Processes that read the GPS files, and threads that measure the fixes' distances.
    """
    from slv.measurements.mobile.gps import read_trax_gps

    if states is None:
        if time_range is None:
            t = pd.to_datetime(obs["Time_UTC"])
            time_range = (t.min().floor("D"), t.max().ceil("D"))
        gps = read_trax_gps(time_range, site=site, workers=workers)
        if len(gps) == 0:
            states = None
        else:
            feat = location_features(gps, cr1000=gps, workers=workers)
            states = classify_location(feat)
    out = obs.copy()
    if states is None or len(states) == 0:
        out["state"] = "unknown"
        out["indoor"] = pd.array([pd.NA] * len(out), dtype="boolean")
        out["yard_name"] = None
        return out
    out["state"] = (
        label_observations(out, states).astype(object).fillna("unknown").values
    )
    minute = pd.DatetimeIndex(pd.to_datetime(out["Time_UTC"])).floor("min")
    out["indoor"] = states["indoor"].reindex(minute).values
    out["yard_name"] = (
        states["yard_name"].reindex(minute).values
        if "yard_name" in states.columns
        else None
    )
    return out
