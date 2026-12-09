"""Synthetic GPS fixes and a straight-line network, shared by the receptor tests."""

import geopandas as gpd
import numpy as np
import pandas as pd
from pyproj import Transformer

from slv.measurements.mobile.network import UTM12

X0, Y0 = 420000.0, 4508000.0
TO_LONLAT = Transformer.from_crs(UTM12, "EPSG:4326", always_xy=True)


def route_network(n=120, spacing=50.0, seg_points=40):
    """
    ``n`` points east-west at y=Y0, `seg_points` per segment. Straight line, so the
    along-route coordinate is just the distance east of the first point.
    """
    x = X0 + spacing * np.arange(n)
    return gpd.GeoDataFrame(
        {
            "point": np.arange(n),
            "lines": "R",
            "segment": np.arange(n) // seg_points,
            "s_R": x - X0,
        },
        geometry=gpd.points_from_xy(x, np.full(n, Y0)),
        crs=UTM12,
    )


def route_fixes(
    speed=10.0, t0="2024-06-01 12:00:00", gap_min=20, length=5950.0, step=1.0
):
    """Out along x at `speed` m/s (1 fix per `step` s), a gap, then back."""
    xs = np.arange(0.0, length + 1e-6, speed * step)
    out_t = pd.Timestamp(t0) + pd.to_timedelta(np.arange(len(xs)) * step, unit="s")
    back_t = (
        out_t[-1]
        + pd.Timedelta(minutes=gap_min)
        + pd.to_timedelta(np.arange(len(xs)) * step, unit="s")
    )
    x = np.r_[X0 + xs, X0 + xs[::-1]]
    lon, lat = TO_LONLAT.transform(x, np.full(len(x), Y0))
    return pd.DataFrame(
        {"Time_UTC": np.r_[out_t, back_t], "Latitude_deg": lat, "Longitude_deg": lon}
    )


def parked_fixes(minutes=90, t0="2024-06-01 18:40:00", jitter=8.0, seed=0):
    """1-s fixes at one spot for `minutes`, with GPS jitter, then a departure."""
    rng = np.random.default_rng(seed)
    t = pd.date_range(t0, periods=minutes * 60, freq="1s")
    x = X0 + rng.normal(0, jitter, len(t))
    y = Y0 + rng.normal(0, jitter, len(t))
    # then drive away east for 10 minutes
    t2 = t[-1] + pd.to_timedelta(np.arange(1, 601), unit="s")
    x2, y2 = X0 + 10.0 * np.arange(1, 601), np.full(600, Y0)
    lon, lat = TO_LONLAT.transform(np.r_[x, x2], np.r_[y, y2])
    return pd.DataFrame(
        {"Time_UTC": np.r_[t, t2], "Latitude_deg": lat, "Longitude_deg": lon}
    )
