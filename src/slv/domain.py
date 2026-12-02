"""Domain definitions for the Salt Lake Valley."""

# --- Spatial domain (SLV inversion grid) ---
XMIN: float = -112.2
XMAX: float = -111.75
YMIN: float = 40.45
YMAX: float = 40.93

BBOX: tuple[float, float, float, float] = (XMIN, YMIN, XMAX, YMAX)  # (W, S, E, N)
EXTENT: tuple[float, float, float, float] = (
    XMIN,
    XMAX,
    YMIN,
    YMAX,
)  # cartopy convention

# Wider display bounds used for mapping / basemap figures
MAP_BBOX: tuple[float, float, float, float] = (
    -112.25,
    40.4,
    -111.62,
    40.95,
)  # (W, S, E, N)

# --- Sanity bounds for mobile GPS fixes: a fix outside is GPS junk ---
GPS_BBOX: tuple[float, float, float, float] = (
    -112.3,
    40.3,
    -111.5,
    41.2,
)  # (W, S, E, N)

#: Plausible GPS altitude (m MSL) for mobile platforms around Salt Lake: the Great Salt
#: Lake shore is ~1280 m and the highest paved roads in reach (the Uinta passes on the
#: Mirror Lake Highway, ~3290 m; Guardsman Pass ~2980 m) stay under the top.
ALTITUDE_RANGE_MSL: tuple[float, float] = (1000.0, 3500.0)

# --- Utah state bounds (for regional data subsetting) ---
UT_BBOX: tuple[float, float, float, float] = (
    -114.05190414404143,  # W
    36.99790491333913,  # S
    -109.04124972989729,  # E
    42.0019276110661,  # N
)

# --- Time ---
UTC_OFFSET: int = -7  # Mountain Standard Time (UTC-7); note: does not account for DST

# --- Meteorology ---
INTEGRATION_HEIGHT: int = (
    2200  # m; top of the valley heat deficit integral (PCAP events)
)
