"""
Mobile-platform measurements: the TRAX light-rail trains and the Wyoming mobile lab.

Submodules, one concern each:

* :mod:`.network` — TRAX lines, staged points, storage yards (JRRSC, MRSC), shed
  footprints, route-buffer filter.
* :mod:`.gps` — GPS readers (lin-group air-trend, horel-group CR1000 logger,
  era-based :func:`~.read_trax_gps`) and :func:`~.merge_with_gps`.
* :mod:`.location` — per-minute location classifier: indoor (shed) vs outdoor
  (yard / pass-by / route / stopped), ``state`` / ``indoor`` / ``yard_name``.
* :mod:`.calibration` — ``cal_source`` provenance and the uncalibrated windows.
* :mod:`.obs` — :func:`~.build_trax_obs` / :func:`~.load_trax_obs`, the cached CH4 record
  with both tag sets and a load-time ``location`` filter, and :func:`~.load_trax_fixes`.
* :mod:`.qc` — the QC rules the build applies (pressure, dropout, slope guard, hot
  rows) and their thresholds.
* :mod:`.transects` — transect matrices ``obs[transect, point]``: the network builder
  (:func:`~.build_network_transects` / :func:`~.build_trax_transects` /
  :func:`~.load_network_transects`) and the archived per-line matrices (:func:`~.load_transects`).
* :mod:`.receptors` — STILT receptors: 50-m network points, 2-km segment crossings,
  one PYSTILT multipoint receptor per crossing, and dwell (parked-train) receptors.
* :mod:`.release_obs` — the CH4 observation for each of those receptors, keyed
  ``(obs_location, obs_time)`` exactly as the inversion joins them to the footprints.
* :mod:`.wyoming` — the Wyoming mobile lab (Aeris + met readers, enhancement
  ratios, wind-barb map); not re-exported, import from the module.

Only the workflow is re-exported here, the functions that read the record, build the
observations and build the receptors and transects (see ``__all__``). The steps behind
them, the tables and the thresholds stay in their modules:
``from slv.measurements.mobile.qc import apply_slope_guard``.
"""

from .gps import merge_with_gps, read_trax_gps
from .location import classify_location
from .obs import build_trax_obs, load_trax_fixes, load_trax_obs
from .receptors import (
    build_dwell_releases,
    build_trax_releases,
    find_dwells,
    find_segment_crossings,
    load_trax_network_points,
)
from .release_obs import trax_receptor_observations
from .transects import (
    build_network_transects,
    build_trax_transects,
    load_network_transects,
    load_transects,
)

__all__ = [
    "build_dwell_releases",
    "build_network_transects",
    "build_trax_obs",
    "build_trax_releases",
    "build_trax_transects",
    "classify_location",
    "find_dwells",
    "find_segment_crossings",
    "load_network_transects",
    "load_transects",
    "load_trax_fixes",
    "load_trax_network_points",
    "load_trax_obs",
    "merge_with_gps",
    "read_trax_gps",
    "trax_receptor_observations",
]
