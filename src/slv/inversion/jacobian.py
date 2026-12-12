"""
STILT footprints to a flux Jacobian: which simulations a config uses, the footprint
cache key, the location-to-site map, and each project's Jacobian rows.

:func:`~slv.inversion.pipelines.get_flux_jacobian` puts these together; the model-data
mismatch and the coverage filter use the footprint key and the label rounding.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from fips import Operator, Space

from slv.inversion._once import once

if TYPE_CHECKING:
    from slv.inversion.config import InversionConfig

#: Decimal places the float labels (the cells' lat and lon) are rounded to before the
#: problem is built. The prior's cells come from a regrid and the Jacobian's from the
#: PYSTILT grid, so the same cell can differ in its last digits; fips 0.1 rounded every
#: float label to 6 decimals, and fips 0.2 rounds only on request.
LABEL_DECIMALS = 6


def rounded(index: pd.Index) -> pd.Index:
    """
    ``index`` with its float levels rounded to :data:`LABEL_DECIMALS` places.

    Parameters
    ----------
    index : pd.Index
        An index, possibly a MultiIndex.
    """
    return Space({"labels": index}).round_labels(LABEL_DECIMALS).select("labels")


def stack_jacobians(parts: list[tuple[Path, Operator]]) -> Operator:
    """
    Row-stack the per-project flux Jacobians into one.

    ``parts`` pairs each STILT project with the Jacobian built from it. Every project is
    aggregated onto the same state grid and flux time bins, so the columns agree; they are
    still aligned on their union (missing cells are zero sensitivity) rather than assumed.

    A row -- an ``(obs_location, obs_time)`` -- appearing in two projects is an error: it
    means the same receptor was simulated in both, and there is no principled way to pick
    one footprint. Remove it from one project's receptors, or drop that project.

    Parameters
    ----------
    parts : list of tuple
        ``(project, jacobian)`` pairs: a STILT project's path and the Jacobian built from it.
    """
    rows = [H.rows.select("concentration") for _, H in parts]
    stacked = rows[0].append(rows[1:])
    dup = stacked.duplicated(keep=False)
    if dup.any():
        owners = [str(p) for (p, H) in parts for _ in range(H.shape[0])]
        clash = pd.Series(owners, index=stacked)[dup]
        example = clash.index[0]
        raise ValueError(
            f"{int(dup.sum() // 2)} obs have footprints in more than one STILT project, e.g. "
            f"{example} in {sorted(set(clash.loc[[example]]))}. Each obs must come from "
            "exactly one project."
        )
    cols = parts[0][1].cols.select("flux")
    for _, H in parts[1:]:
        cols = cols.union(H.cols.select("flux"), sort=False)
    blocks = []
    for _, H in parts:
        where = cols.get_indexer(H.cols.select("flux"))
        m = H.sparse().tocoo()
        blocks.append(
            sp.csr_array((m.data, (m.row, where[m.col])), shape=(H.shape[0], len(cols)))
        )
    return Operator(
        sp.csr_array(sp.vstack(blocks)),
        Space({"concentration": stacked}),
        Space({"flux": cols}),
        name="jacobian",
    )


def build_location_site_map(
    location_ids: list[str],
    site_config: pd.DataFrame,
) -> dict[str, str]:
    """
    Build location mapper from STILT location IDs to site names.

    Parses location IDs (format: "lon_lat_height") and matches them to sites
    in the site_config: within 1e-5 deg (~1 m) in lat/lon and 0.5 m in height.
    (``np.isclose``'s default relative tolerance allowed ~0.0011 deg of longitude,
    ~95 m.)

    Parameters
    ----------
    location_ids : list[str]
        List of STILT location IDs (e.g., "-111.847672_40.766189_35").
    site_config : pd.DataFrame
        Site configuration with latitude/longitude columns indexed by site name.

    Returns
    -------
    dict[str, str]
        Mapping from location ID to site name.
        Unmapped IDs are omitted from the result.

    Examples
    --------
    >>> from slv.measurements.sites import load_site_config
    >>> loc_ids = ["-111.847672_40.766189_35", "-111.884505_40.902945_4"]
    >>> site_config = load_site_config()
    >>> mapper = build_location_site_map(loc_ids, site_config)
    >>> mapper["-111.847672_40.766189_35"]
    'wbb'
    """
    mapper = {}

    for location_id in set(location_ids):
        if location_id in mapper:
            continue

        parts = location_id.split("_")
        if len(parts) != 3:
            continue

        try:
            lon, lat, z = float(parts[0]), float(parts[1]), float(parts[2])
        except (ValueError, IndexError):
            continue

        matches = site_config[
            np.isclose(site_config["latitude"].astype(float), lat, rtol=0, atol=1e-5)
            & np.isclose(site_config["longitude"].astype(float), lon, rtol=0, atol=1e-5)
            & np.isclose(site_config["height_agl"].astype(float), z, rtol=0, atol=0.5)
        ]

        if len(matches) == 1:
            mapper[location_id] = matches.index[0]

    return mapper


def project_jacobian(
    project: Any,
    sel: pd.DataFrame,
    target: Any,
    flux_bins: pd.IntervalIndex,
    *,
    location_mapper: dict[str, str] | None = None,
    workers: int | None = None,
    threshold: float | None = 1e-15,
) -> Operator | None:
    """
    One STILT project's flux Jacobian, from ``stilt.Project.jacobian``.

    ``sel`` is the rows of ``project.simulations`` to use, all of one variant. Each
    footprint is summed onto ``target`` per flux bin (``flux_bins``, passed to PYSTILT as
    its ``time_bins``). Rows are ``(obs_location,
    obs_time)``: the receptor's location id, renamed by ``location_mapper`` when it names a
    site, and its time; they are the one block ``concentration``. Columns are the target's
    cells and the bins' left edges (``(lon, lat, time)`` for a longitude/latitude grid), the
    one block ``flux``. Entries below ``threshold`` are zero.

    Every receptor with a footprint gets a row. One whose footprint is empty (all its
    particles left the domain) or misses the target gets a row of zeros: it saw no
    emissions, which is a real observation. A receptor with no footprint (not run yet, or
    failed) gets no row, and :func:`~slv.inversion.pipelines.build_problem` drops its obs. Returns None when no
    receptor has a footprint.

    Parameters
    ----------
    project : stilt.Project
        The STILT project.
    sel : pd.DataFrame
        The rows of ``project.simulations`` to use, all of one variant.
    target
        Where the fluxes are: a PYSTILT geometry, such as the config's state grid.
    flux_bins : pd.IntervalIndex
        The flux time bins.
    location_mapper : dict, optional
        Renames a receptor's location id to a site name.
    workers : int, optional
        Threads that read the footprints; ``None`` leaves it to PYSTILT.
    threshold : float, optional
        Entries smaller than this in absolute value are set to zero; ``None`` keeps all.
    """
    J = project.jacobian(sel, target, flux_bins, workers=workers)
    if J.missing:
        print(
            f"  {len(J.missing)} receptors have no footprint yet; their obs are dropped"
        )
    data = J.data.tocsr(copy=True)
    if threshold is not None:
        data.data[np.abs(data.data) < threshold] = 0.0
        data.eliminate_zeros()
    releases = np.asarray(J.releases)
    if J.empty:
        print(f"  {len(J.empty)} receptors have an empty footprint; kept as zero rows")
        zeros = sp.csr_array((len(J.empty), data.shape[1]), dtype=data.dtype)
        data = sp.vstack([data, zeros], format="csr")
        releases = np.concatenate([releases, np.asarray(J.empty, dtype=releases.dtype)])
    if not len(releases):
        return None

    info = sel.drop_duplicates("release").set_index("release").loc[releases]
    mapper = location_mapper or {}
    locations = [mapper.get(lid, lid) for lid in info["location"].astype(str)]
    rows = pd.MultiIndex.from_arrays(
        [locations, pd.DatetimeIndex(info["time"])], names=["obs_location", "obs_time"]
    )
    cells = [n for n in J.columns.names if n != "time"]
    cols = J.columns.reorder_levels([*cells, "time"])
    return Operator(
        sp.csr_array(data),
        Space({"concentration": rows}),
        Space({"flux": cols}),
        name="jacobian",
    )


def _footprint_key(
    config: InversionConfig, obs: pd.Series
) -> list[tuple[str | None, int] | dict[str, str]]:
    """
    What the Jacobian's cache key sees of the footprints: per project, the folder its
    footprints are read from and how many of the selected receptors have one; then
    ``config.location_site_map`` when it is set.

    The count changes when simulations missing from a cached Jacobian are run; the
    folder (``settings=<variant>-<hash>``, named by the transport, met and footprint
    settings) changes when they are rerun with other settings, such as a new met crop.
    A project with no matching simulation is left out. The Jacobian's rows are named
    through the map, so two maps that select the same receptors but name them
    differently need their own Jacobian; an empty map (matched from the site config) adds
    nothing to the key.
    """
    obs_locations = set(obs.index.get_level_values("obs_location"))
    key: list[tuple[str | None, int] | dict[str, str]] = []
    for project in config.stilt_projects:
        # the Jacobian and the MDM both ask, on the same obs locations, in one run
        entry = once(
            ("footprint_key", project, frozenset(obs_locations)),
            lambda project=project: _project_footprints(config, project, obs_locations),
        )
        if entry is not None:
            key.append(entry)
    if config.location_site_map:
        key.append(dict(config.location_site_map))
    return key


def _project_footprints(
    config: InversionConfig, project: Path, obs_locations: set
) -> tuple[str | None, int] | None:
    """One project's part of :func:`_footprint_key`, or None if no simulation matches."""
    selected = _select_simulations(config, project, obs_locations)
    if selected is None:
        return None
    proj, sel, _ = selected
    folder = proj.output.folder("footprint", proj.variants[sel["variant"].iloc[0]])
    count = int(proj.status(sel)["footprint"].sum())
    print(f"  {project.name}: {count} of {len(sel)} receptors have a footprint")
    return (None if folder is None else folder.name, count)


def _project_jacobian(
    config: InversionConfig, project: Path, obs_locations: set
) -> Operator | None:
    """
    One project's Jacobian rows for the obs in ``obs_locations``, or None if it has
    no simulation matching any of them.
    """
    selected = _select_simulations(config, project, obs_locations)
    if selected is None:
        return None
    proj, sel, location_mapper = selected
    return project_jacobian(
        proj,
        sel,
        config.state_grid,
        config.flux_time_bins,
        location_mapper=location_mapper,
        workers=config.workers,
    )


def _select_simulations(
    config: InversionConfig, project: Path, obs_locations: set
) -> tuple[Any, pd.DataFrame, dict[str, str]] | None:
    """
    The project, its simulations for the obs in ``obs_locations`` (the variant, the
    flux period, the ``subset_hours``) and the location mapper, or None if no
    simulation matches.

    Opening the project and listing its simulations is done once per run for the same
    project and locations: the footprint keys and the Jacobian share it.
    """
    return once(
        ("select_simulations", project, frozenset(obs_locations)),
        lambda: _scan_project(config, project, obs_locations),
    )


def _scan_project(
    config: InversionConfig, project: Path, obs_locations: set
) -> tuple[Any, pd.DataFrame, dict[str, str]] | None:
    """Open ``project`` and select its simulations (:func:`_select_simulations`)."""
    import stilt

    proj = stilt.Project(project)
    sims = proj.simulations
    sim_locations = set(sims["location"].astype(str))

    # Build location mapper from all simulations in the project.
    # Must happen before filtering so stationary sites can be resolved.
    # Mobile location ids won't appear in the mapper (no site_config entry),
    # so mapper.get(lid, lid) returns the location id itself for mobile sims.
    # The auto-built mapper is not written back to the config: it is only built on a
    # cache miss, and a config changed mid-run would change its sweep config_id.
    location_mapper = config.location_site_map
    if not location_mapper:
        location_mapper = build_location_site_map(
            list(sim_locations), config.site_config
        )
        print(
            f"  {project.name}: auto-generated location mapper for "
            f"{len(location_mapper)} sites"
        )

    # Filter to simulations relevant for this obs set.
    # For stationary sims: mapper resolves location id → site name → in obs.
    # For mobile sims: location id not in mapper → falls back to the location id
    #   itself, which IS the obs_location for mobile sites.
    relevant_location_ids = {
        lid for lid in sim_locations if location_mapper.get(lid, lid) in obs_locations
    }
    if not relevant_location_ids:
        print(f"  {project.name}: no simulations match the obs; skipped")
        return None

    variant = _resolve_variant(config, proj, project)
    bins = config.flux_time_bins
    times = pd.DatetimeIndex(sims["time"])
    keep = (
        (sims["variant"] == variant).to_numpy()
        & sims["location"].astype(str).isin(relevant_location_ids).to_numpy()
        & (times >= bins[0].left)
        & (times <= bins[-1].right)
        & times.hour.isin(config.subset_hours_utc)
    )
    sel = sims[keep]
    if sel.empty:
        print(f"  {project.name}: no simulations in the time range; skipped")
        return None
    return proj, sel, location_mapper


def _resolve_variant(config: InversionConfig, proj, project: Path) -> str:
    """
    ``config.variant`` if set (this project must define it), else the project's one
    variant with a footprint.
    """
    variants = proj.variants
    variant = config.variant
    if variant is not None:
        names = set(variants)
        if variant not in names:
            raise ValueError(
                f"Variant {variant!r} is not in the STILT project {project} "
                f"(it has {sorted(names)}). With several projects, config.variant must "
                "name a variant every project has, or be None."
            )
        return variant
    with_footprint = [n for n, v in variants.items() if "footprint" in v.stages]
    if len(with_footprint) != 1:
        raise ValueError(
            f"The STILT project {project} has {len(with_footprint)} variants with a "
            f"footprint ({with_footprint}); set InversionConfig.variant to pick one."
        )
    print(f"  {project.name}: using variant {with_footprint[0]!r}")
    return with_footprint[0]


def footprint_hours(config: InversionConfig) -> int:
    """
    The longest backward footprint, in hours, of the config's STILT projects.

    Each project's variant (``_resolve_variant``) gives its run length
    (``n_hours``); a forward run has none that reaches before its release.

    Parameters
    ----------
    config : InversionConfig
        The inversion; its ``stilt_projects`` are read.
    """
    import stilt

    hours = 0
    for project in config.stilt_projects:
        proj = stilt.Project(project)
        variant = proj.variants[_resolve_variant(config, proj, project)]
        hours = max(hours, -variant.transport.n_hours)
    return hours
